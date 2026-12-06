"""CPU-only train-shard metadata and lane/mask feasibility; no GPU/raw images."""
import copy,hashlib,json,os,sys,time
from pathlib import Path
import torch
ROOT=Path('/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/tight_fresh_20261114_05/round_06')
DEV=Path('/home/CNS2025331827/docs/bc+rl_RSS_continuous_vision_20261114')
sys.path.insert(0,str(DEV))
from visuotactile.anchor_sampling import labels,planning_anchors
from visuotactile.latest_takeover_sampling import sampling_plan,episode_deck
OUT=Path(__file__).parent
if (OUT/'report.json').exists():raise FileExistsError('Keep prior review')
torch.set_num_threads(2)
assert not torch.cuda.is_initialized()
read=lambda p:json.loads(Path(p).read_text())
source_names=['tools/tight_fresh_train.py','visuotactile/continuous_vision.py','visuotactile/native_data.py','visuotactile/episode_io.py','visuotactile/models/native_dp.py','visuotactile/anchor_sampling.py','visuotactile/target_windows.py','visuotactile/latest_takeover_sampling.py','visuotactile/state_image_loss.py']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
start=time.perf_counter()
data={r:read(ROOT/r/'state_data/data.json') for r in ('A','B')}
continuation={r:read(ROOT/r/'continuation.json') for r in ('A','B')}
assert data['A']['splits']['train']==data['B']['splits']['train']
train=data['A']['splits']['train'];new=data['A']['aggregation']['new_training_ids']
ids=train[:4]+new[:4]
assert len(set(ids))==8 and set(ids)<=set(train)
statrows=[]
for identity in train:
 paths={role:ROOT/role/'state_data/perception'/(identity+'.pt') for role in ('A','B')}
 stats={role:paths[role].stat() for role in ('A','B')}
 statrows.append(dict(identity=identity,bytes=stats['A'].st_size,same_inode=(stats['A'].st_dev,stats['A'].st_ino)==(stats['B'].st_dev,stats['B'].st_ino),
  a_resolved=str(paths['A'].resolve()),b_resolved=str(paths['B'].resolve())))
records=torch.load(ROOT/'A/state_data/numeric.pt',map_location='cpu',mmap=True,weights_only=False)['records']
eight=[]
for identity in ids:
 shard=torch.load(ROOT/'A/state_data/perception'/(identity+'.pt'),map_location='cpu',mmap=True,weights_only=False)
 record=dict(records[identity],clean_sample=records[identity]['q_reached'],target_window_contract=continuation['A']['target_window_contract'])
 anchors=planning_anchors(record);truth,valid=labels(record,anchors,24)
 supervised=record.get('supervision_mask',torch.ones(len(record['time']),dtype=torch.bool))
 segment=record.get('control_segment',torch.zeros(len(record['time']),dtype=torch.long))
 positions=anchors[:,None]+torch.arange(24);safe=positions.clamp_max(len(record['time'])-1)
 assert not bool((valid & ~supervised[safe]).any())
 assert not bool((valid & (positions>=len(record['time']))).any())
 # Every retained row is one monotonic control segment; no episode/control-gap crossing.
 for row,selected in zip(segment[safe],valid):
  assert row[selected].unique().numel()<=1
 eight.append(dict(identity=identity,frames=len(record['time']),supervised_ticks=int(supervised.sum()),
  student_history_ticks=int((~supervised).sum()),anchors=len(anchors),legal_target_slots=int(valid.sum()),
  first_supervised_tick=int(torch.nonzero(supervised)[0]),first_anchor=int(anchors[0]),
  cache={k:dict(shape=list(shard[k].shape),dtype=str(shard[k].dtype),bytes=shard[k].numel()*shard[k].element_size())
   for k in ('patches','depth','camera_time','camera_valid')}))
 del shard
# Reconstruct both actual decks, with no data/gradient reordering.
decks={};ledger={}
for role in ('A','B'):
 _,mult=sampling_plan(data[role],continuation[role]['sampling_contract'])
 generator=torch.Generator().manual_seed(2026111402)
 decks[role]=[i for _ in range(10) for i in episode_deck(train,mult,generator)]
 learning=[json.loads(line) for line in (ROOT/role/'training/learning.jsonl').read_text().splitlines()]
 assert [r['episode'] for r in learning]==decks[role]
 io=[r['process_io']['read_bytes'] for r in learning if 'process_io' in r]
 ledger[role]=dict(updates=len(learning),io_receipts=len(io),training_read_bytes=sum(io) if io else None,
  learning_seconds=sum(r['seconds'] for r in learning),finished_wall_seconds=read(ROOT/role/'training/finished.json')['wall_seconds'],
  learning_receipt_sha256=sha(ROOT/role/'training/learning.jsonl'))
assert decks['A']==decks['B']
byid={r['identity']:r['bytes'] for r in statrows}
load_bytes=sum(byid[i] for i in decks['A'])
# Full-history variable-length batched GRUCell, independent hidden rows and no prefix removal.
generator=torch.Generator().manual_seed(17)
lengths=[17,29];x=[torch.randn(n,5,generator=generator,dtype=torch.float64) for n in lengths]
cell=torch.nn.GRUCell(5,7).double();other=copy.deepcopy(cell)
serial=[]
for seq in x:
 hidden=None;rows=[]
 for tick in range(len(seq)):
  hidden=cell(seq[tick:tick+1],hidden);rows.append(hidden)
 serial.append(torch.cat(rows))
padded=torch.zeros(2,max(lengths),5,dtype=torch.float64)
for lane,seq in enumerate(x):padded[lane,:len(seq)]=seq
active=torch.arange(max(lengths))[None,:]<torch.tensor(lengths)[:,None]
hidden=torch.zeros(2,7,dtype=torch.float64);rows=[]
for tick in range(max(lengths)):
 candidate=other(padded[:,tick],hidden)
 hidden=torch.where(active[:,tick,None],candidate,hidden)
 rows.append(hidden)
parallel=torch.stack(rows,1)
max_error=max(float((parallel[lane,:n]-serial[lane]).abs().max().detach()) for lane,n in enumerate(lengths))
assert max_error<1e-12
# Per-episode masked means preserve equal-episode weighting at FIXED weights.
loss_serial=sum(row[5:].square().mean() for row in serial)/2
loss_parallel=sum(parallel[lane,5:n].square().mean() for lane,n in enumerate(lengths))/2
loss_serial.backward();loss_parallel.backward()
grad_error=max(float((a.grad-b.grad).abs().max()) for a,b in zip(cell.parameters(),other.parameters()))
assert grad_error<1e-12
# Independent tensor lanes: perturb an unsupervised prefix changes its own later state only.
def recur(values):
 h=torch.zeros(2,7,dtype=torch.float64);history=[]
 for tick in range(max(lengths)):
  h=torch.where(active[:,tick,None],other(values[:,tick],h),h);history.append(h)
 return torch.stack(history,1)
changed=padded.clone();changed[0,0]+=3
with torch.no_grad():changed_history=recur(changed)
assert torch.equal(changed_history[1],parallel[1].detach())
prefix_effect=float((changed_history[0,5]-parallel[0,5].detach()).abs().max());assert prefix_effect>0
# Combining two episode gradients is NOT two old AdamW updates.
a=torch.nn.Linear(1,1,bias=False).double();a.weight.data.fill_(.2);b=copy.deepcopy(a)
oa=torch.optim.AdamW(a.parameters(),lr=.01);ob=torch.optim.AdamW(b.parameters(),lr=.01)
for inp,target in [(1.,2.),(2.,-1.)]:
 oa.zero_grad();(a(torch.tensor([[inp]],dtype=torch.float64))-target).square().mean().backward();oa.step()
ob.zero_grad();loss=sum((b(torch.tensor([[inp]],dtype=torch.float64))-target).square().mean() for inp,target in [(1.,2.),(2.,-1.)])/2;loss.backward();ob.step()
optimizer_difference=float((a.weight-b.weight).abs().max().detach());assert optimizer_difference>0
assert not torch.cuda.is_initialized()
# Activation lower bounds from actual tensor shapes; excludes conv/attention/GRU saved internals.
for row in eight:
 n=row['frames'];row['activation_lower_bound_bytes']=dict(
  input_patches_fp32=n*3*384*18*32*4,
  rgb_projection_one_tensor=n*3*112*18*32*4,
  pooled_tokens_one_tensor=n*3*48*128*4,
  two_gru_outputs=n*2*256*4)
result=dict(version='train_io_batch_feasibility_cpu_v1',utc=time.time(),root=str(ROOT),
 source_sha256={n:sha(DEV/n) for n in source_names},script_sha256=sha(__file__),
 train_episodes=len(train),training_cache_logical_bytes=sum(byid.values()),
 shared_same_inode_count=sum(r['same_inode'] for r in statrows),selected_training_metadata=eight,
 pair_decks_exactly_equal=True,ledger=ledger,per_role_10_epoch_logical_shard_bytes=load_bytes,
 pair_naive_logical_shard_bytes=2*load_bytes,
 possible_lockstep_unique_logical_shard_bytes=load_bytes,
 byte_scope='Logical bytes required if every episode reread touches all storage; not measured physical reads and not a promised speedup. Existing shared inodes already share OS page cache.',
 cpu_toy=dict(lengths=lengths,independent_gru_output_max_abs=max_error,equal_episode_gradient_max_abs=grad_error,
  other_lane_unchanged=True,unsupervised_prefix_changes_later_own_state=prefix_effect,
  two_original_adam_updates_vs_one_batch_update_weight_difference=optimizer_difference,
  note='Fixed-parameter full-history lane and gradient check only; neither CUDA kernel parity nor trained-policy equivalence.'),
 gpu_initialized=False,heldout_raw_read=False,raw_images_read=0,wall_seconds=time.perf_counter()-start)
(OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['train_episodes','training_cache_logical_bytes','shared_same_inode_count','ledger','per_role_10_epoch_logical_shard_bytes','cpu_toy','wall_seconds']},indent=2))
print('eight',json.dumps([{k:r[k] for k in ['identity','frames','supervised_ticks','student_history_ticks','legal_target_slots']} for r in eight]))
