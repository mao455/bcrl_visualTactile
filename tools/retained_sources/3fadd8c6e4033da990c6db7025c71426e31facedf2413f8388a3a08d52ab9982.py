import sys,pathlib,json,copy,types,time,gc
import torch
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');sys.path.insert(0,str(R));torch.set_num_threads(2)
from visuotactile.models.native_dp import NativePolicy,load_residual
from visuotactile.checkpointing import restore_training
from visuotactile.anchor_continue import restore_residual_training
from visuotactile.latest_takeover_sampling import sampling_plan
O=R/'outputs/project_archive/20261118/validation';rows=[]
def equal(a,b):
 if torch.is_tensor(a):return torch.equal(a.cpu(),b.cpu())
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b
for name,rel in [('baseline72','tight_long_20261117_01/round05/learning'),('current130','tight_recovery_20261118_01/learning')]:
 root=R/'outputs/visuotactile/run'/rel
 for role in 'AB':
  p=root/role/'training/last.pt';s=torch.load(p,map_location='cpu',mmap=True,weights_only=False);m=NativePolicy('I-HistoryDP',24,modality='G00');m.contract=s['contract'];a=copy.deepcopy(m);opt=torch.optim.AdamW(m.parameters());ema=types.SimpleNamespace(optimization_step=0);g=torch.Generator();n=torch.Generator(device="cuda")
  restore_training(s,m,a,opt,ema,g,n)
  checks=dict(model=equal(m.state_dict(),s['model']),ema=equal(a.state_dict(),s['ema']),optimizer=equal(opt.state_dict(),s['optimizer']),schedule_rng=equal(g.get_state(),s['schedule_rng']),noise_rng=equal(n.get_state(),s['noise_rng']),torch_rng=equal(torch.get_rng_state(),s['torch_rng']),ema_steps=ema.optimization_step==s['ema_optimization_step'])
  assert all(checks.values());rows.append(dict(dataset=name,role=role,component='DP',path=str(p),updates=s['updates'],epoch=s['epoch'],checks=checks,passed=True));print(rows[-1],flush=True)
  del s,m,a,opt,ema,g,n;gc.collect()
  p=root/role/'backend'/role/'training/last.pt';s=torch.load(p,map_location='cpu',mmap=True,weights_only=False);m=load_residual(s,device='cpu');opt=torch.optim.AdamW(m.parameters());g=torch.Generator();result=restore_residual_training(s,m,opt,g,s['configuration'],s['train_ids'],episode_multiplicities=(sampling_plan(json.loads((p.parents[1]/'state_data/data.json').read_text()),s['configuration']['episode_sampling'])[1] if s['configuration'].get('episode_sampling') else None));rows.append(dict(dataset=name,role=role,component='Transformer',path=str(p),**result));print(rows[-1],flush=True)
  del s,m,opt,g;gc.collect()
(O/'restore_validation.json').write_text(json.dumps(dict(rows=rows,no_optimizer_updates=True,scope='Actual production restoration functions, full model/EMA/Adam/sampler/RNG on CPU. Frozen source/config identity guards remain enforced for resuming a historical attempt.'),indent=2))
