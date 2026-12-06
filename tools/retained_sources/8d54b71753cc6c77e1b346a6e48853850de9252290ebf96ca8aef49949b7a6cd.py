import pathlib,json,hashlib,sys,time
import numpy as np,h5py,torch
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');sys.path.insert(0,str(R));O=R/'outputs/project_archive/20261118/validation';torch.set_num_threads(2);started=time.time();hashes={}
def sha(p):
 p=pathlib.Path(p).resolve()
 if str(p) not in hashes:
  with p.open('rb') as f:hashes[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
 return hashes[str(p)]
rows=[]
for name,rel in [('baseline72','tight_long_20261117_01/round05/learning'),('current130','tight_recovery_20261118_01/learning')]:
 root=R/'outputs/visuotactile/run'/rel;data={r:json.loads((root/r/'state_data/data.json').read_text()) for r in 'AB'};records={r:torch.load(root/r/'state_data/numeric.pt',map_location='cpu',mmap=True,weights_only=False)['records'] for r in 'AB'}
 assert data['A']['splits']==data['B']['splits'];d=data['A'];counts=dict(trajectories=len(d['splits']['train']),validation=len(d['splits']['validation']),steps=0,supervised_ticks=0,features_existing=0)
 for identity in d['splits']['train']+d['splits']['validation']:
  e=d['entries'][identity];p=pathlib.Path(e['path']);assert sha(p)==e['source_sha256'],identity
  with h5py.File(p) as f:
   g=f['episodes'][e['episode']];t=g['transition'];a=records['A'][identity];b=records['B'][identity];n=len(g['obs/time_s']);mask=a.get('supervision_mask',torch.ones(n,dtype=torch.bool)).numpy();assert np.array_equal(mask,b.get('supervision_mask',torch.ones(n,dtype=torch.bool)).numpy())
   target=t['target_after_rad'][:];reached=t['diagnostics_after/joint_position_rad'][:];before=t['target_before_rad'][:]
   assert np.array_equal(before[1:],target[:-1]);assert target.shape==(n,29)
   for rec in (a,b):
    assert np.array_equal(rec['command'].numpy(),target)
    assert np.array_equal(rec['u_expert'].numpy()[mask],target[mask]);assert np.array_equal(rec['q_reached'].numpy()[mask],reached[mask])
   if 'dagger' in t:
    dag=t['dagger'];assert np.array_equal(mask,dag['expert_label_valid'][:]);assert not (mask & ((dag['control_source'][:]!=1)|~dag['switch_clean'][:])).any();assert np.array_equal(dag['actual_issued'][:],target);assert np.array_equal(dag['actual_applied'][:],target);assert np.array_equal(t['actuator_substep_target_rad'][:],np.repeat(target[:,None],2,axis=1))
   assert bool(g.attrs['complete']);res=json.loads(f.attrs['result_json']);assert res['success'] and res['legal'];counts['steps']+=n;counts['supervised_ticks']+=int(mask.sum())
  for role in 'AB':
   cache=root/role/'state_data/perception'/f'{identity}.pt';assert cache.is_file(),cache;counts['features_existing']+=1
 rows.append(dict(name=name,**counts));print(rows[-1],flush=True)
 # A real frozen feature payload is loaded from each shared dataset and validated.
 sample=torch.load(root/'A/state_data/perception'/f'{d["splits"]["train"][0]}.pt',weights_only=False,map_location='cpu',mmap=True);assert sample;del sample
 del records
base=R/'outputs/visuotactile/data/close_v4';manifest=json.loads((base/'manifest.json').read_text());assert len(manifest['episodes'])==400
for i,e in enumerate(manifest['episodes']):
 assert e['valid'] and e['stage']=='production' and e['outcome']=='success'
 for name,identity in e['files'].items():
  p=base/e['directory']/name;assert p.stat().st_size==identity['bytes'];assert sha(p)==identity['sha256'],p
 if (i+1)%50==0:print('original400 hashes',i+1,flush=True)
result=dict(current=rows,original400_verified=400,sha256_verified_files=len(hashes),hashes=hashes,seconds=time.time()-started,no_data_mutation=True)
(O/'data_validation.json').write_text(json.dumps(result,indent=2));print('DONE',len(hashes),flush=True)
