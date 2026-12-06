"""Reconstruct only six new training histories; reuse verified frozen old estimates."""
import json,time,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import torch
from tools.ab_next_stage import ROOT,read
import tools.ab_sensor_cache as source
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
OUT=ROOT/'sensor_geometry_cache_correction_v1'
DATA=ROOT/'correction_round01_recovery01/learning_cache_recovery01'
def main():
    assert not torch.cuda.is_initialized()
    OUT.mkdir(exist_ok=False)
    session=read(ROOT/'session.json');session.update(resource_root=str(OUT),owned_worker_roots=[str(OUT)])
    atomic_json(OUT/'session.json',session)
    a=read(DATA/'A/state_data/data.json');b=read(DATA/'B/state_data/data.json')
    assert a['splits']==b['splits'] and len(a['splits']['train'])==78 and len(a['splits']['validation'])==6 and not a['splits']['test']
    old=ROOT/'sensor_geometry_cache_v1';reg=read(old/'registration.json')
    for key,path in [('estimator_sha256','visuotactile/sensor_pose.py'),('bridge_sha256','visuotactile/sensor_expert_bridge.py')]:
        assert reg[key]==sha256(path)
    registration=dict(reg,utc=time.time(),source=str(DATA),train=a['splits']['train'],validation=a['splits']['validation'],
        reuse_source=str(old),reuse_completion_sha256=sha256(old/'complete.json'),new_identity=True,
        correction_learning_comparison='Planning geometry condition versus completed nongeometry correction60; same78/6 pool and original action/proprio affine')
    atomic_json(OUT/'registration.json',registration)
    rows=[];tasks=[];old_rows={x['identity']:x for x in read(old/'complete.json')['episodes']}
    for split in ['train','validation']:
        for identity in a['splits'][split]:
            entry=a['entries'][identity]
            for key in ['path','source_sha256','episode','length']:assert entry[key]==b['entries'][identity][key]
            if identity in old_rows:
                original=old_rows[identity];assert original['source_sha256']==entry['source_sha256']
                assert sha256(original['cache'])==original['cache_sha256']
                path=OUT/(identity+'.npz');path.symlink_to(Path(original['cache']).resolve())
                row=dict(original,cache=str(path),reused_exact=True,reused_from=original['cache'])
                atomic_json(OUT/(identity+'.json'),row);rows.append(row)
            else:tasks.append((identity,entry,split))
    assert len(rows)==78 and len(tasks)==6 and all(t[2]=='train' for t in tasks)
    source.OUT=OUT;began=time.time();errors=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(source.worker,t):t[0] for t in tasks}
        for f in as_completed(futures):
            try:rows.append(f.result())
            except Exception as e:errors.append(dict(identity=futures[f],error=repr(e)))
            atomic_json(OUT/'progress.json',dict(reused=78,completed=len(rows),total=84,errors=errors,utc=time.time()))
    if errors:
        atomic_json(OUT/'failed.json',dict(errors=errors,utc=time.time()))
        raise RuntimeError('New estimates failed; preserve and inspect all sources')
    values=np.concatenate([np.load(OUT/(i+'.npz'))['condition'] for i in a['splits']['train']])
    np.savez_compressed(OUT/'normalization.npz',mean=values.mean(0),std=values.std(0).clip(.005))
    assert not torch.cuda.is_initialized()
    atomic_json(OUT/'complete.json',dict(episodes=rows,train=78,validation=6,reused=78,reconstructed=6,
        frames=sum(r['frames'] for r in rows),normalization_population='All actual observed ticks of78 training trajectories; validation excluded',
        normalization_sha256=sha256(OUT/'normalization.npz'),wall_s=time.time()-began,test_opened=False,utc=time.time()))
    print(json.dumps(dict(completed=84,reused=78,reconstructed=6,wall_s=time.time()-began)))
if __name__=='__main__':main()
