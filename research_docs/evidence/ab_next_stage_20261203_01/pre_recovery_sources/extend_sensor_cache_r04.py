"""Extend geometry for new actual corrections, retaining every old estimate and affine."""
import json,time,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import torch
from tools.ab_next_stage import ROOT,read
import tools.ab_sensor_cache as source
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
OUT=ROOT/'sensor_geometry_cache_r04_v1'
DATA=ROOT/'correction_round04_attempt01/learning_data_attempt01'
def main():
    assert not torch.cuda.is_initialized()
    OUT.mkdir(exist_ok=False)
    session=read(ROOT/'session.json');session.update(resource_root=str(OUT),owned_worker_roots=[str(OUT)])
    atomic_json(OUT/'session.json',session)
    a=read(DATA/'A/state_data/data.json');b=read(DATA/'B/state_data/data.json')
    assert a['splits']==b['splits'] and len(a['splits']['train'])==92+read(DATA/'aggregate_complete.json')['new_corrections'] and len(a['splits']['validation'])==6 and not a['splits']['test']
    old=ROOT/'sensor_geometry_cache_r03_v1';reg=read(old/'registration.json')
    for key,path in [('estimator_sha256','visuotactile/sensor_pose.py'),('bridge_sha256','visuotactile/sensor_expert_bridge.py')]:
        assert reg[key]==sha256(path)
    registration=dict(reg,utc=time.time(),source=str(DATA),train=a['splits']['train'],validation=a['splits']['validation'],
        reuse_source=str(old),reuse_completion_sha256=sha256(old/'complete.json'),new_identity=True,
        correction_learning_comparison='Freeze current frontend and extend training-only sensor cache for92 old plus actual late corrective suffixes; original action/proprio/geometry affines preserved')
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
    assert len(rows)==98 and len(tasks)==read(DATA/'aggregate_complete.json')['new_corrections'] and all(t[2]=='train' for t in tasks)
    source.OUT=OUT;began=time.time();errors=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(source.worker,t):t[0] for t in tasks}
        for f in as_completed(futures):
            try:rows.append(f.result())
            except Exception as e:errors.append(dict(identity=futures[f],error=repr(e)))
            atomic_json(OUT/'progress.json',dict(reused=98,completed=len(rows),total=len(a['splits']['train'])+6,errors=errors,utc=time.time()))
    if errors:
        atomic_json(OUT/'failed.json',dict(errors=errors,utc=time.time()))
        raise RuntimeError('New estimates failed; preserve and inspect all sources')
    shutil.copy2(old/'normalization.npz',OUT/'normalization.npz')
    assert sha256(OUT/'normalization.npz')==sha256(old/'normalization.npz')
    assert not torch.cuda.is_initialized()
    atomic_json(OUT/'complete.json',dict(episodes=rows,train=len(a['splits']['train']),validation=6,reused=98,reconstructed=len(tasks),
        frames=sum(r['frames'] for r in rows),normalization_population='Frozen previous78-train-only affine; new training and validation never recompute it',
        normalization_sha256=sha256(OUT/'normalization.npz'),wall_s=time.time()-began,test_opened=False,utc=time.time()))
    print(json.dumps(dict(completed=len(rows),reused=98,reconstructed=len(tasks),wall_s=time.time()-began)))
if __name__=='__main__':main()
