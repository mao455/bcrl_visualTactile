"""Score original and optional repaired estimates on identical complete histories."""
import json,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def stat(x):return dict(n=len(x),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)),maximum=float(max(x))) if len(x) else dict(n=0)
def main():
 torch.set_num_threads(2);began=time.time();out=ROOT/'sensor_geometry_reinitialize_r04_v1';new=read(out/'complete.json');old={x['identity']:x for x in read(ROOT/'sensor_geometry_cache_r04_v1/complete.json')['episodes']}
 data=read(ROOT/'correction_round04_attempt01/learning_data_attempt02/A/state_data/data.json')
 ids_new={r['identity'] for r in read(ROOT/'correction_round04_attempt01/learning_data_attempt02/registration.json')['admission_receipts']};rows=[];samples=[]
 for row in new['episodes']:
  identity=row['identity'];entry=data['entries'][identity];bridge=ActorBridge(row['calibration'])
  with h5py.File(entry['path']) as f:
   tr=f['episodes'][entry['episode']]['transition/diagnostics_before'];origin=tr['base_pose_w'][0,:3]-np.asarray(row['calibration']['base_position_env'])
   truth=tr['object_pose_w'][:];truth[:,:3]-=origin;goal=tr['goal_pose_w'][:];goal[:,:3]-=origin;n=len(truth)
  record=torch.load(ROOT/'local_feedback_r04_A_e60_attempt01/A/backend/A/nominal'/(identity+'.pt'),map_location='cpu',weights_only=False)
  valid=record['supervision_mask'][:n].bool().numpy();near=np.asarray([np.linalg.norm(bridge.keypoints(a,True)-bridge.keypoints(b,True),axis=1).max()<=.06 for a,b in zip(truth,goal)])
  for name,source in [('original',old[identity]),('reinitialized',row)]:
   assert sha256(source['cache'])==source['cache_sha256']
   with np.load(source['cache']) as z:est=z['poses'][:n,0].copy();condition=z['condition'][:n].copy();lost=z['lost'][:n].copy();stale=z['stale'][:n].copy()
   gate=measured_gate(torch.from_numpy(condition)).numpy();error=np.linalg.norm(est[:,:3]-truth[:,:3],axis=1)*1000
   cosine=np.abs(np.sum(est[:,3:]*truth[:,3:],axis=1)/(np.linalg.norm(est[:,3:],axis=1)*np.linalg.norm(truth[:,3:],axis=1)))
   angle=2*np.arccos(np.clip(cosine,-1,1))*180/np.pi
   group='validation6' if identity in data['splits']['validation'] else 'new18' if identity in ids_new else 'old92'
   samples.append(dict(variant=name,group=group,err=error,angle=angle,valid=valid,near=near,gate=gate))
   rows.append(dict(identity=identity,variant=name,group=group,frames=n,valid_labels=int(valid.sum()),gate_positive_valid=int(((gate>0)&valid).sum()),lost_ticks=int(lost.sum()),max_stale=int(stale.max()),position_mm=stat(error),rotation_deg=stat(angle),near60_position_mm=stat(error[near]),near60_rotation_deg=stat(angle[near])))
 summary=[]
 for variant in ['original','reinitialized']:
  for group in ['train110','old92','new18','validation6']:
   chosen=[x for x in samples if x['variant']==variant and (x['group']!='validation6' if group=='train110' else x['group']==group)]
   for phase in ['all','near60','legal','legal_near60']:
    errors=[];angles=[]
    for x in chosen:
     mask=np.ones(len(x['err']),bool) if phase=='all' else x['near'] if phase=='near60' else x['valid'] if phase=='legal' else x['near']&x['valid']
     errors.extend(x['err'][mask]);angles.extend(x['angle'][mask])
    summary.append(dict(variant=variant,group=group,phase=phase,position_mm=stat(errors),rotation_deg=stat(angles)))
 eligible={v:sum(r['gate_positive_valid'] for r in rows if r['variant']==v and r['group']!='validation6') for v in ['original','reinitialized']}
 assert eligible['original']==10478 and not torch.cuda.is_initialized()
 result=dict(utc=time.time(),wall_s=time.time()-began,rows=rows,summary=summary,gradient_eligible_train=eligible,source_extension=new['source_extension'],truth_used_only_for_scoring=True,formal_updates=0,new_physics=0,production_changed=False,final_test_opened=False,scope='Same116 recorded current-sensor histories, unchanged original110 training cache/affine; no autonomous gain claim; terminal observations without corresponding transition excluded')
 atomic_json(out/'accuracy.json',result);print(json.dumps(dict(eligible=eligible,summary=summary)))
if __name__=='__main__':main()
