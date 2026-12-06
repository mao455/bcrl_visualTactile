"""Score two completed training histories; truth only in this offline scorer."""
import json,time
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,read
from visuotactile.sensor_expert_bridge import ActorBridge
from visuotactile.local_feedback_adapter import measured_gate
from visuotactile.training_resources import atomic_json
out=ROOT/'r04_sensor_reinitialize_pilot01';complete=read(out/'complete.json');rows=[]
def stat(x):return dict(n=len(x),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)),maximum=float(max(x))) if len(x) else dict(n=0)
for episode in complete['rows']:
 identity=episode['identity'];path=ROOT/'correction_round04_attempt01/collect_A_attempt01'/identity
 log=read(path/'native_inference_timing.json')['sensor_geometry'];baseline=np.asarray([r['object_est'] for r in log['rows']]);old_condition=np.asarray([r['condition'] for r in log['rows']],dtype=np.float32)
 with np.load(out/(identity+'.npz')) as z:estimated=z['poses'][:,0].copy();condition=z['condition'].copy()
 bridge=ActorBridge(episode['calibration'])
 with h5py.File(path/'numeric.h5') as f:
  tr=f['episode/transition'];before=tr['diagnostics_before'];origin=before['base_pose_w'][0,:3]-np.asarray(episode['calibration']['base_position_env'])
  truth=before['object_pose_w'][:];truth[:,:3]-=origin;goal=before['goal_pose_w'][:];goal[:,:3]-=origin
  valid=tr['dagger/expert_label_valid'][:].astype(bool)
 assert len(truth)==len(estimated)==len(condition)==len(valid)
 near=np.asarray([np.linalg.norm(bridge.keypoints(a,True)-bridge.keypoints(b,True),axis=1).max()<=.06 for a,b in zip(truth,goal)])
 scores={}
 for name,pose,cond in [('original_online',baseline,old_condition),('reinitialized_replay',estimated,condition)]:
  error=np.linalg.norm(pose[:,:3]-truth[:,:3],axis=1)*1000
  cosine=np.abs(np.sum(pose[:,3:]*truth[:,3:],axis=1)/(np.linalg.norm(pose[:,3:],axis=1)*np.linalg.norm(truth[:,3:],axis=1)))
  angle=2*np.arccos(np.clip(cosine,-1,1))*180/np.pi;gate=measured_gate(torch.from_numpy(cond)).numpy()
  scores[name]=dict(position_mm=stat(error),near60_position_mm=stat(error[near]),rotation_deg=stat(angle),near60_rotation_deg=stat(angle[near]),gate_positive_valid=int(((gate>0)&valid).sum()),valid_labels=int(valid.sum()))
 rows.append(dict(identity=identity,scores=scores,reinitializations=episode['reinitializations'],replay_lost_ticks=episode['lost_ticks'],replay_maximum_stale_ticks=episode['maximum_stale_ticks'],condition_max_abs_change=float(np.abs(condition-old_condition).max()),estimator_p50_s=episode['p50_s'],estimator_p95_s=episode['p95_s']))
result=dict(utc=time.time(),rows=rows,truth_only_posthoc=True,new_physical_episodes=0,model_updates=0,production_changed=False,training_registration_changed=False,scope='Two completed training histories, current-frame sensor reinitialization only; no autonomous gain or deployment real-time claim')
atomic_json(out/'accuracy.json',result);print(json.dumps(result))
