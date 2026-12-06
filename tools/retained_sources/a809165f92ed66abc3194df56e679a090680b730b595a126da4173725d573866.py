"""Bounded CPU diagnostic on four recorded training histories; no label admission."""
import copy,json,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,PROJECT,read
from tools.tight_fresh_expert_counterfactual import load_model,query
from visuotactile.compact import sha256
from visuotactile.precision import state_fp32
from visuotactile.training_resources import atomic_json

def stats(v):
 v=np.asarray(v);return dict(n=v.size,p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),maximum=float(np.max(v))) if v.size else dict(n=0)

@torch.no_grad()
def main():
 began=time.time();torch.set_num_threads(2);state_fp32();session=read(ROOT/'session.json');checkpoint=Path(session['expert_checkpoint']);assert sha256(checkpoint)==session['expert_sha256']
 reg=read(ROOT/'correction_round04_attempt01/learning_data_attempt02/registration.json');data=read(ROOT/'correction_round04_attempt01/learning_data_attempt02/A/state_data/data.json')
 ids=sum([sorted(x['identity'] for x in reg['admission_receipts'] if x['role']==role)[:2] for role in 'AB'],[])
 registration=dict(utc=began,identities=ids,selection='First two lexicographic admitted successful training suffix sources per role, selected before querying outputs',cpu_threads=2,formal_updates=0,new_physics=0,labels_added=0,final_test_opened=False,source_sha256=sha256(__file__))
 atomic_json(ROOT/'expert_temporal_dependence_registration.json',registration)
 model=load_model(checkpoint,141,PROJECT);rows=[]
 for identity in ids:
  entry=data['entries'][identity];assert entry['split']=='train' and sha256(entry['path'])==entry['source_sha256']
  path=Path(entry['path']).parent.parent/'numeric.h5';validation=query(model,path,PROJECT,ticks=150)
  assert validation['recorded_raw_mean_max_abs_difference']<1e-4 and validation['recorded_mapped_target_max_abs_difference']<=2e-6
  with h5py.File(path) as f:
   tr=f['episode/transition'];actor=torch.from_numpy(tr['expert_actor_input_diagnostic'][:]);actual=torch.from_numpy(tr['expert_raw_policy_mean_before_clip'][:]);valid=tr['dagger/expert_label_valid'][:].astype(bool)
  assert (actor[:,-1]==50).all();state=model.get_default_rnn_state();full=[];reset=[]
  for i,row in enumerate(actor):
   assert time.time()<session['deadline']-3600
   out=model(dict(is_train=False,prev_actions=None,obs=row[None],rnn_states=state));state=out['rnn_states'];full.append(out['mus'][0])
   alternate=model(dict(is_train=False,prev_actions=None,obs=row[None],rnn_states=model.get_default_rnn_state()));reset.append(alternate['mus'][0])
  full=torch.stack(full);reset=torch.stack(reset);err=float((full-actual).abs().max());assert err<1e-4
  delta=(reset.clamp(-1,1)-full.clamp(-1,1)).abs().numpy()
  rows.append(dict(identity=identity,ticks=len(actor),valid_expert_ticks=int(valid.sum()),validation_first150=validation,full_raw_mean_max_error=err,legal_arm_clipped_action_difference=stats(delta[valid,:7]),legal_hand_clipped_action_difference=stats(delta[valid,7:]),legal_ticks_any_arm_difference_gt_point2=int((delta[valid,:7].max(-1)>.2).sum()),legal_ticks_any_hand_difference_gt_point2=int((delta[valid,7:].max(-1)>.2).sum()),source_sha256=entry['source_sha256']))
  print(identity,err,flush=True)
 assert not torch.cuda.is_initialized()
 atomic_json(ROOT/'expert_temporal_dependence_v1.json',dict(complete=True,utc=time.time(),wall_s=time.time()-began,registration=registration,rows=rows,expert_sha256=session['expert_sha256'],formal_updates=0,new_physics=0,labels_added=0,final_test_opened=False,scope='Exact actual training actor stream with full recurrent replay validated against recorded teacher means and first150 mapped targets. One alternate resets teacher hidden state every tick on identical current inputs. Clipped action differences are normalized native action units, not radians or proven actuator/physical improvement. This measures teacher history dependence; it does not prove student needs the same architecture, that current geometry is insufficient, or that a new recurrent local head will improve autonomy. No diagnostic suggestions become labels.'))
 print('complete',time.time()-began,flush=True)
if __name__=='__main__':main()
