"""Bounded CPU teacher-memory diagnostic on the same four registered training sources."""
import json,time
from pathlib import Path
import h5py,numpy as np,torch
from tools.ab_next_stage import ROOT,PROJECT,read
from tools.tight_fresh_expert_counterfactual import load_model
from visuotactile.compact import sha256
from visuotactile.precision import state_fp32
from visuotactile.training_resources import atomic_json
from visuotactile.local_feedback_adapter import measured_gate,CENTER_PROFILE

def stats(x):
 a=np.asarray(x);return dict(n=a.size,p50=float(np.quantile(a,.5)),p95=float(np.quantile(a,.95)),maximum=float(a.max()),mean=float(a.mean()))
@torch.no_grad()
def main():
 torch.set_num_threads(2);state_fp32();began=time.time();registration=read(ROOT/'expert_temporal_dependence_registration.json');ids=registration['identities'];assert len(ids)==4
 atomic_json(ROOT/'teacher_memory_span_registration.json',dict(utc=began,identities=ids,lags=[1,12,32,64,128],anchors='Every16th actual tick, tick>=127, legal executed expert mask and positive center gate; fixed before outputs',formal_updates=0,new_physics=0,labels_added=0,source_sha256=sha256(__file__)))
 s=read(ROOT/'session.json');assert sha256(s['expert_checkpoint'])==s['expert_sha256'];model=load_model(Path(s['expert_checkpoint']),141,PROJECT);data=read(ROOT/'correction_round04_attempt01/learning_data_attempt02/A/state_data/data.json');geometry={x['identity']:x for x in read(ROOT/'sensor_geometry_reinitialize_r04_v1/complete.json')['episodes']};rows=[]
 def zero(batch):return tuple(x.repeat(1,batch,1) for x in model.get_default_rnn_state())
 for identity in ids:
  entry=data['entries'][identity];assert entry['split']=='train' and sha256(entry['path'])==entry['source_sha256'];numeric=Path(entry['path']).parent.parent/'numeric.h5'
  with h5py.File(numeric) as f:
   tr=f['episode/transition'];actor=torch.from_numpy(tr['expert_actor_input_diagnostic'][:]);actual=torch.from_numpy(tr['expert_raw_policy_mean_before_clip'][:]);valid=torch.from_numpy(tr['dagger/expert_label_valid'][:]).bool()
  g=geometry[identity];assert sha256(g['cache'])==g['cache_sha256']
  with np.load(g['cache']) as f:condition=torch.from_numpy(f['condition'].copy())
  full=model(dict(is_train=False,prev_actions=None,obs=actor,seq_length=len(actor),rnn_states=zero(1)))['mus'];err=float((full-actual).abs().max());assert err<1e-4
  anchors=[i for i in range(128,len(actor),16) if valid[i] and measured_gate(condition[i:i+1],CENTER_PROFILE)[0]>0];assert anchors
  for length in [1,12,32,64,128]:
   window=torch.stack([actor[i-length+1:i+1] for i in anchors]);out=model(dict(is_train=False,prev_actions=None,obs=window.flatten(0,1),seq_length=length,rnn_states=zero(len(anchors))))['mus'].reshape(len(anchors),length,29)[:,-1]
   difference=(out.clamp(-1,1)-actual[anchors].clamp(-1,1)).abs().numpy();rows.append(dict(identity=identity,length=length,anchors=anchors,full_sequence_validation_max_abs=err,arm=stats(difference[:,:7]),hand=stats(difference[:,7:]),clipped_delta=difference.tolist()))
  print(identity,len(anchors),err,flush=True)
 summary=[]
 for length in [1,12,32,64,128]:
  a=np.concatenate([np.array(r['clipped_delta']) for r in rows if r['length']==length]);summary.append(dict(history_ticks_including_current=length,anchors=len(a),arm=stats(a[:,:7]),hand=stats(a[:,7:])))
 assert not torch.cuda.is_initialized();atomic_json(ROOT/'teacher_memory_span_v1.json',dict(complete=True,utc=time.time(),wall_s=time.time()-began,rows=rows,summary=summary,formal_updates=0,new_physics=0,labels_added=0,final_test_opened=False,scope='Original recorded teacher inputs, zero-state finite windows ending at fixed training anchors versus true full episode recurrence. Batched sequence inference first validated on complete actual histories. Native clipped action units, not radians, causal bottleneck proof or student improvement.'))
 print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
