import json,time,hashlib,importlib.util,copy
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np,h5py,torch
from visuotactile.models.native_dp import load_residual
from visuotactile.native_data import residual_batch
from visuotactile.position_control import processed_expert_target,project_processed_position_targets
from visuotactile.narrow_data import record,actual_configuration_labels
ROOT=Path('/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile/run/tight_gradient_diagnostic_20261112_01')
M=json.load(open(ROOT/'manifest.json'));torch.set_num_threads(2)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def check(eq,label):
 if not bool(eq): raise AssertionError(label)
def tensor(x):return torch.from_numpy(x[:])
def maxerr(a,b):return float((a-b).abs().max())
def flat(x):
 if isinstance(x,dict):
  for k,v in x.items():
   for sub,val in flat(v):yield (k+'/'+sub).rstrip('/'),val
 else:yield '',x
spec=importlib.util.spec_from_file_location('native_action','isaacsimenvs/tasks/play/utils/action_utils.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
report=dict(version='current_checkpoint_history_control_audit_v1',created_utc=time.time(),manifest_sha256=sha(ROOT/'manifest.json'),source_scope='Same fixed six complete episodes; no test22 reads; CPU only',transitions=[],models={},parity=[],stale_state_probe=[],formal_updates=0,kit_starts=0)
for item in M['selection']:
 e=item['source_entry'];key,meta,actual=record(e['path'],episode=e['episode'],privileged=False);q,qreport=actual_configuration_labels(e)
 a=dict(identity=item['identity'],partition=item['partition'],kind=item['kind'],ticks=len(q),q_after_before_exact=True,pre_action_target_observation_exact=True,issued_history_exact=True,physics_substeps_exact=True,u_expert_q_reached_distinct_max_rad=qreport['command_reached_max_abs_rad'])
 with h5py.File(e['path']) as f:
  g=f['episodes'][e['episode']];tr=g['transition'];obs=g['obs'];n=len(q)
  check(torch.equal(tensor(tr['time_before_s']),tensor(obs['time_s'])),'clock')
  if item['kind']=='correction':
   d=tr['dagger'];mask=tensor(d['expert_label_valid']).bool();src=tensor(d['control_source']);indices=tensor(d['expert_delay_index']).long();steps=tensor(d['expert_source_step']).long();qlen=tensor(d['expert_queue_length']);take=tensor(d['takeover_tick']);expected=(src==1)&(torch.arange(n)>=take+qlen-1)&(steps>=take)
   check(torch.equal(mask,expected),'takeover validity');check(not mask[:int(take[0])+int(qlen[0])-1].any(),'switch masked')
   clipped=tensor(d['expert_clipped_action']);raw=tensor(d['expert_raw_action']);delay=tensor(d['expert_delayed_action']);before=tensor(tr['target_before_rad']);target=tensor(tr['target_after_rad']);native=tensor(d['expert_native_target_rad'])
   check(torch.equal(raw.clamp(-1,1),clipped),'native raw mapped');check(torch.equal(steps,(torch.arange(n)-indices).clamp_min(0)),'delay source index');check(torch.equal(delay,clipped[steps]),'queue action')
   check(torch.equal(indices,tensor(tr['expert_bridge_delay_rng_draw'])),'one delay draw')
   check(torch.equal(tensor(d['previous_issued']),before),'previous target');check(torch.equal(tensor(d['u_expert'])[mask],target[mask]),'expert command label');check(torch.equal(tensor(d['q_reached'])[mask],q[mask]),'reached label')
   for name in ['position_requested_rad','position_applied_rad']:check(torch.equal(tensor(tr[name]),target),name)
   for name in ['actual_issued','actual_applied']:check(torch.equal(tensor(d[name]),target),name)
   check(torch.equal(tensor(tr['control_trace/applied_position_target_rad']),target),'executor control trace')
   check(not tensor(tr['control_trace/delay_enabled']).any(),'executor duplicate delay')
   limits=actual['joint_limits'];act=meta['config']['action'];p=NS(device='cpu',num_envs=n,step_dt=meta['control_dt'],_perm_canon_to_lab=torch.arange(29),_arm_joint_ids=torch.arange(7),_hand_joint_ids=torch.arange(7,29),_arm_lower=limits[:7,0],_arm_upper=limits[:7,1],_hand_lower=limits[7:,0],_hand_upper=limits[7:,1],_prev_targets=before.clone(),_cur_targets=before.clone(),cfg=NS(action=NS(**{k:act[k] for k in ['dof_speed_scale','arm_moving_average','hand_moving_average']}),domain_randomization=NS(use_action_delay=False,action_delay_max=0)))
   mod.apply_action_pipeline(p,delay);native_error=maxerr(p._cur_targets,native);check(native_error<=1e-6,'native mapped rad math')
   progressed,mapped=processed_expert_target(before,native,dict(arm=.5,hand=1.,hand_target_cap_rad_s=2.),1/60)
   check(torch.equal(mapped,tensor(d['expert_mapped_target_rad'])),'once speed');check(torch.equal(mapped[src.bool()],target[src.bool()]),'actual expert mapping');projected=project_processed_position_targets(target,before,limits,meta['execution_adapter']);check(torch.equal(projected,target),'shared execution feasible')
   a.update(valid_expert_ticks=int(mask.sum()),switch_tick=int(take[0]),first_valid_tick=int(mask.nonzero()[0]),delay_queue=int(qlen[0]),raw_to_native_mapping_max_rad=native_error,source_delay_exact=True,position_executor_second_delay=False,expert_postprocessing_once_exact=True,expert_labels_feasible=True,physical_submission_matches_recorded_target=True)
 for group,ident in M['models'].items():
  cp=item['cache'][group];r=torch.load(cp['path'],map_location='cpu',weights_only=False);check(sha(cp['path'])==cp['sha256'],'cache SHA');check(torch.equal(r['robot'],actual['robot']),'cache factual robot');check(torch.equal(r['time'],actual['time']),'cache clock');check(torch.equal(r['target'][r['supervision_mask']],actual['command'][r['supervision_mask']]),'cache command target')
  if group=='QG01':check(torch.equal(r['q_reached'][r['supervision_mask']],q[r['supervision_mask']]),'Q reached clean label')
  check(r['cache_identity']['base_checkpoint_sha256']==ident['dp_sha256'],'base paired');check(r['cache_identity']['data_sha256']==ident['data_sha256'],'data paired');check(r['cache_identity']['residual_statistics_sha256']==ident['command_statistics_sha256'],'command stats')
  cur=torch.arange(len(q))%12;check(torch.equal(r['plan_cursor'],cur),'cursor');check(torch.equal(r['plan_valid'],cur[:,None]+torch.arange(24)[None]<24),'plan mask');check(torch.equal(r['base'],r['plans'][:,0]),'nominal firstplan');check(torch.equal(r['previous_nominal'][1:],r['base'][:-1]),'prev nominal');check(not r['previous_nominal_valid'][0] and not r['robot'][0,176] and torch.equal(r['robot'][1:,116:145],actual['command'][:-1]),'t0/issued history')
 a['cache_actual_history_and_label_checks_both_groups']=True;report['transitions'].append(a)
 print('transition',a['identity'],flush=True)
(ROOT/'history_control_audit.json').write_text(json.dumps(report,indent=2))
for group,ident in M['models'].items():
 check(sha(ident['checkpoint'])==ident['checkpoint_sha256'],'rear SHA');check(sha(ident['dp_checkpoint'])==ident['dp_sha256'],'DP SHA')
 payload=torch.load(ident['checkpoint'],map_location='cpu',weights_only=False);c=payload['configuration'];check(c['base_sha256']==ident['dp_sha256'],'rear dp binding');check(c['execution_adapter']==ident['execution_adapter'],'adapter');check(sha(c['residual_statistics_path'])==ident['command_statistics_sha256'],'stats sha')
 model=load_residual(payload,'cpu').eval();stats=torch.load(c['residual_statistics_path'],map_location='cpu',weights_only=False)
 for k in ['robot_mean','robot_std','action_scale','action_offset']:check(torch.equal(getattr(model,k),stats[k]),'buffer '+k)
 report['models'][group]=dict(frontend_sha256=ident['dp_sha256'],backend_sha256=ident['checkpoint_sha256'],statistics_sha256=ident['command_statistics_sha256'],execution_adapter=ident['execution_adapter'],binding_passed=True)
 for item in M['selection']:
  r=torch.load(item['cache'][group]['path'],map_location='cpu',weights_only=False);n=len(r['robot']);start=time.time()
  with torch.no_grad():
   full,fullstate=model(residual_batch([r],0,n,'cpu'));parts=[];state=None
   for t in range(n):
    raw,state=model(residual_batch([r],t,t+1,'cpu'),state);parts.append(raw)
   single=torch.cat(parts,dim=1);chunks=[];cs=None
   for t in range(0,n,32):
    v,cs=model(residual_batch([r],t,min(n,t+32),'cpu'),cs);chunks.append(v)
   chunk=torch.cat(chunks,dim=1)
   action,_=model.compose(r['base'][None],full,r['gate'][None],r['limits'],previous=r['robot'][None,:,58:87]);single_action,_=model.compose(r['base'][None],single,r['gate'][None],r['limits'],previous=r['robot'][None,:,58:87])
  er=maxerr(full,single);ce=maxerr(full,chunk);check(er<2e-5 and ce<2e-5,'real full/chunk/tick parity')
  state_errors={k:maxerr(v,dict(flat(state))[k]) for k,v in flat(fullstate) if v.is_floating_point()};check(max(state_errors.values())<2e-5,'state parity')
  row=dict(group=group,identity=item['identity'],partition=item['partition'],ticks=n,raw_full_vs_tick_max_abs=er,raw_full_vs_32chunk_max_abs=ce,exec_command_full_vs_tick_max_rad=maxerr(action,single_action),state_max_abs=max(state_errors.values()),t0_included=True,replan_boundaries=n//12,whole_prefix_replayed=True,wall_s=time.time()-start)
  report['parity'].append(row);print('parity',group,item['identity'],er,flush=True)
 # Quantify the exact training approximation on the first selected training correction.
 item=next(x for x in M['selection'] if x['kind']=='correction' and x['partition']=='train');r=torch.load(item['cache'][group]['path'],map_location='cpu',weights_only=False);model=load_residual(payload,'cpu').train();start=(item['first_supervised_tick']//32)*32;end=start+32
 with torch.no_grad():
  state=None
  for t in range(0,start,32):_,state=model(residual_batch([r],t,min(start,t+32),'cpu'),state)
 raw,old_state=model(residual_batch([r],start,end,'cpu'),state);action,delta=model.compose(r['base'][None,start:end],raw,r['gate'][None,start:end],r['limits'],previous=r['robot'][None,start:end,58:87]);mask=r['supervision_mask'][None,start:end].float();early=torch.arange(start,end)<item['first_supervised_tick']+48;mask=mask*torch.where(early[None],3.,1.);loss=model.objective(action,r['target'][None,start:end],delta,mask)
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();detach=lambda x:{k:detach(v) for k,v in x.items()} if isinstance(x,dict) else x.detach()
 with torch.no_grad():
  stale,_=model(residual_batch([r],end,end+32,'cpu'),detach(old_state));freshstate=None
  for t in range(0,end,32):_,freshstate=model(residual_batch([r],t,min(end,t+32),'cpu'),freshstate)
  fresh,_=model(residual_batch([r],end,end+32,'cpu'),freshstate)
  sa,_=model.compose(r['base'][None,end:end+32],stale,r['gate'][None,end:end+32],r['limits'],previous=r['robot'][None,end:end+32,58:87]);fa,_=model.compose(r['base'][None,end:end+32],fresh,r['gate'][None,end:end+32],r['limits'],previous=r['robot'][None,end:end+32,58:87])
 report['stale_state_probe'].append(dict(group=group,identity=item['identity'],single_disposable_updates=1,update_window=[start,end],comparison_window=[end,end+32],raw_max_abs=maxerr(stale,fresh),raw_rms=float((stale-fresh).square().mean().sqrt()),exec_command_max_rad=maxerr(sa,fa),scope='One fresh-optimizer exact formal LR/update on real current checkpoint. State carried from pre-update model vs rebuilt current-weight prefix. This quantifies mismatch, not task-failure causality.'))
 (ROOT/'history_control_audit.json').write_text(json.dumps(report,indent=2))
report.update(completed_utc=time.time(),passed=True,disposable_updates=2,recovery_closed_loop=dict(completed=False,kit_starts=0,reason='No validated complete switch-state restore in existing collector. Initial export explicitly lacks PhysX solver/contact/broadphase state; observable restore also lacks sensor/history/observation-delay state. RecordedReplayEnv is native-event replay, not validated complete-policy takeover-state reconstruction. Prefix replay state drift was not measured in this CPU audit; active formal Kit collection not interrupted.',conclusion='Offline history parity and real labels do not prove physical recovery ability.'))
(ROOT/'history_control_audit.json').write_text(json.dumps(report,indent=2));print('COMPLETE',flush=True)
