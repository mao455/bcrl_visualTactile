"""Recompute completed study evidence without restarting training or physics."""
from pathlib import Path
import json,gzip,shutil,time
import numpy as np
import torch
from visuotactile.vitac_report import collect,write_csv,export_evaluation,paired_interval
from visuotactile.vitac_data import read_json
from visuotactile.vitac_training import sha
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_execution import BlockExecution
import collections
root=Path(__file__).resolve().parent;project=Path.cwd()
assert read_json(root/'pipeline_complete.json')['final32_attempts_exhausted']
assert read_json(root/'candidate/training/complete.json')['successful_updates']==28560
from visuotactile.vitac_execution_diagnostics import offline
if not (root/'offline/new_first/complete.json').exists():offline(root,root/'candidate/training/epoch60.pt','new_first')
rows,summary=collect(root)
collect(root,'aggregation_development',read_json('configs/vitacformer_execution_development.json')['roles'])
index={(x['family'],x['role']):x for x in rows}
families=read_json(root/'evaluation_registration.json')['families']
aligned=[s['family'] for s in families if all(index[(s['family'],r)]['software_complete'] and index[(s['family'],r)]['legal'] for r in ('latest60','author10'))]
main=paired_interval([index[(f,'latest60')]['strict_success'] for f in aligned],[index[(f,'author10')]['strict_success'] for f in aligned])
atomic_json(root/'main_comparison.json',dict(left='latest60',right='author10',**main))
audits=[]
for stage in ('aggregation_development','final32'):
 for p in sorted((root/stage).glob('family*/*/result.json')):
  result=read_json(p);d=p.parent
  if not result.get('legal'):continue
  layout=read_json(d/'actual_layout_admission.json');assert layout['passed']
  if result.get('policy_kind')!='vitacformer':continue
  step=np.load(d/'execution_steps.npz');trace=np.load(d/'trace.npz');plans=np.load(d/'plans.npz')['plans']
  n=result['steps'];execution=result['execution'];stride=execution['planning_stride']
  assert np.array_equal(step['tick'],np.arange(n))
  assert np.array_equal(np.flatnonzero(step['queried']),np.arange(0,n,stride))
  assert len(plans)==len(np.arange(0,n,stride))==result['native_inference']['batch_observed_counts']['queries']
  selector=BlockExecution(execution);selected=[]
  for tick in range(n):
   if tick%stride==0:selector.query(tick,plans[tick//stride])
   selected.append(selector.action(tick))
  select_error=float(np.abs(np.asarray(selected)-trace['nominal']).max())
  assert select_error<1e-6
  queries=read_json(d/'sensor_query_timestamps.json')['queries']
  for q in queries:
   assert max(q['camera_s']+q['proprio_arrival_s']+q['tactile_arrival_s'])<=q['simulation_s']+1e-7
   assert np.max(np.abs(np.asarray(q['anchor_q_rad'])-step['q_before'][q['tick']]))<1e-6
  prior=read_json(d/'deterministic_prior_start.json');assert prior['prior']=='z=0' and not prior['action_posterior'] and not prior['sampling_rng']
  assert not result['expert_permission'] and not result['expert_shadow_computed']
  timing=result['native_inference'];assert not timing['action_posterior'] and not timing['teacher_future'] and not timing['dino'] and not timing['diffusion']
  assert result['actuator_target_max_error']<1e-6 and result['execution_command_feedback_max_error']<1e-6
  errors={}
  for name,delta in [('projection',trace['command']-trace['nominal']),('application',trace['target']-trace['command']),('q_reached_vs_applied',trace['joint']-trace['target'])]:
   for part,s in [('arm',slice(0,7)),('hand',slice(7,29))]:
    a=np.abs(delta[:,s]);errors[name+'_'+part+'_mae_rad']=float(a.mean());errors[name+'_'+part+'_max_rad']=float(a.max())
  e2e=step['end_to_end_wall_s'] if 'end_to_end_wall_s' in step.files else None
  audits.append(dict(stage=stage,case=d.name,steps=n,queries=len(plans),execution=execution,selection_error_rad=select_error,
   query_p50_s=timing['summary']['query_wall_s']['p50'],query_p95_s=timing['summary']['query_wall_s']['p95'],
   role_control_p50_s=timing['summary']['control_wall_s']['p50'],role_control_p95_s=timing['summary']['control_wall_s']['p95'],
   end_to_end_p50_s=None if e2e is None else float(np.median(e2e)),end_to_end_p95_s=None if e2e is None else float(np.quantile(e2e,.95)),
   episode_wall_s=result['wall_s'],simulation_s=n/60,simulated_seconds_per_wall_second=n/60/result['wall_s'],**errors))
for pair in summary['initial_pairs']:
 if pair['initial_pairing'] is not None:assert pair['initial_pairing']['passed']
freeze=read_json(root/'final32/freeze.json')
for path,h in freeze['source_sha256'].items():assert sha(path)==h,path
for role,pair in freeze['pairs'].items():
 for k in (['checkpoint'] if pair.get('policy_kind')=='vitacformer' else ['frontend','backend']):assert sha(pair[k])==pair[k+'_sha256']
atomic_json(root/'execution_clock_and_command_audit.json',dict(passed=True,rows=audits,scope='Per actual V control transition; end-to-end is synchronized shared controller call through two physical substeps, includes other active roles. Early old development cases missing this timing are not rerun. q_reached is measured after that transition, and is never called submitted-target agreement.'))
write_csv(root/'execution_clock_and_command_audit.csv',audits)
evidence=project/'research_docs/evidence'/root.name;evidence.mkdir(parents=True,exist_ok=True)
for folder,names in [('',('evaluation_registration.json','environment.json','initialization_audit.json','execution_numerical_acceptance.json','training_preregistration.json','raw_source_protection_audit.json','pipeline_owner.json','pipeline_complete.json','pipeline_exit.json','independent_final_reload.json','expert_positive_acceptance.json','timing_instrumentation_amendment.json','main_comparison.json','execution_clock_and_command_audit.json','execution_clock_and_command_audit.csv','branch_checkout_repair.json','cleanup_dry_inventory.json')),('data',('data_contract.json','normalization.json','prepare_complete.json','small_acceptance_complete.json','live_offline_input_parity.json','live_offline_input_parity60.json')),('candidate',('locked_config.json','training_session_binding.json'))]:
 for name in names:
  p=root/folder/name
  if p.exists():
   q=evidence/folder/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
training=evidence/'candidate/training';training.mkdir(parents=True,exist_ok=True)
for name in ['initialization.json','curves.json','complete.json','lr_mass.json']:shutil.copy2(root/'candidate/training'/name,training/name)
with (root/'candidate/training/updates.jsonl').open('rb') as src,gzip.open(training/'updates.jsonl.gz','wb') as dst:shutil.copyfileobj(src,dst)
saved=torch.load(root/'candidate/training/resume.pt',map_location='cpu',weights_only=False,mmap=True);coverage=saved['coverage']
assert int(coverage.min())==int(coverage.max())==60
records=torch.load(root/'data/records.pt',map_location='cpu',weights_only=False,mmap=True)
anchors=[dict(identity=identity,anchor=int(a),successful_update_visits=int(coverage[i])) for i,(identity,a) in enumerate((identity,int(a)) for identity,r in records.items() if r['entry']['split']=='train' for a in np.flatnonzero(r['legal']))]
write_csv(training/'anchor_coverage.csv',anchors)
atomic_json(training/'coverage_summary.json',dict(anchors=len(anchors),min=int(coverage.min()),max=int(coverage.max()),updates=saved['updates'],epochs=len(saved['history'])))
for stage in ('aggregation_development','final32'):
 export_evaluation(root/stage,evidence/stage)
 for name in ('per_family.csv','summary.json'):
  shutil.copy2(root/stage/name,evidence/stage/name)
 for p in (root/stage).glob('family*/*/execution_steps.npz'):
  q=evidence/p.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
for folder in [root/'offline',root/'owners']:
 for p in folder.rglob('*'):
  if p.is_file() and p.suffix in ['.json','.npz']:
   q=evidence/p.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
for p in root.glob('*.py'):shutil.copy2(p,evidence/p.name)
for p in root.glob('expert_positive_native*'):
 if p.is_dir():export_evaluation(p,evidence/p.name)
# Completion marker is written after all tables and curves are exported.
print(json.dumps(summary['policies'],indent=2));print('primary',main)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
history=read_json(training/'curves.json');epochs=[x['epoch'] for x in history]
fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
for ax,key,title in zip(axes,['l1','l1_tac','kl'],['Action L1','Future tactile L1','Posterior KL']):
 ax.plot(epochs,[x['training'][key] for x in history],label='Training posterior')
 if key!='kl':ax.plot(epochs,[x['validation'][key] for x in history],label='Validation prior z0')
 else:ax.set_yscale('log')
 ax.axvline(45.5,color='gray',ls='--');ax.set(title=title,xlabel='Complete traversal');ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('ViTacFormer seed1, public first readout, fixed epoch60')
for ext in ['png','pdf']:fig.savefig(training/('learning_curves.'+ext),dpi=180)
plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3.6),layout='constrained')
for key,label in [('slot0_mae_rad','Slot0'),('full_block_valid_mae_rad','Full block valid slots')]:ax.plot(epochs,[x['validation'][key] for x in history],label=label)
ax.set(xlabel='Complete traversal',ylabel='Validation MAE (rad)',title='Prior z0 and predicted future tactile');ax.grid(alpha=.2);ax.legend()
fig.savefig(training/'validation_radian_errors.png',dpi=180);plt.close(fig)

atomic_json(root/'audit_export_complete.json',dict(passed=True,utc=time.time(),evidence=str(evidence)))
