"""Prepare, but never dispatch, a matched rear-geometry control after full development closes."""
import argparse,copy,json,subprocess,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.sensor_feedback import profile
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def prepare(reason):
 audit=read(ROOT/'front_geometry_audit_v2/summary.json')
 assert all(v['opportunities']==8 and v['legal_complete']==8 for v in audit['summaries'])
 sensor=profile(ROOT/'sensor_geometry_cache_correction_v1')
 jobs=[]
 for role,k,h in [('A',6,24),('B',3,12)]:
  learning=ROOT/f'front_geometry_{role}_e60_attempt01';evaluation=ROOT/f'front_geometry_eval_{role}_e60_attempt01'
  assert read(learning/'project_exit.json')['children_reaped'] and read(evaluation/'project_exit.json')['children_reaped']
  source=learning/role/'backend'/role;index=read(source/'nominal/index.json');cfg=read(source/'configuration.json')
  v=cfg['residual_pair'];assert v.get('sensor_geometry') is None
  assert index['planning_cadence']['horizon']==h and index['planning_cadence']['planning_stride']==k
  assert read(learning/role/'training/deployment_selection.json')['sha256']==index['base_sha256']
  root=ROOT/f'dual_geometry_{role}_rear60_attempt01';root.mkdir(exist_ok=False)
  session=read(ROOT/'session.json');session.update(resource_root=str(root),owned_worker_roots=[str(root)])
  atomic_json(root/'session.json',session)
  allocator=learning/'cuda_allocator_policy.json'
  if allocator.exists():atomic_json(root/'cuda_allocator_policy.json',read(allocator))
  dest=root/role;dest.mkdir();(dest/'training').mkdir()
  for name in ['state_data','nominal']:(dest/name).symlink_to(source/name,target_is_directory=True)
  original_parent=copy.deepcopy(v['continuation_from'])
  v.update(sensor_geometry=sensor,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   source_sha256={str(p):sha256(p) for folder in ['tools','visuotactile'] for p in sorted((PROJECT/folder).rglob('*.py'))})
  local=read(source/'session.json');local.update(resource_root=str(root),owned_worker_roots=[str(root)],residual_pair=v)
  atomic_json(dest/'session.json',local);atomic_json(dest/'configuration.json',cfg)
  atomic_json(dest/'cache_reuse.json',dict(source=str(source/'nominal'),index_sha256=sha256(source/'nominal/index.json'),
   data_sha256=sha256(source/'state_data/data.json'),original_cache_written=False,
   rationale='Exact same fixed frontend60, H/K, data, supervision, action affine; add current estimated52 geometry to rear feedback'))
  atomic_json(root/'registration.json',dict(utc=time.time(),role=role,H=h,K=k,ddim=16,rear_epochs=60,
   frontend_frozen_sha256=index['base_sha256'],same_original_rear_parent=original_parent,
   data_sha256=index['data_sha256'],statistics_sha256=index['statistics_sha256'],
   control_complete_learning=str(learning),control_autonomy_summary=str(ROOT/'front_geometry_audit_v2/summary.json'),
   control_autonomy_summary_sha256=sha256(ROOT/'front_geometry_audit_v2/summary.json'),
   reason=reason,selection='Fixed comparison_epoch_60.pt; no validation checkpoint selection',
   comparison='Same frontend/cache/parent/data/60epochs as front-only geometry control; rear geometry branch only',
   estimator_unchanged=True,front_geometry_unchanged=True,final_test_opened=False,expert_at_inference=False))
  job=PROJECT/'configs/experiments/ab_next_stage_20261203'/f'{root.name}.json'
  atomic_json(job,dict(version='tight_project_job_v1',operation='train',resource_root=str(root),
   stages=[dict(entry='backend_train',args=['--job','state','--root',str(dest),'--output',str(dest/'training')])]))
  jobs.append(dict(role=role,root=str(root),job=str(job)))
 print(json.dumps(jobs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reason',required=True);prepare(p.parse_args().reason)
