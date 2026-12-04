from pathlib import Path
from tools.ab_next_stage import ROOT
src=ROOT/'staging/reliable_gate_learning';out=ROOT/'staging/sensor_teacher01_learning'
for name in ['prepare_learning.py','launch_learning_attempt01.py','advance_learning_eval.py','audit_training.py','prepare_trained_eval.py','audit_complete.py','audit_trained_eval.py','audit_trained_geometry.py']:
 s=(src/name).read_text().replace('reliable_local_r04','sensor_teacher01_local').replace('reliable_gate_learning','sensor_teacher01_learning')
 if name=='prepare_learning.py':
  start=s.index(' assert read(ROOT/');end=s.index(' source=',start)
  s=s[:start]+" source_root=ROOT/'sensor_teacher_round01_attempt01/learning_data_attempt01'\n assert read(source_root/'project_exit.json')['children_reaped'] and read(source_root/'project_complete.json')['stages']==3\n assert read(ROOT/'sensor_teacher01_learning_decision.json')['proceed']\n assert read(ROOT/'sensor_teacher01_source_installation.json')['installed']\n"+s[end:]
  s=s.replace('RELIABLE_PROFILE as PROFILE','CENTER_PROFILE as PROFILE').replace("ROOT/'correction_round04_attempt01/learning_data_attempt02'","source_root").replace('sensor_geometry_reinitialize_r04_v1','sensor_geometry_sensor_teacher01_v1')
  s=s.replace("actual_ids=[r['identity'] for r in read(source/'registration.json')['admission_receipts']]","actual_ids=read(source/'A/state_data/data.json')['aggregation']['new_training_ids']")
  start=s.index(" gate_identity='r04_A_");end=s.index(' ordered_ids=',start)
  s=s[:start]+" gate_identity=max(eligibility)[1]\n"+s[end:]
  needle=' del records\n';assert needle in s
  s=s.replace(needle,""" del records
 data=read(source/'A/state_data/data.json');raw=torch.load(source/'A/state_data/numeric.pt',map_location='cpu',weights_only=False)
 ids=data['splits']['train'];masks={i:raw['records'][i]['supervision_mask'].bool() for i in ids};generator=torch.Generator().manual_seed(2026111404);predicted_updates=0
 for epoch in range(60):
  order=[ids[i] for i in torch.randperm(len(ids),generator=generator).tolist()]
  for offset in range(0,len(order),4):
   selected=order[offset:offset+4];length=max(len(masks[i]) for i in selected);mass=0
   for first in range(0,length,32):
    stop=min(first+32,length);mass+=sum(int(masks[i][first:stop].sum()) for i in selected)
    if mass and (mass>=128 or stop==length):predicted_updates+=1;mass=0
   assert mass==0
 gate_population=0
 for identity in ids:
  with np.load(geometry[identity]['cache']) as values:condition=torch.from_numpy(values['condition'].copy())
  gate_population+=int(((measured_gate(condition,PROFILE)>0)&masks[identity]).sum())
 assert len(ids)==118 and sum(int(m.sum()) for m in masks.values())==24983
""")
  s=s.replace("actual_new_ids=ordered_ids,actual_gate_identity=gate_identity,","actual_new_ids=ordered_ids,actual_gate_identity=gate_identity,predicted_updates=predicted_updates,expected_legal_population=24983,expected_gradient_eligible_population=gate_population,nominal_script=str(ROOT/'staging/sensor_teacher01_learning/reuse_nominal.py'),nominal_script_sha256=sha256(ROOT/'staging/sensor_teacher01_learning/reuse_nominal.py'),")
  s=s.replace('Complete595frame R04 source with both reliable and unreliable current observations; real CUDA initial/update/serial-cache gate, original401mask labels','Largest eligible new actual full demonstration, deterministic identity tie-break; center positive and zero gate CUDA checks')
  s=s.replace("ROOT/'sensor_teacher01_local_learning_decision.json'","ROOT/'sensor_teacher01_learning_decision.json'")
  s=s.replace('Fixed comparison_epoch_60.pt, original110train/6validation,60completepasses/9311updates, no validation selection','Fixed comparison_epoch_60.pt,118train/6validation,60completepasses,predicted update count separately registered,no validation selection')
  s=s.replace('Same center-control parent, original executed targets, data, initial tensors, affines, repaired estimator, nominal, DDIM16,H/K and execution. Only the additive adapter gate changes to current lost/stale quality alone; distance no longer suppresses corrections.','Add8 actual full sensor-conditioned expert demonstrations to110; same centerMLP, original frozen complete parents and common initialization, affines, repaired estimator,DDIM16,H/K and executor. Data and update count change, not equal-update control.')
  s=s.replace('One when current measured lost<0.5 and stale<=4ticks; otherwise exactly zero; no truth, no phase takeover, no expert at deployment.','Estimated center-distance full<=60mm, zero>=80mm, linear between; current lost/stale rules retained; no expert or truth at deployment.')
  s=s.replace('22422original executed labels,22224quality-positive labels,each60distinct updates; eligibility is not proof of an individually nonzero label gradient','24983actual executed labels, each60distinct updates; gate-positive ledger separately registered; eligibility is not proof of individual nonzero gradient')
  s=s.replace("dict(entry='ab_reinitialized_local',args=['reuse','--root',str(root),'--role',role])","dict(entry='ab_sensor_teacher_nominal',args=['--root',str(root),'--role',role])")
 elif name=='launch_learning_attempt01.py':
  s=s.replace("ROOT/'sensor_teacher01_local_learning_decision.json'","ROOT/'sensor_teacher01_learning_decision.json'")
  start=s.index("assert read(ROOT/'sensor_target");end=s.index('record=',start)
  s=s[:start]+"assert read(ROOT/'sensor_teacher_round01_attempt01/learning_data_attempt01/project_exit.json')['children_reaped']\n"+s[end:]
  s=s.replace('Same110train6val,60completepasses,9311updates,original frozen parents, same repaired-estimator cache, quality-only gate; original executed labels, validated history reuse','118train6val,60completepasses,registered predicted updates,original frozen parents,center gate and matched repaired-estimator cache; actual executed labels, validated frozen history reuse')
 elif name=='audit_training.py':
  s=s.replace("actual_new={x['identity'] for x in read(ROOT/'correction_round04_attempt01/learning_data_attempt02/registration.json')['admission_receipts']}","actual_new=set(data['aggregation']['new_training_ids'])")
  s=s.replace("payload['updates']==9311","payload['updates']==reg['predicted_updates']")
  s=s.replace("==22224","==reg['expected_gradient_eligible_population']")
  s=s.replace('sensor_geometry_reinitialize_r04_v1','sensor_geometry_sensor_teacher01_v1').replace('new_corrections=reports','new_full_demonstrations=reports')
 elif name=='prepare_trained_eval.py':
  s=s.replace('sensor_geometry_reinitialize_r04_v1','sensor_geometry_sensor_teacher01_v1')
  s=s.replace('Current-quality-only adapter gate: original110/6,executed targets,frozen complete parents,60passes/9311updates,repaired estimator,original affines; opened old8/fresh8,zero expert','Center gate:118/6 with8new actual executed full demonstrations,original complete frozen parents,60passes,repaired estimator,original affines; opened old8/fresh8,zero expert')
 elif name=='audit_trained_eval.py':
  s=s.replace('Same110/6,original executed targets,parents,initialization,60passes/9311updates,affines,nominal,current repaired sensor,DDIM16,H/K and actuator; only local correction gate changes from center distance to lost/stale quality alone. Opened development, no final test.','118/6 versus original110/6,8new actual executed full demonstrations,original complete parents,common initialization,60passes,affines,repaired sensor,DDIM16,H/K and actuator; data and update count both change. Opened development, no final test.')
 elif name=='audit_trained_geometry.py':s=s.replace('RELIABLE_PROFILE','CENTER_PROFILE')
 (out/name).write_text(s)
