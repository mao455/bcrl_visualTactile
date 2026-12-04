"""Stage explicit sensor-target learning; never install or start implicitly."""
import ast,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT

stage=ROOT/'staging/sensor_target_integration';stage.mkdir(exist_ok=False)
def original(name,path):
 text=(PROJECT/path).read_text();(stage/('original_'+name)).write_text(text);return text
def replace(text,old,new):
 assert text.count(old)==1,(old,text.count(old));return text.replace(old,new)
text=original('anchor_continue.py','visuotactile/anchor_continue.py')
old="    from .fresh_recovery import fresh_recovery_plan\n    fresh_weighting,_,fresh_population=fresh_recovery_plan(data,v,records)"
new="""    if v.get('sensor_teacher_supervision') is not None:
        if (v.get('local_feedback_adapter') is None or v.get('recorded_shadow_supervision') is not None
                or v.get('fresh_recovery_weighting') is not None or v.get('recovery_prefix') is not None):
            raise ValueError('Sensor teacher targets require an isolated frozen-core local-head contrast')
        from .sensor_target_supervision import attach as attach_sensor_targets
        configuration['sensor_teacher_supervision_audit']=attach_sensor_targets(records,data,v['sensor_teacher_supervision'],v['sensor_geometry'])
        configuration['teacher_supervision']='unexecuted_sensor_conditioned_teacher_on_original_executed_mask'
        configuration['history']='Actual causal recorded history; original mask unchanged; training targets are unexecuted sensor-conditioned current teacher means, with no random action delay; original executed targets retained separately'
    from .fresh_recovery import fresh_recovery_plan
    fresh_weighting,_,fresh_population=fresh_recovery_plan(data,v,records)"""
(stage/'anchor_continue.py').write_text(replace(text,old,new))
text=original('ab_local_feedback.py','tools/ab_local_feedback.py')
old=" assert all(torch.equal(value.cpu(),model.state_dict()[key].cpu()) for key,value in saved['model'].items())"
new=""" if v.get('sensor_teacher_supervision') is not None:
  assert cfg['teacher_supervision']=='unexecuted_sensor_conditioned_teacher_on_original_executed_mask'
  assert torch.equal(record['sensor_teacher_supervision_mask'],original_record['supervision_mask'])
  assert torch.equal(record['executed_target_retained'],original_record['target'])
  mask=record['sensor_teacher_supervision_mask'];assert (record['target'][mask]!=original_record['target'][mask]).any()
  assert torch.equal(record['target'][~mask],original_record['target'][~mask])
 assert all(torch.equal(value.cpu(),model.state_dict()[key].cpu()) for key,value in saved['model'].items())"""
text=replace(text,old,new)
text=replace(text,"  training_supervision_contract=cfg.get('teacher_supervision'),","  sensor_teacher_unexecuted_ticks=int(record.get('sensor_teacher_supervision_mask',torch.zeros_like(record['supervision_mask'])).sum()),\n  training_supervision_contract=cfg.get('teacher_supervision'),")
(stage/'ab_local_feedback.py').write_text(text)
text=original('tight_project.py','tools/tight_project.py')
text=replace(text,'ENTRIES = {','ENTRIES = {\n    "ab_sensor_targets": ("train", "tools.ab_sensor_targets", []),')
(stage/'tight_project.py').write_text(text)
shutil.copy2(ROOT/'staging/sensor_target_supervision.py',stage/'sensor_target_supervision.py')
(stage/'ab_sensor_targets.py').write_text('''"""Bind explicitly unexecuted sensor-conditioned targets to rear training."""
import argparse,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.training_resources import atomic_json
def configure(root,role):
 from tools.ab_reinitialized_local import configure as base
 reg=read(root/'registration.json');decision=read(ROOT/'sensor_target_r04_learning_decision.json')
 assert decision['proceed'] and read(ROOT/'fresh_development16_20261204_01/audit_v1/summary.json')['complete']
 base(root,role)
 for dest in [root/role/'backend',root/role/'backend'/role]:
  for name in ['configuration.json','session.json']:
   p=dest/name;obj=read(p);v=obj['residual_pair']
   v.update(sensor_teacher_supervision=reg['sensor_teacher_supervision'],selection='Fixed comparison_epoch_60.pt; same mask and updates as center control; unexecuted sensor-conditioned teacher targets')
   atomic_json(p,obj)
 atomic_json(root/'sensor_teacher_ready.json',dict(utc=time.time(),executed=False,profile=reg['sensor_teacher_supervision']))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['configure']);p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();configure(a.root,a.role)
''')
dest=ROOT/'staging/sensor_target_learning';dest.mkdir(exist_ok=False)
base=ROOT/'staging/center_gate_learning'
for p in base.glob('*.py'):
 text=p.read_text().replace('center_local','sensor_target').replace('center_gate_learning','sensor_target_learning')
 if p.name=='prepare_learning.py':
  text=text.replace("read(ROOT/'reinitialized_local_r04_audit_v1/summary.json')","read(ROOT/'fresh_development16_20261204_01/audit_v1/summary.json')")
  text=text.replace('center_gate_installation.json','sensor_target_installation.json')
  text=replace(text,"sensor=sensor,adapter=PROFILE,learning_rate=1e-4", "sensor=sensor,adapter=PROFILE,sensor_teacher_supervision=read(ROOT/'sensor_aligned_targets_contract_v2/profile.json'),learning_rate=1e-4")
  text=replace(text,"dict(entry='ab_reinitialized_local',args=['configure'","dict(entry='ab_sensor_targets',args=['configure'")
  start=text.index("   rationale=");end=text.index("   formal_frontend_updates",start)
  text=text[:start]+"""   rationale='Fresh16 selected local candidates A2/16 and B3/16 remain weak; recurrent head did not establish reliable gain. Native noisy-delayed teacher inputs and current sensor inputs differ materially. Test target consistency with the identical simpler center adapter.',
   selection='Fixed comparison_epoch_60.pt after exactly60fullpasses/9311updates; no validation selection; both already opened8family cohorts then decision',
   scope='Same110train6validation, original frozen full parents, center adapter and initialization, original mask, nominal, affines, estimator and execution. Only22422rear training targets replaced by explicitly unexecuted sensor-conditioned teacher means without random action delay. Validation original executed labels unchanged. No shadow prefix overlay.',
   gate='Same sensor center distance gate, full<=60mm and zero>=80mm; lost/stale rejection unchanged',
   exposure='22422unexecuted suggested targets on original mask,15766gatepositive,each60distinct updates. Original executed targets retained but not current training targets.',
"""+text[end:]
 elif p.name=='launch_learning_attempt01.py':
  text=text.replace("assert read(ROOT/'reinitialized_local_r04_eval_transition03.json')['finished_utc']","assert read(ROOT/'fresh_development16_20261204_01/audit_v1/summary.json')['complete']")
  text=text.replace("read(ROOT/'reinitialized_local_r04_eval_transition03.json')['attempts']","read(ROOT/'fresh_development16_20261204_01/transition.json')['attempts']")
  text=text.replace('same repaired-estimator cache, center gate, validated history reuse','same repaired-estimator cache,center gate,22422unexecuted sensor-conditioned teacher targets,validated frozen history reuse')
 elif p.name=='prepare_trained_eval.py':
  text=text.replace('Center-distance local gate: same110/frozen parents and fixed60 learning with matched current-sensor reacquisition; original affines; opened old8/fresh8 development, no expert','Sensor-conditioned unexecuted target learning: same110/frozen parents,center architecture and fixed60learning; original masks/affines and unchanged repaired estimator; opened old8/fresh8,no expert at inference')
 elif p.name=='audit_trained_eval.py':
  text=text.replace("ROOT.glob(f'reinitialized_local_r04_eval_{role}_e60_attempt*')","ROOT.glob(f'center_local_r04_eval_{role}_e60_attempt*')")
  text=text.replace('Matched repaired-estimate local60 complete policy with original maximum-keypoint gate','Matched center-gate local60 complete policy trained on original executed targets')
  start=text.index("        comparison_scope='");end=text.index("')",start)
  text=text[:start]+"        comparison_scope='Same110,original full parents,center-gate architecture,60passes/9311updates,original masks and sensor estimates; only rear targets use explicit unexecuted sensor-conditioned current teacher means without random action delay. Both cohorts are already opened development."+text[end:]
 if p.name in ['audit_training.py','audit_complete.py']:
  text=text.replace('legal_tick_population','original_executed_mask_tick_population').replace('legal_ticks','original_mask_ticks')
  text=text.replace('legal teacher label','unexecuted sensor-teacher target on original mask').replace('full legal-tick ledger','full original-mask ledger')
  text=text.replace('native supervision mask','unchanged native supervision mask for unexecuted sensor-teacher targets')
 if p.name=='audit_training.py':
  text=replace(text,"    reg=read(parent/'registration.json')\n    original=", "    reg=read(parent/'registration.json')\n    attachment=payload['configuration']['sensor_teacher_supervision_audit']\n    assert payload['configuration']['teacher_supervision']=='unexecuted_sensor_conditioned_teacher_on_original_executed_mask'\n    assert attachment['manifest_sha256']==reg['sensor_teacher_supervision']['manifest_sha256'] and attachment['replaced_ticks']==22422 and attachment['executed'] is False\n    original=")
 if p.name=='audit_complete.py':
  text=text.replace("  original_executed_mask_tick_population=", "  unexecuted_training_targets=True,original_executed_mask_tick_population=")
 ast.parse(text);(dest/p.name).write_text(text)
for p in stage.glob('*.py'):ast.parse(p.read_text())
print('Staged explicit source/target contract and finite training/evaluation scripts')
