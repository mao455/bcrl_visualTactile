"""Stage finite quality-gate comparison; requires a later explicit closed-result decision."""
import ast
from tools.ab_next_stage import ROOT,PROJECT
stage=ROOT/'staging/reliable_gate';dest=ROOT/'staging/reliable_gate_learning';dest.mkdir(exist_ok=False)
s=(PROJECT/'tools/ab_local_feedback.py').read_text();(stage/'original_ab_local_feedback.py').write_text(s)
s=s.replace('far_raw_and_inherited_recurrent_state_exact_after_updates=True,near_raw_max_change=near_change','zero_gate_raw_and_inherited_recurrent_state_exact_after_updates=True,positive_gate_raw_max_change=near_change')
(stage/'ab_local_feedback.py').write_text(s)
for p in (ROOT/'staging/center_gate_learning').glob('*.py'):
 s=p.read_text().replace('center_local','reliable_local').replace('center_gate_learning','reliable_gate_learning')
 if p.name=='prepare_learning.py':
  s=s.replace('from visuotactile.local_feedback_adapter import CENTER_PROFILE as PROFILE','from visuotactile.local_feedback_adapter import RELIABLE_PROFILE as PROFILE')
  s=s.replace('reinitialized_local_r04_audit_v1','sensor_target_r04_audit_v1').replace('center_gate_installation.json','reliable_gate_installation.json')
  start=s.index('   rationale=');end=s.index('   formal_frontend_updates',start)
  s=s[:start]+"""   rationale=read(ROOT/'reliable_local_r04_learning_decision.json')['rationale'],
   selection='Fixed comparison_epoch_60.pt, original110train/6validation,60completepasses/9311updates, no validation selection',
   scope='Same center-control parent, original executed targets, data, initial tensors, affines, repaired estimator, nominal, DDIM16,H/K and execution. Only the additive adapter gate changes to current lost/stale quality alone; distance no longer suppresses corrections.',
   gate='One when current measured lost<0.5 and stale<=4ticks; otherwise exactly zero; no truth, no phase takeover, no expert at deployment.',
   exposure='22422original executed labels,22224quality-positive labels,each60distinct updates; eligibility is not proof of an individually nonzero label gradient',
"""+s[end:]
  s=s.replace("Actual R04 source with401 legal labels and original keypoint gate108 positive labels, center gate340 positive labels; complete595frame GPU initial/update/serial-cache gate; population and formal budgets unchanged", "Complete595frame R04 source with both reliable and unreliable current observations; real CUDA initial/update/serial-cache gate, original401mask labels")
 elif p.name=='launch_learning_attempt01.py':
  s=s.replace('reinitialized_local_r04_eval_transition03.json','sensor_target_r04_eval_transition01.json').replace('center gate','quality-only gate; original executed labels')
 elif p.name=='audit_training.py':
  s=s.replace('==15766','==22224')
 elif p.name=='prepare_trained_eval.py':
  s=s.replace('Center-distance local gate: same110/frozen parents and fixed60 learning with matched current-sensor reacquisition; original affines; opened old8/fresh8 development, no expert','Current-quality-only adapter gate: original110/6,executed targets,frozen complete parents,60passes/9311updates,repaired estimator,original affines; opened old8/fresh8,zero expert')
 elif p.name=='audit_trained_eval.py':
  s=s.replace("ROOT.glob(f'reinitialized_local_r04_eval_{role}_e60_attempt*')","ROOT.glob(f'center_local_r04_eval_{role}_e60_attempt*')")
  s=s.replace('Matched repaired-estimate local60 complete policy with original maximum-keypoint gate','Same original-executed center-gate local60 complete policy')
  start=s.index("        comparison_scope='");end=s.index("')",start)
  s=s[:start]+"        comparison_scope='Same110/6,original executed targets,parents,initialization,60passes/9311updates,affines,nominal,current repaired sensor,DDIM16,H/K and actuator; only local correction gate changes from center distance to lost/stale quality alone. Opened development, no final test."+s[end:]
 ast.parse(s);(dest/p.name).write_text(s)
print('Staged only: no decision, installation, GPU gate, formal updates or physics')
