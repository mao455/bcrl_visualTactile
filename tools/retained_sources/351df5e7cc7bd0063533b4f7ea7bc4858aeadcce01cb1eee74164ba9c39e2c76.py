from pathlib import Path
from tools.ab_next_stage import ROOT
src=ROOT/'staging/sensor_teacher01_learning';out=ROOT/'staging/sensor_takeover01_learning';out.mkdir(exist_ok=True)
names=['prepare_learning.py','launch_learning_attempt01.py','advance_learning_eval.py','audit_training.py','prepare_trained_eval.py','audit_complete.py','audit_trained_eval.py','audit_trained_geometry.py','reuse_nominal.py']
for name in names:
 s=(src/name).read_text().replace('sensor_teacher01_local','sensor_takeover01_local').replace('sensor_teacher01_learning','sensor_takeover01_learning').replace('sensor_teacher01_source_installation','sensor_takeover01_source_installation')
 s=s.replace('sensor_teacher_round01_attempt01/learning_data_attempt01','sensor_takeover01_attempt01/learning_data_attempt01')
 s=s.replace('sensor_geometry_sensor_teacher01_v1','sensor_geometry_sensor_takeover01_v1')
 if name=='prepare_learning.py':
  s=s.replace(" assert len(ids)==118 and sum(int(m.sum()) for m in masks.values())==24983", " admitted=read(ROOT/'sensor_takeover01_attempt01/summary.json')\n assert len(ids)==118+admitted['admitted_corrections']\n total_legal=sum(int(m.sum()) for m in masks.values());assert total_legal==24983+admitted['admitted_ticks']")
  s=s.replace('expected_legal_population=24983','expected_legal_population=total_legal')
  s=s.replace("ROOT/f'local_feedback_r04_{role}_e60_attempt01'", "ROOT/f'sensor_teacher01_local_{role}_e60_attempt01'")
  s=s.replace('Largest eligible new actual full demonstration','Largest eligible new actual sensor-teacher suffix')
  s=s.replace('118train/6validation','118-plus-admitted-suffix-train/6validation')
  s=s.replace('Add8 actual full sensor-conditioned expert demonstrations to110','Add verified actual sensor-teacher student-state suffixes to118')
  s=s.replace('24983actual executed labels','Registered actual executed labels')
 elif name=='launch_learning_attempt01.py':s=s.replace('118train6val','118plusVerifiedSuffixTrain6val')
 elif name=='audit_training.py':s=s.replace('new_full_demonstrations=reports','new_corrections=reports')
 elif name=='prepare_trained_eval.py':s=s.replace('Center gate:118/6 with8new actual executed full demonstrations','Center gate:118-plus-verified sensor-teacher suffixes/6validation')
 elif name=='audit_trained_eval.py':
  s=s.replace("ROOT.glob(f'center_local_r04_eval_{role}_e60_attempt*')","ROOT.glob(f'sensor_teacher01_local_eval_{role}_e60_attempt*')")
  s=s.replace('Same original-executed center-gate local60 complete policy','Previous118-pool center-gate60 complete policy')
  s=s.replace('118/6 versus original110/6,8new actual executed full demonstrations','118-plus-actual-sensor-teacher-suffixes/6validation versus previous118/6')
 elif name=='reuse_nominal.py':s=s.replace('then computes8 new sources','then computes the registered new actual suffix sources')
 compile(s,str(out/name),'exec');(out/name).write_text(s)
print(out)
