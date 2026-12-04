import time
from tools.ab_next_stage import ROOT
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
p=ROOT/'sensor_teacher_collection_decision.json';assert not p.exists()
atomic_json(p,dict(utc=time.time(),proceed=True,closed_autonomy_sha256=sha256(ROOT/'reliable_local_r04_audit_v1/summary.json'),training_seeds=list(range(291204140,291204148)),opportunities=8,rationale='Quality-only gate closed A1/16 and B1/16, fails to improve over center A2/16 B3/16; sensor-target replacement also rejected. Historical frozen sensor-teacher bridge succeeded, while same-history unexecuted suggestions are not demonstrations. Collect a bounded fresh sensor-conditioned executed-teacher sample, retaining native teacher memory, delay and executor; verify actual label causal chain and success before any learning decision.',original_validation_unchanged=True,final_test_opened=False,teacher_policy_training_updates=0,collection_not_AB_autonomy=True,learning_not_automatic=True,registration_and_exclusion_check_required=True))
print(p)
