import time
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
p=ROOT/'sensor_teacher01_local_audit_v1/summary.json';d=read(p);assert d['complete'] and d['all_attempts_reaped']
screen=ROOT/'sensor_teacher01_alignment_screen_replay.json';r=read(screen)
rows=[x for x in r['summary'] if x['screen']=='adaptive_never_alignment']
assert sum(x['covered_failed'] for x in rows)==14 and sum(x['covered_success'] for x in rows)==2
path=ROOT/'sensor_takeover01_decision.json';assert not path.exists()
atomic_json(path,dict(utc=time.time(),proceed=True,closed_autonomy_sha256=sha256(p),screen_replay_sha256=sha256(screen),
 actual_results=[dict(role=x['role'],success=x['confirmed_success'],opportunities=x['opportunities'],paired=x['paired'],failures=x['failures']) for x in d['summaries']],
 current118_model_promoted=False,selected_collectors='Fixed118-pool end-of-60-pass complete A/B; used for targeted acquisition, not claimed best or promoted',
 rationale='Eight actual sensor-teacher demonstrations slightly improved conditional fit but A remains2/16 and B drops from3/16 to1/16. Near60-before15mm is the largest common failure stage(A5,B6). Test executed sensor-teacher recovery on current student visits before deciding on any additional learning.',
 screen='Existing adaptive alignment/never-entered15mm; held12,root<=90mm,36tick progress,two confirmations,no fallback. Closed-development replay covers14failed and2successful histories, so trigger is not a proven error or proof of recoverability.',
 training_families=list(range(291204140,291204148)),opportunities=16,new_initial_families=0,explicit_train_revisit=True,
 teacher='Frozen native1024LSTM; causal repaired RGB-D/FK actor140 and actual proprio/previous target fromtick0,original random action delay/executor. No expert state enters the student.',
 execution='Two owners,one serial lane each,staggered constructors; original assets,100mm layout,120/60Hz,DDIM16,A H24K6/B H12K3. Serial runner versus previous queued evaluation is disclosed, not hidden-state equivalent.',
 learning_not_automatic=True,learning_admission='Only verified successful actual expert suffixes; all prefix and two-tick queue flush remain mask0; preserve original118 and6validation. No training if no admissible recovery.',
 final_test_opened=False,retry_policy=dict(max_preaction_attempts=3,constructor_timeout_s=300,physical_failures_never_retried=True,illegal_never_replaced=True)))
print(path)
