import json,time
from pathlib import Path
from tools.ab_next_stage import ROOT as r,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=r/'staging/sensor_suffix_weight01'
audit=read(r/'sensor_takeover01_local_audit_v1/summary.json');assert audit['complete'] and audit['all_attempts_reaped']
data=read(r/'sensor_takeover01_attempt01/learning_data_attempt01/A/state_data/data.json')
contract=dict(version='actual_sensor_teacher_new_suffix_weighting_v1',backend_weight=4.,source_sha256={i:data['entries'][i]['source_sha256'] for i in data['aggregation']['new_training_ids']})
decision=dict(proceed=True,utc=time.time(),actual_suffix_weighting=contract,evidence=[dict(path=str(r/p),sha256=sha256(r/p)) for p in ['sensor_takeover01_local_audit_v1/summary.json','sensor_takeover01_trained_fit_cpu.json','sensor_takeover01_trained_endpoint_diagnostic.json','sensor_takeover01_local_online_geometry_audit.json']],
 rationale='Completed125-pool development A0/16 B1/16, no promotion. Near60-before15mm remains7A/4B;3A/4B fail before stable grasp. Executed new7suffixes have known successful teacher continuations, but represent1182/26165labels and1082/18242gatepositive. Their conditional hand error improves22/26percent yet validation barely changes and full success does not improve. Test one finite4xloss emphasis on those exact executed suffixes; not a proven causal bottleneck. No new collection or epoch extension.',
 unchanged='Same125train6validation,all26165actualtargets,masks,original30affines,centerMLP197x256x256x29,common initialization,original frozen parent and frontend,DDIM16,A H24K6/B H12K3,repaired estimator,native actuator. Same native128denominator,32chunks,4lane groups,60epochs/10852updates,each label60distinct updates.',
 changed='New1182executed suffix tick losses multiplied4; expected per-epoch loss weight mass29711,not29711labels. Zero masked student prefixes and queue transitions remain0. Fixed4 chosen once before this training, no weight grid.',
 comparison='Current125unitweight complete checkpoints and their closed old8/fresh8 outcomes; repeated development only. Final32 remains sealed.',
 speed='Use established frozen recurrent-state reuse and two concurrent role owners. Full197frozen feature cache remains experimental and is NOT installed or combined with this loss change.',
 budget=dict(epochs=60,predicted_updates=10852,training_minutes_estimate=[15,25],development_minutes_estimate=[15,25],max_gpu_owners=2,deadline=read(r/'session.json')['deadline']),
 next_decision='After both full autonomous16opportunity results, retain all failures and compare strict success, retention, stage counts and latency. No automatic further weighting or new collection.',final_test_opened=False)
p=r/'sensor_suffix_weight01_learning_decision.json';assert not p.exists();atomic_json(p,decision)
print('registered finite4x loss comparison after completed autonomous audit')
