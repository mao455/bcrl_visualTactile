"""Bound one complete-policy adaptation after the cached-local autonomy closes."""
import json,time,os
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.frozen_local_feature_cache import PROFILE
from visuotactile.training_resources import atomic_json
out=ROOT/'frontend_adapt12501_learning_decision.json';assert not out.exists()
audit_path=ROOT/'frozen_feature_training01_local_audit_v1/summary.json';audit=read(audit_path)
assert audit['complete'] and audit['all_attempts_reaped'] and not audit['final_test_opened']
assert read(ROOT/'frozen_feature_training01_local_learning_transition01.json')['evaluation_exit_code']==0
assert sum(r['opportunities'] for r in audit['summaries'])==32
for role in 'AB':
 assert read(ROOT/f'frozen_feature_training01_local_eval_{role}_e60_attempt01/project_exit.json')['children_reaped']
 assert read(ROOT/f'frozen_feature_training01_local_{role}_e60_attempt01/project_exit.json')['children_reaped']
assert time.time()<read(ROOT/'session.json')['deadline']-8*3600
pop=read(ROOT/'frontend_adapt12501_prospective_population.json')
assert all(r['uncovered_legal_ticks']==0 and r['training_sources']==125 and r['optimizer_updates']==504 for r in pop['summary'])
result=dict(utc=time.time(),proceed=True,source_audit=str(audit_path),source_audit_sha256=sha256(audit_path),
 completed_development=audit['summaries'],frozen_feature_cache=PROFILE,
 reference='Same125train6validation unitweight cached-local full policy; a controlled reference, not a promoted best candidate',
 rationale='Completed cached-input A0/16 B1/16 with unchanged total success and B win1/loss1 versus unit125 uncached; no reliable control improvement. A9/B6 failures are near60-before15mm. Earlier actual-suffix supervised fit and weighting did not deliver reliable autonomy. New actual data has so far entered local rear learning only. Test bounded original-frontend adaptation with fully matching downstream inputs; does not establish frontend as causal bottleneck.',
 changed='Continue each original EMA frontend8completepasses/504AdamW+EMA updates, then regenerate all131nominal histories; original rear frozen and common localMLP reinitialized/train60passes10852updates. One complete-policy intervention, not isolated planner causality.',
 frontend_optimizer=dict(name='AdamW',learning_rate=3e-5,betas=[.95,.999],weight_decay=1e-6,gradient_clip=1.,fresh_optimizer=True,ema_power=.75),
 frontend_scope='Original A q_reached with existing geometry, B u_expert and genuine H12; original affine, actual labels and masks; frozen DINO. Fixed milestone8, no validation checkpoint selection.',
 local_scope='Same center197MLP, inherited original rear tensors and geometry embedding frozen, common local initialization, unitweight,60passes10852updates, fixed comparison_epoch60, validated frozen197traininginputcache; original affine and repaired sensor',
 data=dict(training_sources=125,validation_sources=6,actual_labels=26165,gate_positive_labels=18242,new_sources=0,new_suggestions=0),
 preserved=dict(A_H=24,A_K=6,B_H=12,B_K=3,DDIM=16,feedback_hz=60,action_hz=60,physics_hz=120,native_executor=True),
 evaluation=dict(old8=read(ROOT/'registration.json')['seeds']['development'],fresh8=list(range(291204000,291204008)),opportunities=32,zero_expert=True,max_startup_attempts=3,startup_timeout_seconds=300,physical_retries=0,replacements=0),
 max_gpu_owners=2,final_test_opened=False,previous_candidates_retained=True,
 estimated_training_minutes=[30,60],estimated_development_minutes=[15,25],estimate_not_guarantee=True,
 alternatives='Task-reward online localPPO remains preparation only; no online update or rollout authorized by this specific experiment selection. User broader research authorization remains.',
 stop='Fixed frontend8/local60; no epoch grid or automatic extra experiment. Review complete autonomy before next learning decision.')
atomic_json(out,result);print(json.dumps(dict(proceed=True,path=str(out))))
