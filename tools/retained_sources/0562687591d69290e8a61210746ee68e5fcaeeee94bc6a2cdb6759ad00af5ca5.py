"""Reconcile every registered R04 opportunity and actual expert-only suffix."""
import json,time
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,read
from tools.ab_next_report import compare_initial
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import write_csv
COLLECTION=ROOT/'correction_round04_attempt01'
def main():
 reg=read(COLLECTION/'registration.json');transition=read(COLLECTION/'transition.json');assert transition['finished_utc']
 expected={c['name']:c for c in reg['cases']};rows=[];attempt_rows=[];paths={}
 for role in 'AB':
  attempts=[Path(x['root']) for x in transition['attempts'] if x['key']==role]
  completed=[p for p in attempts if (p/'project_complete.json').exists()];assert len(completed)<=1
  for p in attempts:
   end=read(p/'project_exit.json');assert end['children_reaped']
   admitted=[c for c in reg['cases'] if c['role']==role and (p/c['name']/'result.json').exists()]
   attempt_rows.append(dict(role=role,path=str(p),start=read(p/'project_job_started.json')['utc'],end=end['utc'],completed=p in completed,episode_results=len(admitted)))
   if p not in completed:
    decision=read(p/'startup_timeout_decision.json');assert decision['student_actions']==decision['admitted_episodes']==0 and not admitted
  if not completed:
   rows.extend(dict(role=role,case=c['name'],seed=c['spec']['seed'],legal=False,software_complete=False,technical_unknown=True,illegal=False,switched=False,expert_rescue=False,unassisted_success=False,physical_failure=False,valid_expert_ticks=0,accepted_for_training=False) for c in reg['cases'] if c['role']==role)
   continue
  root=completed[0];plan=read(root/'plan.json');results=read(root/'results.json');entries=read(root/'correction_entries.json')
  assert len(results)==len(plan['cases'])==16 and {r['case'] for r in results}=={c['name'] for c in plan['cases']}
  assert plan['pairs']=={role:reg['pairs'][role]}
  for item in results:
   name=item['case'];case=expected[name];p=root/name;r=read(p/'result.json');seed=case['spec']['seed'];paths[(role,seed)]=p
   row=dict(role=role,case=name,seed=seed,path=str(p),legal=bool(r['legal']),software_complete=bool(r['software_complete']),technical_unknown=not r['software_complete'],illegal=bool(r['software_complete'] and not r['legal']),ticks=r.get('steps',0),switched=False,expert_rescue=False,unassisted_success=False,physical_failure=False,valid_expert_ticks=0,accepted_for_training=False,result_sha256=sha256(p/'result.json'))
   if not row['software_complete'] or not row['legal']:
    assert name not in entries and not r.get('accepted_for_training') and not r['success'];rows.append(row);continue
   assert read(p/'actual_layout_admission.json')['passed']
   d=r['dagger'];coverage=d['recovery_coverage'];trigger=d['trigger_receipt']
   with h5py.File(p/'numeric.h5') as f:
    tr=f['episode/transition'];dg=tr['dagger'];valid=dg['expert_label_valid'][:].astype(bool);source=dg['control_source'][:];clean=dg['switch_clean'][:].astype(bool)
    assert len(valid)==r['steps'] and int(valid.sum())==d['expert_valid_ticks']
    assert np.all(~valid|((source==1)&clean)) and np.all(np.diff(source.astype(int))>=0)
    success=bool(tr['native_success_diagnostic/complete'][:].any());assert success==r['success']
    assert np.array_equal(dg['u_expert'][:][valid],dg['actual_applied'][:][valid])
    switched=bool((source==1).any());assert switched==bool(coverage['takeover_starts'])
    if switched:
     switch=int(np.flatnonzero(source==1)[0]);assert switch==coverage['switch_tick']
     assert not valid[:switch+2].any()
     if valid.any():assert int(np.flatnonzero(valid)[0])==switch+2
     assert trigger['ever_entered_15mm'] is False and trigger['at_trigger']['held12'] and trigger['at_trigger']['qualifies']
     assert trigger['configuration']==case['dagger']['trigger'] and trigger['fallback_tick']==10**9
    else:assert not valid.any() and not d['expert_takeover_success']
   admitted=name in entries
   assert admitted==bool(r.get('accepted_for_training',False))==bool(switched and success and valid.any())
   if admitted:
    capture=read(p/'capture_audit.json');assert capture['passed'] and capture['valid_expert_ticks']==int(valid.sum())
    assert sha256(entries[name]['path'])==entries[name]['source_sha256']
   row.update(switched=switched,expert_rescue=switched and success,unassisted_success=not switched and success,physical_failure=not success,switch_tick=coverage['switch_tick'],first_valid_tick=coverage['population']['first_valid_expert_tick'],valid_expert_ticks=int(valid.sum()),accepted_for_training=admitted,numeric_sha256=sha256(p/'numeric.h5'),trigger=json.dumps(case['dagger']['trigger'],sort_keys=True))
   rows.append(row)
 assert len(rows)==reg['opportunities']==32 and {x['case'] for x in rows}==set(expected)
 pairs=[]
 for seed in reg['families']:
  pp=[paths.get((r,seed)) for r in 'AB'];available=all(p is not None and (p/'paired_initial_values.json').exists() for p in pp)
  pairs.append(dict(seed=seed,available=available,**(compare_initial(*pp) if available else dict(reason='No emitted paired initial values; no equality claim'))))
 summaries=[]
 for role in 'AB':
  selected=[r for r in rows if r['role']==role]
  summaries.append(dict(role=role,opportunities=len(selected),legal_complete=sum(r['software_complete'] and r['legal'] for r in selected),**{k:sum(x[k] for x in selected) for k in ['technical_unknown','illegal','switched','expert_rescue','unassisted_success','physical_failure','valid_expert_ticks','accepted_for_training']}))
 merged=[]
 for start,end in sorted((x['start'],x['end']) for x in attempt_rows):
  if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
  else:merged.append([start,end])
 result=dict(complete=True,utc=time.time(),summaries=summaries,all_startup_attempts=attempt_rows,all_attempts_reaped=True,collection_owner_union_s=sum(b-a for a,b in merged),collection_span_s=max(x['end'] for x in attempt_rows)-min(x['start'] for x in attempt_rows),admitted_corrections=sum(r['accepted_for_training'] for r in rows),admitted_ticks=sum(r['valid_expert_ticks'] for r in rows if r['accepted_for_training']),initial_pairs_available=sum(p['available'] for p in pairs),final_test_opened=False,scope='Registered training opportunities; expert recovery is not autonomous student success; includes illegal and technical outcomes; owner union is not GPU hours')
 out=COLLECTION/'audit_v1';out.mkdir(exist_ok=True);write_csv(out/'episodes.csv',rows);atomic_json(out/'initial_pairs.json',pairs);atomic_json(out/'summary.json',result);print(json.dumps(result))
if __name__=='__main__':main()
