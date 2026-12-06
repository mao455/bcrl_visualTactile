"""Reserve a disjoint16-family development cohort before candidate selection."""
import json,subprocess,time
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
path=ROOT/'fresh_development16_reservation.json';assert not path.exists();seeds=list(range(291204020,291204036))
query=subprocess.run(['rg','-l','--no-ignore',r'2912040(2[0-9]|3[0-5])\b','configs','research_docs','outputs/visuotactile/run','--glob','*registration*.json','--glob','plan.json','--glob','*registry*.json','--glob','*reservation*.json'],cwd=PROJECT,capture_output=True,text=True)
assert query.returncode==1 and not query.stdout,(query.returncode,query.stdout,query.stderr)
assert not set(seeds)&set(read(ROOT/'registration.json')['seeds']['final_reserve'])
atomic_json(path,dict(version='ab_fresh_development16_reservation_v1',utc=time.time(),seeds=seeds,status='reserved,unopened,no models selected,no physics',planned_opportunities=64,policies='A matchedH24K6 frozen parent and one selected learned A candidate; B genuineH12K3 frozen parent and one selected learned B candidate',selection='After current bounded learning comparisons close, select at most one learned candidate perrole using opened old8/fresh8 complete autonomy and fixed checkpoint identities; freeze all four complete pairs before dispatch. This is development, not independent final evaluation.',rationale='Both8family cohorts have been repeatedly reused; check16fresh development families before final selection. Original32final reserve remains separate and sealed.',exclusion_search=dict(command=query.args,returncode=query.returncode,matching_files=query.stdout,scope='Metadata only; no sealed outcomes'),max_gpu_owners=2,lanes_per_owner=2,maximum_startup_attempts=3,startup_timeout_s=300,no_physical_failure_retry=True,no_family_replacement=True,source_registration_sha256=sha256(ROOT/'registration.json'),final_test_opened=False))
print(json.dumps(dict(reserved=seeds,opportunities=64,dispatched=0)))
