"""Independently check the closed C publication; never launch physical work."""
import collections,csv,json,re
from pathlib import Path
from urllib.parse import unquote
import numpy as np
from visuotactile.compact import sha256
from visuotactile.vitac_report import metrics_from_inputs,paired_interval
D=Path(__file__).resolve().parent
P=D.parents[2]
def read(path):return json.loads(path.read_text())
def flag(row,key):return row.get(key)=='True'
def main():
 rows=list(csv.DictReader((D/'final32/per_family.csv').open()))
 assert len(rows)==32 and {int(r['seed']) for r in rows}==set(range(291131000,291131032))
 assert len({r['family'] for r in rows})==32
 legal=[r for r in rows if flag(r,'legal')]
 unknown=[r for r in rows if flag(r,'technical_incomplete')]
 assert len(legal)==26 and len(unknown)==6
 assert {int(r['seed']) for r in unknown}=={291131008,291131009,291131010,291131011,291131014,291131015}
 assert sum(flag(r,'strict_success') for r in rows)==1
 assert sum(flag(r,'historical_B_success') for r in rows)==6
 assert not any(flag(r,'preaction_collision_rejection') for r in rows)
 recomputed=[]
 for row in legal:
  case=D/'final32'/row['result_path'].split('/final32/',1)[1]
  result=read(case);case=case.parent
  assert result['legal'] and result['software_complete']
  assert bool(result['success'])==flag(row,'strict_success')
  with np.load(case/'metric_inputs.npz') as archive:
   v={k:archive[k] for k in archive.files}
  metrics=metrics_from_inputs(**v)
  for key,value in metrics.items():
   if isinstance(value,bool):assert flag(row,key)==value,(row['seed'],key)
   elif value is None:assert row[key]=='',(row['seed'],key)
   else:assert np.isclose(float(row[key]),value,rtol=0,atol=1e-10),(row['seed'],key)
  count=(np.linalg.norm(v['forces'],axis=-1)>.1).sum(-1).min(-1)
  held=bool(len(count)>=48 and (count[-12:]>=2).all() and (v['obj'][-12:,2]>=np.median(v['obj'][24:48,2])+.02).all())
  stage=('strict' if flag(row,'strict_success') else 'post_first_subgoal' if v['after'][-1] else 'inside15mm' if v['key'][-1]<=.015 else 'near60mm' if held and v['key'][-1]<=.060 else 'held_outside60mm' if held else 'without_stable_hold')
  assert stage==row['final_failure_stage']
  assert int(row['steps'])==len(v['obj'])==result['steps']
  recomputed.append(metrics)
 stages={key:sum(bool(r[key]) for r in recomputed) for key in ('held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal')}
 assert list(stages.values())==[16,10,6,5]
 complete=read(D/'final32/complete.json');assert complete['stages']==stages
 pair=paired_interval([flag(r,'strict_success') for r in legal],[flag(r,'historical_B_success') for r in legal])
 for key,value in pair.items():assert complete['paired'][key]==value,key
 assert [pair[k] for k in ('wins','losses','both_success','both_failure')]==[1,4,0,21]
 attempts=read(D/'audit/all_attempts.json');assert len(attempts)==55
 reasons=dict(collections.Counter(a['reason'] for a in attempts))
 assert reasons=={'software_complete':13,'registered startup deadline':14,'registered no-progress deadline':2,'RAM reserve':26}
 closure=read(D/'audit/final_closeout.json')
 assert closure['observable_initial_passed']==closure['observable_initial_checks']==closure['reset_layout_admissions']==30
 assert closure['duplicate_complete_physical_families']==closure['runtime_source_drift']==closure['remaining_C_processes']==[]
 assert sum(int(r['steps']) for r in legal)==closure['complete_control_ticks']==15916
 exposure=read(D/'terminal_effective_exposure.json')
 for stage,budget in [('frontend',12360),('backend',48720)]:
  curve=list(csv.DictReader((D/stage/'curves.csv').open()))
  assert [int(r['epoch']) for r in curve]==list(range(1,61))
  assert int(curve[-1]['updates'])==budget
  assert exposure[stage]['updates']==budget and exposure[stage]['minimum_tick_steps']==60
 assert sha256(D/'data.json')=='ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa'
 bad_links=[]
 for doc in [P/'research_docs/TRANSDEX_C_RESULT_20261201.md',D/'README.md']:
  for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
   if target.startswith(('http:','https:','#')):continue
   if not (doc.parent/unquote(target.split('#')[0])).exists():bad_links.append((str(doc),target))
 assert not bad_links,bad_links
 manifest=read(D/'manifest.json')['files'];assert len({v['path'] for v in manifest})==len(manifest)
 for item in manifest:
  p=D/item['path'];assert p.stat().st_size==item['bytes'] and sha256(p)==item['sha256'],item['path']
  assert p.stat().st_size<50*1024**2 and p.suffix not in ('.pt','.pth','.h5','.hdf5','.mp4'),item['path']
 print(json.dumps(dict(passed=True,confirmed_success=1,denominator=32,complete_legal=26,technical_unknown=6,collisions=0,stages=stages,matched_pairs=26,attempts=55,reasons=reasons,metric_input_episodes=26,complete_control_ticks=15916,curve_epochs_each=60,budgets=[12360,48720],manifest_files_verified=len(manifest),relative_links_valid=True),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
