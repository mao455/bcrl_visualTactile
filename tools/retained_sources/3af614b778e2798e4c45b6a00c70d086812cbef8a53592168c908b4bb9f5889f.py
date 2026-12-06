"""Read actual closed development rewards; no new environment, policy or reward definition."""
import csv,json,time
from pathlib import Path
import h5py,numpy as np
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
sources=['sensor_takeover01_local_audit_v1','sensor_suffix_weight01_local_audit_v1','fresh_development16_20261204_01/audit_v1'];rows=[];bindings=[]
for name in sources:
 path=ROOT/name/'episodes.csv';bindings.append(dict(path=str(path),sha256=sha256(path)))
 for row in csv.DictReader(path.open()):
  ep=Path(row['path']);result=read(ep/'result.json')
  if not result.get('software_complete') or not result.get('legal'):continue
  with h5py.File(ep/'numeric.h5') as f:
   tr=f['episode/transition'];reward=np.asarray(tr['reward']).reshape(-1)
   assert len(reward)==result['steps'] and np.isfinite(reward).all()
  rows.append(dict(source=name,role=row['role'],variant=row.get('variant',''),seed=int(row['seed']),path=str(ep),success=bool(result['success']),ticks=len(reward),return_sum=float(reward.sum()),discounted_return99=float(np.dot(np.power(.99,np.arange(len(reward))),reward)),reward_min=float(reward.min()),reward_max=float(reward.max()),reward_p95=float(np.quantile(reward,.95))))
summary=[]
for key in sorted({(x['source'],x['role'],x['variant'],x['success']) for x in rows}):
 selected=[x for x in rows if (x['source'],x['role'],x['variant'],x['success'])==key]
 summary.append(dict(zip(['source','role','variant','success'],key),n=len(selected),return_mean=float(np.mean([x['return_sum'] for x in selected])),return_min=min(x['return_sum'] for x in selected),return_max=max(x['return_sum'] for x in selected),reward_abs_max=max(max(abs(x['reward_min']),abs(x['reward_max'])) for x in selected)))
atomic_json(ROOT/'residual_online01_reward_diagnostic.json',dict(utc=time.time(),rows=rows,summary=summary,bindings=bindings,formal_updates=0,physics=0,selected=False,scope='Actual native post-action reward already recorded, privileged training signal only. Success/failure returns describe opened development and do not establish that optimizing this reward improves autonomous success. No changed reward/actuator or final-test access.'))
print(json.dumps(summary))
