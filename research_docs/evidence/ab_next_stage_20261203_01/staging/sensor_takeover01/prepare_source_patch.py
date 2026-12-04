from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=ROOT/'staging/sensor_takeover01/source_patch';rows=[]
for name in ['visuotactile/fresh_contracts.py','visuotactile/anchor_continue.py','tools/tight_fresh_backend.py']:
 p=PROJECT/name;s=p.read_text()
 if p.name=='fresh_contracts.py':
  s=s.replace('FRESH_DATA_CONTRACT =', 'from .sensor_takeover_data_contract import FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT, validate_population as validate_sensor_takeover_population\n\nFRESH_DATA_CONTRACT =',1)
  s=s.replace('FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT):','FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT, FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT):')
  s=s.replace('    elif identity == FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT:','    elif identity == FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT:\n        validate_sensor_takeover_population(data)\n    elif identity == FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT:')
 elif p.name=='anchor_continue.py':
  s=s.replace('from .fresh_contracts import residual_normalization, FRESH_AGGREGATE_CONTRACT, FRESH_PAIRED_AGGREGATE_CONTRACT, FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT','from .fresh_contracts import residual_normalization, FRESH_AGGREGATE_CONTRACT, FRESH_PAIRED_AGGREGATE_CONTRACT, FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT, FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT')
  s=s.replace('fresh_aggregate=v.get(\'fresh_data_contract\') in (FRESH_AGGREGATE_CONTRACT, FRESH_PAIRED_AGGREGATE_CONTRACT, FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT)', 'fresh_aggregate=v.get(\'fresh_data_contract\') in (FRESH_AGGREGATE_CONTRACT, FRESH_PAIRED_AGGREGATE_CONTRACT, FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT, FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT)')
 else:
  s=s.replace('FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT, residual_normalization)', 'FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT, FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT, residual_normalization)')
  needle="        FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT if data.get('aggregation',{}).get('version')=='sensor_teacher_full_aggregate_v1' else"
  assert needle in s;s=s.replace(needle,"        FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT if data.get('aggregation',{}).get('version')=='sensor_teacher_takeover_aggregate_v1' else\n"+needle)
 assert s!=p.read_text();compile(s,str(p),'exec');target=out/p.name;target.write_text(s);rows.append(dict(target=str(p),original_sha256=sha256(p),staged=str(target),staged_sha256=sha256(target)))
p=out/'sensor_takeover_data_contract.py';compile(p.read_text(),str(p),'exec');rows.append(dict(target=str(PROJECT/'visuotactile'/p.name),original_sha256=None,staged=str(p),staged_sha256=sha256(p)))
atomic_json(out/'manifest.json',rows)
print('Prepared isolated source patch; not installed')
