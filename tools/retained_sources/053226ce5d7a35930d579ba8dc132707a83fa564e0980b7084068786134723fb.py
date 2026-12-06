from pathlib import Path
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from tools.ab_next_stage import ROOT
out=ROOT/'staging/sensor_teacher01_learning/source_patch';rows=[]
for name in ['visuotactile/fresh_contracts.py','visuotactile/anchor_continue.py','tools/tight_fresh_backend.py']:
 p=Path(name);s=p.read_text()
 if p.name=='fresh_contracts.py':
  s=s.replace("FRESH_DATA_CONTRACT =", "from .sensor_teacher_data_contract import FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT, validate_population as validate_sensor_teacher_population\n\nFRESH_DATA_CONTRACT =",1)
  needle='if identity not in (FRESH_DATA_CONTRACT, FRESH_AGGREGATE_CONTRACT, FRESH_PAIRED_AGGREGATE_CONTRACT):';assert needle in s;s=s.replace(needle,'if identity not in (FRESH_DATA_CONTRACT, FRESH_AGGREGATE_CONTRACT, FRESH_PAIRED_AGGREGATE_CONTRACT, FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT):')
  needle='    elif identity == FRESH_PAIRED_AGGREGATE_CONTRACT:';assert needle in s;s=s.replace(needle,'    elif identity == FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT:\n        validate_sensor_teacher_population(data)\n'+needle)
 elif p.name=='anchor_continue.py':
  needle='from .fresh_contracts import residual_normalization, FRESH_AGGREGATE_CONTRACT, FRESH_PAIRED_AGGREGATE_CONTRACT';assert needle in s;s=s.replace(needle,needle+', FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT')
  needle="fresh_aggregate=v.get('fresh_data_contract') in (FRESH_AGGREGATE_CONTRACT, FRESH_PAIRED_AGGREGATE_CONTRACT)";assert needle in s;s=s.replace(needle,needle[:-1]+', FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT)')
 else:
  needle='    FRESH_PAIRED_AGGREGATE_CONTRACT, residual_normalization)';assert needle in s;s=s.replace(needle,'    FRESH_PAIRED_AGGREGATE_CONTRACT, FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT, residual_normalization)')
  needle='identity=(FRESH_PAIRED_AGGREGATE_CONTRACT if paired_group_deck is not None else\n        FRESH_AGGREGATE_CONTRACT';assert needle in s;s=s.replace(needle,"identity=(FRESH_PAIRED_AGGREGATE_CONTRACT if paired_group_deck is not None else\n        FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT if data.get('aggregation',{}).get('version')=='sensor_teacher_full_aggregate_v1' else\n        FRESH_AGGREGATE_CONTRACT")
 target=out/p.name;target.write_text(s);rows.append(dict(target=str(p),original_sha256=sha256(p),staged=str(target),staged_sha256=sha256(target)))
rows.append(dict(target='visuotactile/sensor_teacher_data_contract.py',original_sha256=None,staged=str(out/'sensor_teacher_data_contract.py'),staged_sha256=sha256(out/'sensor_teacher_data_contract.py')))
atomic_json(out/'manifest.json',rows)
