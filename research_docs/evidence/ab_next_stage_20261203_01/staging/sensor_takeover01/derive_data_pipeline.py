from pathlib import Path
from tools.ab_next_stage import ROOT
out=ROOT/'staging/sensor_takeover01/data_pipeline.py'
s=(ROOT/'staging/sensor_teacher_data_pipeline.py').read_text()
s=s.replace("COLLECTION=ROOT/'sensor_teacher_round01_attempt01'","COLLECTION=ROOT/'sensor_takeover01_attempt01'")
s=s.replace("PREVIOUS=ROOT/'correction_round04_attempt01/learning_data_attempt02'","PREVIOUS=ROOT/'sensor_teacher_round01_attempt01/learning_data_attempt01'")
s=s.replace("OLD_GEOMETRY=ROOT/'sensor_geometry_reinitialize_r04_v1'","OLD_GEOMETRY=ROOT/'sensor_geometry_sensor_teacher01_v1'")
s=s.replace("GEOMETRY=ROOT/'sensor_geometry_sensor_teacher01_v1'","GEOMETRY=ROOT/'sensor_geometry_sensor_takeover01_v1'")
# The broad replacement above can hit OLD_GEOMETRY's suffix; restore it explicitly.
s=s.replace("OLD_GEOMETRY=ROOT/'sensor_geometry_sensor_takeover01_v1'","OLD_GEOMETRY=ROOT/'sensor_geometry_sensor_teacher01_v1'")
s=s.replace("BUILDER=ROOT/'staging/sensor_teacher_pool_candidate.py'","BUILDER=ROOT/'staging/sensor_takeover01/data_builder.py'")
start=s.index('def closed_entries():');end=s.index('\ndef aggregate():',start)
s=s[:start]+'''def closed_entries():
 audit=read(COLLECTION/'summary.json');assert audit['complete'] and audit['all_attempts_reaped']
 entries=read(COLLECTION/'correction_entries.json');assert entries and len(entries)==audit['admitted_corrections']
 receipts=[]
 for row in audit['rows']:
  if not row['accepted_for_training']:continue
  entry=entries[row['identity']];path=Path(row['path']);source_audit=read(path/'sensor_teacher_takeover_audit.json')
  assert source_audit['passed'] and source_audit['accepted_for_training'] and sha256(entry['path'])==entry['source_sha256']==row['source_sha256']
  receipts.append(dict(identity=row['identity'],role=row['role'],source_sha256=entry['source_sha256'],actual_valid_ticks=row['valid_expert_ticks'],audit_sha256=sha256(path/'sensor_teacher_takeover_audit.json')))
 assert sum(r['actual_valid_ticks'] for r in receipts)==audit['admitted_ticks'] and len(receipts)==len(entries)
 return dict(sorted(entries.items())),receipts
''' +s[end:]
s=s.replace("len(data['splits']['train'])==118", "len(data['splits']['train'])==118+len(entries)")
s=s.replace("[r['root'] for r in receipts]", "[str(Path(e['path']).parent.parent) for e in entries.values()]")
s=s.replace('Actual complete sensor-conditioned teacher execution, per-source camera/actor/action/reached-label audit passed','Actual executed sensor-conditioned teacher suffixes, per-source camera/actor/action/reached-label audit passed')
s=s.replace('new_demonstrations=8,new_actual_executed_ticks=2561','new_corrections=len(entries),new_actual_executed_ticks=sum(r[\'actual_valid_ticks\'] for r in receipts)')
s=s.replace('original110_retained=True','original118_retained=True')
s=s.replace("print(json.dumps(dict(aggregate=True,train=118,validation=6,new_actual_ticks=2561)))", "print(json.dumps(read(DATA/'aggregate_complete.json')))")
s=s.replace('Retain116 exact caches; independently replay8 actual full demonstrations with current repaired estimator; original geometry affine unchanged','Retain124 exact caches; independently replay all new actual student-prefix and sensor-teacher suffix histories; original geometry affine unchanged')
s=s.replace('assert len(rows)==116','assert len(rows)==124')
s=s.replace('total=124,errors=errors','total=124+len(entries),errors=errors')
s=s.replace('train=118,validation=6','train=118+len(entries),validation=6')
s=s.replace('reused=116,reconstructed=8','reused=124,reconstructed=len(entries)')
assert 'new_demonstrations=8' not in s and '==116' not in s and 'train=118,' not in s
compile(s,str(out),'exec');out.write_text(s)
print(out)
