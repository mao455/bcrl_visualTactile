import gzip,json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
receipts=[];models=[];owners=[]
def copy(p):
 target=out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
 if p.suffix in ('.log','.jsonl'):
  target=target.with_suffix(target.suffix+'.gz')
  with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dest:shutil.copyfileobj(src,dest)
 else:shutil.copy2(p,target)
 receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role,k in [('A',6),('B',3)]:
 source=ROOT/f'sensor_{role.lower()}_k{k:02d}_e08_attempt01'
 assert read(source/'project_exit.json')['children_reaped']
 start=read(source/'project_job_started.json')['utc'];end=read(source/'project_exit.json')['utc'];owners.append(dict(role=role,start=start,end=end,wall_s=end-start))
 for p in sorted(source.rglob('*')):
  if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.log'):copy(p)
 for variant in ['equal_update_control','sensor_geometry']:
  p=source/variant/role/'training/comparison_epoch_8.pt';models.append(dict(role=role,variant=variant,path=str(p),sha256=sha256(p),bytes=p.stat().st_size,uploaded=False))
for source in sorted(ROOT.glob('sensor_eval_*_attempt*')):
 assert read(source/'project_exit.json')['children_reaped'];export_evaluation(source,out/source.name)
for p in (ROOT/'sensor_audit').iterdir():
 if p.is_file():copy(p)
for name in ['sensor_evaluation_registration.json','sensor_learning_registration.json','h12_continuation_draft_gate.json','correction_selection.json','correction_checks.log']:
 copy(ROOT/name)
for name in ['registration.json','training_expansion_registry.json','collection_gate.json']:
 copy(ROOT/'correction_round01_recovery01'/name)
copy(ROOT/'correction_round01/preparation_failure.json')
atomic_json(out/'sensor_model_manifest.json',models)
atomic_json(out/'sensor_learning_walltime.json',dict(owners=owners,overlap_union_s=max(x['end'] for x in owners)-min(x['start'] for x in owners),not_gpu_hours=True))
atomic_json(out/'sensor_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files),sensor_training_union_s=max(x['end'] for x in owners)-min(x['start'] for x in owners))))
