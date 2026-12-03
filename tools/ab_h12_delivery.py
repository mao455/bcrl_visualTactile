"""Append closed H12 evidence without regenerating previously published files."""
import gzip,json,shutil
from pathlib import Path
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation

def main():
 dest=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01';receipts=[];models=[];owners=[]
 def copy(p):
  target=dest/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
  if p.suffix in ('.log','.jsonl'):
   target=target.with_suffix(target.suffix+'.gz')
   with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as out:shutil.copyfileobj(src,out)
  else:shutil.copy2(p,target)
  receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(dest)),published_sha256=sha256(target)))
 for role,k in [('A',6),('B',3)]:
  source=ROOT/f'h12_{role.lower()}_k{k:02d}_e08_attempt01'
  assert read(source/'project_exit.json')['children_reaped']
  start=read(source/'project_job_started.json')['utc'];end=read(source/'project_exit.json')['utc'];owners.append(dict(role=role,start=start,end=end,wall_s=end-start))
  for p in sorted(source.rglob('*')):
   if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.log'):copy(p)
  for p in [source/role/'training/milestone_epoch_8.pt',source/role/'backend'/role/'training/comparison_epoch_8.pt']:
   models.append(dict(role=role,path=str(p),sha256=sha256(p),bytes=p.stat().st_size,uploaded=False))
 for batch in sorted(ROOT.glob('h12_eval_*_attempt*')):
  assert read(batch/'project_exit.json')['children_reaped'];export_evaluation(batch,dest/batch.name)
 for directory in ['h12_audit_v2','matched_audit_v2']:
  for p in sorted((ROOT/directory).glob('*')):
   if p.is_file():copy(p)
 atomic_json(dest/'h12_model_manifest.json',models)
 atomic_json(dest/'h12_learning_walltime.json',dict(owners=owners,overlap_union_s=max(x['end'] for x in owners)-min(x['start'] for x in owners),
  scope='Actual owner wall intervals including preparation/cache/optimization/validation/monitor cleanup; not GPU hours; no matched serial H12 speedup measured'))
 atomic_json(dest/'h12_copy_receipts.json',receipts)
 files=[dict(path=str(p.relative_to(dest)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='manifest.json']
 atomic_json(dest/'manifest.json',dict(files=files,total_bytes=sum(v['bytes'] for v in files)))
 print(json.dumps(dict(files=len(files),bytes=sum(v['bytes'] for v in files),training_owners=owners)))
if __name__=='__main__':main()
