import gzip,json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from tools.ab_correction_learning import COLLECTION,DATA,CACHE
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
from visuotactile.vitac_report import export_evaluation
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
receipts=[]
def copy(p):
    target=out/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
    if p.suffix in ('.log','.jsonl'):
        target=target.with_suffix(target.suffix+'.gz')
        with p.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:shutil.copyfileobj(src,dst)
    else:shutil.copy2(p,target)
    receipts.append(dict(source=str(p),source_sha256=sha256(p),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
    p=COLLECTION/f'collect_{role}_attempt01'
    assert read(p/'project_exit.json')['children_reaped'];export_evaluation(p,out/p.relative_to(ROOT))
for root in [DATA,CACHE,COLLECTION/'audit']:
    for p in sorted(root.rglob('*')):
        if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.log','.jsonl','.csv'):copy(p)
for role in 'AB':
    root=ROOT/f'correction_r01_{role}_e60_attempt01'
    for name in ['session.json','registration.json','full_trajectory_batch.json','training_milestones.json','frozen_visual_io.json','project_job_started.json']:
        copy(root/name)
    copy(root/role/'continuation.json');copy(root/role/'training/configuration.json')
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
atomic_json(out/'correction_copy_receipts.json',receipts)
files.append(dict(path='correction_copy_receipts.json',sha256=sha256(out/'correction_copy_receipts.json'),bytes=(out/'correction_copy_receipts.json').stat().st_size))
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(files=len(files),bytes=sum(x['bytes'] for x in files))))
