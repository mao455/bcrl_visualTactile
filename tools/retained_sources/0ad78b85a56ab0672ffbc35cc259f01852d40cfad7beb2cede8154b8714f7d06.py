"""Export closed complete-learning evidence within the existing lightweight boundary."""
import gzip,json,shutil
from tools.ab_next_stage import ROOT,PROJECT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
out=PROJECT/'research_docs/evidence/ab_next_stage_20261203_01'
assert read(ROOT/'correction_training_complete.json')['complete']
receipts=[]
def copy(source,target=None):
    target=target or out/source.relative_to(ROOT)
    target.parent.mkdir(parents=True,exist_ok=True)
    if source.suffix in ('.log','.jsonl'):
        target=target.with_suffix(target.suffix+'.gz')
        with source.open('rb') as src,target.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:
            shutil.copyfileobj(src,dst)
    else:shutil.copy2(source,target)
    receipts.append(dict(source=str(source),source_sha256=sha256(source),published=str(target.relative_to(out)),published_sha256=sha256(target)))
for role in 'AB':
    parent=ROOT/f'correction_r01_{role}_e60_recovery01'
    assert read(parent/'project_exit.json')['children_reaped']
    for p in sorted(parent.rglob('*')):
        if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.log','.png'):
            copy(p)
for name in ['correction_training_complete.json','correction_front_exposure_final.json','correction_rear_A_final_audit.json','correction_rear_B_final_audit.json']:
    copy(ROOT/name)
for name in ['audit_correction_training.py','audit_correction_rear.py','audit_correction_exposure.py','prepare_correction_eval.py','audit_correction_eval.py','advance_correction_eval.py','startup_guard.py']:
    copy(ROOT/'staging'/name,out/'reproduction_scripts'/name)
atomic_json(out/'complete_training_copy_receipts.json',receipts)
files=[dict(path=str(p.relative_to(out)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json']
assert len(files)==len({x['path'] for x in files})
atomic_json(out/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files)))
print(json.dumps(dict(copied=len(receipts),manifest_files=len(files),bytes=sum(x['bytes'] for x in files))))
