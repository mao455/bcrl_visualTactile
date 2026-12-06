"""Explicit-path migration/checking of audited data; no suffix-based deletion.

The external plan is temporary. Catalogs contain acquisition provenance only.
Only the primary operator executes migration after reviewing that plan.
"""
import argparse,hashlib,json,os
from pathlib import Path
from visuotactile.dual_data import ROOT,atomic_json,sha256


def checked(relative):
    p=ROOT/relative
    if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(ROOT):
        raise ValueError('Expected an internal regular file: '+str(p))
    if p.stat().st_dev!=ROOT.stat().st_dev:raise ValueError('Cross-mount migration refused')
    return p


def migrate(planfile):
    plan=json.loads(Path(planfile).read_text())
    catalog_file=ROOT/'data/retained_catalog.json'
    catalog=json.loads(catalog_file.read_text()) if catalog_file.exists() else dict(version='retained_acquisition_inputs_v1',aliases={},files={},raw=[],historical_manifests=[])
    catalog.setdefault('origin_root',str(ROOT))
    for row_number,row in enumerate(plan['retain']):
        old=row['path'];expected=row['sha256'];target=row['destination']
        if old in catalog['aliases']:
            if catalog['aliases'][old]!=target:raise ValueError('Migration identity changed')
            continue
        dest=ROOT/target
        if dest.is_symlink() or not dest.resolve().is_relative_to(ROOT):raise ValueError('Unsafe destination')
        dest.parent.mkdir(parents=True,exist_ok=True)
        if (ROOT/old).exists():
            source=checked(old)
            if source.stat().st_size!=row['size'] or sha256(source)!=expected:
                raise ValueError('Source changed during audit: '+old)
            parent_mode=source.parent.stat().st_mode
            if source.parent.stat().st_uid!=os.getuid():raise PermissionError('Foreign-owned data')
            source.parent.chmod(parent_mode|0o200)
            try:
                if dest.exists():
                    if sha256(dest)!=expected:raise ValueError('Content-addressed collision')
                    source.unlink()
                else:
                    inode=source.stat().st_ino;source.rename(dest)
                    if dest.stat().st_ino!=inode or sha256(dest)!=expected:raise ValueError('Atomic move verification failed')
            finally:source.parent.chmod(parent_mode)
        elif not dest.is_file() or dest.stat().st_size!=row['size'] or sha256(dest)!=expected:
            raise ValueError('Neither an audited source nor its verified migrated destination exists: '+old)
        catalog['aliases'][old]=target
        catalog['files'][target]=dict(sha256=expected,size=row['size'],role=row['role'])
        if row['role']=='raw':catalog['raw'].append({k:v for k,v in row.items() if k not in ('device','inode')})
        if row['role']=='manifest':catalog['historical_manifests'].append(target)
        if row_number%100==0:atomic_json(catalog_file,catalog)
    atomic_json(catalog_file,catalog)
    manifest=ROOT/'data/current/manifest.json';current=json.loads(manifest.read_text())
    for entry in current['entries'].values():entry['path']=catalog['aliases'].get(entry['path'],entry['path'])
    atomic_json(manifest,current)
    return dict(retained_files=len(catalog['files']),source_aliases=len(catalog['aliases']),raw_histories=len(catalog['raw']))


def verify(hash_files=False):
    catalog=json.loads((ROOT/'data/retained_catalog.json').read_text());count=0
    for relative,row in catalog['files'].items():
        p=checked(relative)
        if p.stat().st_size!=row['size']:raise ValueError('Retained size mismatch: '+relative)
        if hash_files and sha256(p)!=row['sha256']:raise ValueError('Retained hash mismatch: '+relative)
        count+=1
    from visuotactile.dual_data import Pool,supervision_audit
    return dict(retained=count,current=supervision_audit(Pool(),hash_sources=hash_files))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['migrate','verify']);p.add_argument('--plan');p.add_argument('--hash',action='store_true');a=p.parse_args()
    print(json.dumps(migrate(a.plan) if a.operation=='migrate' else verify(a.hash),ensure_ascii=False,indent=2))
