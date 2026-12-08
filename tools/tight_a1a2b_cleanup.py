"""Delete only explicitly audited A0-exclusive artifacts; preserve shared data."""
import argparse,json,os,time
from collections import Counter
from pathlib import Path
from visuotactile.dual_data import ROOT,path,sha256,atomic_json,Pool
OUT=path('outputs/matched_a1a2b_20261208')

def inventory():
    audit=json.loads((OUT/'historical_pool_audit.json').read_text());candidates=[]
    qualified=Pool(audit['qualified_manifest']);base=Pool()
    protected={path(e['path']).resolve() for pool in (base,qualified) for e in pool.manifest['entries'].values()}
    protected.update(path(v).resolve() for v in (base.manifest['observations'],qualified.manifest['observations']))
    for item in audit['rows']:
        if item['method']=='visual_history_b':protected.add(path(item['path']).resolve())
    def add(f,kind,reason,producer,source=None):
        f=path(f)
        if not f.exists():return
        assert not f.is_symlink() and f.resolve().is_relative_to(ROOT)
        assert f.resolve() not in protected
        stat=f.stat();assert stat.st_nlink==1,('shared hardlink',str(f))
        candidates.append(dict(path=str(f.relative_to(ROOT)),real_path=str(f.resolve()),type=kind,producer=producer,producer_sha256=source,sha256=sha256(f),size=stat.st_size,allocated=stat.st_blocks*512,inode=stat.st_ino,device=stat.st_dev,nlink=stat.st_nlink,reason=reason,qualified_consumers=[]))
    for item in audit['rows']:
        if item['decision']=='exclude_A0_new_capture':
            assert item['nlink']==1
            add(item['path'],'A0_new_raw','User explicitly excludes this round A0-produced capture; raw PD labels audited, provenance is disallowed architecture','visual_history_a',item['student']['backend_sha256'])
    # Preserve all base A0 geometric frontend checkpoints and original identity.
    for f in path('outputs/visual_history_a').glob('backend*.pt'):add(f,'A0_backend','Retired geometric-command direct-add architecture; replaced by fresh A1 backend','visual_history_a')
    for f in path('outputs/visual_history_a_dagger01').glob('*.pt'):add(f,'A0_mixed_supplement','Retired A0 supplementary weights trained on excluded mixed pool','visual_history_a')
    for root in ('outputs/visual_history_a/nominal','outputs/visual_history_a_dagger01/nominal'):
        for f in path(root).glob('*.pt'):add(f,'A0_nominal','Retired A0 command-centred consumer; A1 builds its own state-plan cache identity','visual_history_a')
    excluded_hashes={r['sha256'] for r in audit['rows'] if r['method']=='visual_history_a'}
    import torch
    for f in path('outputs/visual_history_b/features').glob('*.pt'):
        cached=torch.load(f,map_location='cpu',weights_only=False,mmap=True)
        if cached['identity'].get('source') in excluded_hashes:
            add(f,'A0_shared_feature','Frozen features derived exclusively from excluded A0 new capture','visual_history_a',cached['identity']['source'])
        del cached
    for f in path('outputs/visual_history_b_dagger01/nominal').glob('*.pt'):
        add(f,'retired_mixed_nominal','Superseded frontend from retired mixed pool; B checkpoint identity retained','visual_history_b_mixed_supplement')
    # The A-only observations contain this round alone, verified by exact keys.
    a_manifest=path('data/dagger_shared01/visual_history_a/manifest.json')
    value=json.loads(a_manifest.read_text())
    excluded={r['identity'] for r in audit['rows'] if r['method']=='visual_history_a'}
    assert set(value['entries']).issubset(excluded)
    add(value['observations'],'A0_new_numeric','A0-exclusive new derived observations; light manifest retained','visual_history_a')
    # Shared mixed observations and B mixed checkpoints remain quarantined for
    # provenance. They are explicitly not traversed or erased by cleanup.
    return dict(utc=time.time(),qualified_manifest_sha256=sha256(audit['qualified_manifest']),protected_raw_count=len(protected),candidates=candidates,quarantined=['data/dagger_shared01/shared','outputs/visual_history_b_dagger01'],reason='mixed/shared provenance retained; excluded from all new training')

def execute():
    evidence=inventory();atomic_json(OUT/'cleanup_inventory.json',evidence)
    opened=set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            for fd in (proc/'fd').iterdir():
                try:opened.add(str(fd.resolve()))
                except (OSError,RuntimeError):pass
        except (PermissionError,FileNotFoundError):pass
    for row in evidence['candidates']:
        assert row['real_path'] not in opened,('open file',row['path'])
    deleted=[]
    for row in evidence['candidates']:
        f=path(row['path']);st=f.stat()
        assert not f.is_symlink() and str(f.resolve())==row['real_path']
        assert (st.st_dev,st.st_ino,st.st_nlink,st.st_size)==(row['device'],row['inode'],1,row['size'])
        assert sha256(f)==row['sha256']
        f.unlink();deleted.append(row)
        atomic_json(OUT/'cleanup_receipt.json',dict(utc=time.time(),deleted=deleted,files=len(deleted),logical_bytes=sum(r['size'] for r in deleted),released_allocated_bytes=sum(r['allocated'] for r in deleted),counts=dict(Counter(r['type'] for r in deleted))))
    audit=json.loads((OUT/'historical_pool_audit.json').read_text());pool=Pool(audit['qualified_manifest'])
    for i in pool.ids('train')+pool.ids('validation'):pool.trajectory(i)
    for r in audit['rows']:
        if r['method']=='visual_history_b':assert sha256(r['path'])==r['sha256']
    atomic_json(OUT/'cleanup_postcheck.json',dict(utc=time.time(),qualified_pool_readable=True,B_raw_hashes_preserved=True,base_frontend_A0_sha256=sha256('outputs/visual_history_a/frontend.pt'),base_frontend_B_sha256=sha256('outputs/visual_history_b/frontend.pt'),base_backend_B_sha256=sha256('outputs/visual_history_b/backend.pt')))
    print(json.dumps(dict(files=len(deleted),released_allocated_bytes=sum(r['allocated'] for r in deleted))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.execute:execute()
    else:atomic_json(OUT/'cleanup_inventory.json',inventory())
