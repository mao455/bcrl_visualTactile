"""Exact-path cleanup and local commit after the scientific stages finish."""
import json
import subprocess
from pathlib import Path
from visuotactile.dual_data import ROOT,Pool,path,sha256,atomic_json
from visuotactile.dual_training import load_config
from tools.tight_formal import checkpoint
from tools.tight_ab_selection import verified_result

OUT=ROOT/'outputs/matched_ab_20261207'


def cleanup_logs(history):
    """Only closed subprocess console logs enumerated by the owner are eligible."""
    removed=[]
    for item in history:
        file=path(item['log'])
        if (file.parent != OUT or file.is_symlink() or not file.resolve().is_relative_to(OUT.resolve())
                or file.name != item['task']+'.log'
                or item['module'] not in ('tools.tight_project','tools.tight_ab_smoke','tools.tight_dual_dagger_collect')):
            raise ValueError('Unowned console log in stage ledger')
        if not file.exists():continue
        if not file.is_file() or file.stat().st_nlink != 1:raise ValueError('Unsafe console log inode')
        if item['returncode'] != 0:continue  # Keep concise engineering failure evidence.
        if any(other['log']==item['log'] and other['returncode']!=0 for other in history):continue
        removed.append(dict(path=str(file.relative_to(ROOT)),bytes=file.stat().st_size,sha256=sha256(file)))
        file.unlink()
    return removed


def finalize(supplements,history,*,evaluation_root='expanded'):
    result=json.loads((OUT/'final_result.json').read_text())
    if result.get('sealed_test_opened') is not False or set(supplements)!={'visual_history_a','visual_history_b'}:
        raise ValueError('Both completed matched branches required')
    for method,file in supplements.items():
        c=load_config(file);directory=path(c['output'])
        for stage,epochs in (('frontend',c['epochs']),('backend',c['backend_epochs'])):
            state=checkpoint(c,stage)
            if state['epoch']!=epochs or state['position']!=0:raise ValueError('Supplement recovery is incomplete')
        for epoch in (10,30,60):
            verified_result(directory/f'{evaluation_root}/backend_epoch_{epoch:04d}/result.json',method,
                            directory/'frontend.pt',directory/f'backend_epoch_{epoch:04d}.pt')
    manifests={'data/current/manifest.json',*(load_config(f)['manifest'] for f in supplements.values())}
    retained={};seen={}
    for manifest in manifests:
        pool=Pool(manifest);ticks=0
        for identity in pool.ids('train')+pool.ids('validation'):
            trajectory=pool.trajectory(identity);entry=trajectory.entry
            source=str(trajectory.source)
            if source not in seen:seen[source]=sha256(source)
            if seen[source]!=entry['source_sha256']:raise ValueError('Retained raw source changed: '+identity)
            ticks+=int(trajectory.data['supervision_mask'].sum())
        retained[manifest]=dict(train_histories=len(pool.ids('train')),validation_histories=len(pool.ids('validation')),valid_ticks=ticks)
    removed=cleanup_logs(history)
    atomic_json(OUT/'final_cleanup.json',dict(removed=removed,deleted_bytes=sum(v['bytes'] for v in removed),
        retained_manifests=retained,verified_unique_sources=len(seen),
        retained_feature_reason='Shared DINO cache remains referenced by all matched resume configurations; raw sources retained'))
    # Explicit small dataset indices only. Existing user staging is not committed.
    files=set()
    for name in supplements.values():
        c=load_config(name);files.update((c['manifest'],c['statistics']))
    for method in supplements:
        index=ROOT/'data/dagger_shared01'/method/'manifest.json'
        if index.exists():files.add(str(index.relative_to(ROOT)))
    for name in files:
        file=path(name)
        if file.is_symlink() or not file.resolve().is_relative_to(ROOT/'data') or file.stat().st_size>2_000_000:
            raise ValueError('Only small project data indices may be staged')
    names=sorted(files)
    subprocess.run(['git','add','--',*names],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check','--',*names],cwd=ROOT,check=True)
    changed=subprocess.run(['git','diff','--cached','--quiet','--',*names],cwd=ROOT)
    if changed.returncode==1:
        subprocess.run(['git','commit','--only','-m','Record the single shared matched A/B corrective training pool','--',*names],cwd=ROOT,check=True)
    elif changed.returncode:raise RuntimeError('Cannot inspect final staged indices')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    atomic_json(OUT/'final_commit.json',dict(commit=commit,paths=names,pushed=False))
