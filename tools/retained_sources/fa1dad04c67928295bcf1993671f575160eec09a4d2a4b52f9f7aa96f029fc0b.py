"""Read-only path-reference scan. PT tensor storage records are never read."""
from pathlib import Path
import collections, json, os, pickletools, re, subprocess, time, zipfile
ROOT = Path('/home/CNS2025331827/docs/bc+rl_RSS/outputs/visuotactile')
AUD = ROOT/'run/tight_fresh_20261114_05/cpu_audits'
inv = json.loads((AUD/'space_inventory_20261114_raw.json').read_text())
draft = json.loads((AUD/'space_inventory_20261114_candidates_draft.json').read_text())
candidate_paths = {x['path'] for x in draft['candidate_files'] + draft['excluded_checkpoints']}
refs = collections.defaultdict(list)
counts = collections.Counter()
errors=[]
PAT = re.compile(r'(?:outputs/visuotactile/)?(run/[^\s\"\'`<>]+?\.pt)')
def inspect(strings, source, kind):
    found=set()
    for val in strings:
        for m in PAT.finditer(val):
            if m.group(1) in candidate_paths:
                found.add(m.group(1))
    for p in found:
        refs[p].append({'source':source,'kind':kind})
# All output PT pickle metadata, once per inode. Zip central-directory metadata only.
for g in inv['inode_groups']:
    x=g[0];p=ROOT/x['path']
    if p.suffix != '.pt':continue
    try:
        with zipfile.ZipFile(p) as z:
            pk=[i for i in z.infolist() if i.filename.endswith('/data.pkl') or i.filename=='data.pkl']
            if len(pk)!=1:errors.append({'source':x['path'],'reason':'no unique data.pkl'});continue
            i=pk[0]
            if i.file_size>2*1024*1024:errors.append({'source':x['path'],'reason':'data.pkl exceeds 2 MiB metadata-only bound','bytes':i.file_size});continue
            buf=z.read(i)
            vals=[arg for op,arg,pos in pickletools.genops(buf) if op.name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE','BINUNICODE8','STRING') and isinstance(arg,str)]
            inspect(vals,x['path'],'pt_data_pickle_only')
            counts['pt_metadata_files']+=1;counts['pt_metadata_bytes']+=len(buf)
    except Exception as exc:errors.append({'source':x['path'],'reason':str(exc)[:160]})
print('PT DONE',dict(counts),'errors',len(errors),flush=True)
# Output metadata/doc/script references; JSON comprehensively scanned separately too.
for g in inv['inode_groups']:
    for x in g:
        p=ROOT/x['path']
        if p.suffix not in ('.json','.md','.py','.sh','.yaml','.toml'):continue
        if p.parent==AUD and p.name.startswith('space_'):continue
        if x['size']>64*1024*1024:errors.append({'source':x['path'],'reason':'text exceeds 64MiB bound'});continue
        try:txt=p.read_text();inspect([txt],x['path'],'outputs_text');counts['output_text_files']+=1
        except Exception as exc:errors.append({'source':x['path'],'reason':str(exc)[:160]})
print('OUTPUT DONE',dict(counts),flush=True)
# Only registered worktrees of this git repository, not unrelated projects.
raw=subprocess.check_output(['git','worktree','list','--porcelain'],text=True)
worktrees=[Path(l.split(' ',1)[1]) for l in raw.splitlines() if l.startswith('worktree ')]
skip={'.git','outputs','.venv','.venv_isaacsim','__pycache__','.pytest_cache','node_modules','logs','wandb'}
for wt in worktrees:
    for d,dirs,files in os.walk(wt,followlinks=False):
        dirs[:]=[n for n in dirs if n not in skip and not n.startswith('.venv') and not (Path(d)/n).is_symlink()]
        for n in files:
            p=Path(d)/n
            if p.is_symlink() or p.suffix not in ('.json','.md','.py','.sh','.yaml','.toml'):continue
            try:
                if p.stat().st_size>64*1024*1024:continue
                inspect([p.read_text()],str(p),'registered_worktree_text');counts['worktree_text_files']+=1
            except (OSError,UnicodeError):continue
    counts['registered_worktrees']+=1
print('TREES DONE',dict(counts),flush=True)
out={'counts':dict(counts),'worktrees':[str(x) for x in worktrees],'references':dict(refs),'unreadable_or_bounded_pt_metadata':errors,'contract':'No torch.load, pickle.loads, tensor storage read, or large-file SHA. Only ZIP data.pkl <=2MiB and JSON/MD/scripts. No deletion.'}
(AUD/'space_inventory_20261114_deep_references.json').write_text(json.dumps(out,indent=2))
print('saved deep references',len(refs),flush=True)
