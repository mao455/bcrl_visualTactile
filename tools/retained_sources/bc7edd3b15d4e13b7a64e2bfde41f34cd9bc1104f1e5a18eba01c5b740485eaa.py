"""Explicit user-authorized cleanup. Plans are immutable and checked at unlink."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import stat
import time

BASE = Path(__file__).resolve().parent
BC = BASE.parents[2]
DOCS = BC.parent
RUN = BC / 'outputs/visuotactile/run'
OLD = ('tight_dagger_20261111_01', 'tight_dagger_pool_20261111_01',
       'tight_dagger_matched_20261112_01')

def dump(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(temp, path)

def fp(path):
    s = path.lstat()
    return dict(path=str(path), dev=s.st_dev, ino=s.st_ino, size=s.st_size,
                mtime_ns=s.st_mtime_ns, blocks=s.st_blocks, nlink=s.st_nlink,
                mode=s.st_mode)

def space():
    s = os.statvfs(BC)
    return dict(utc=time.time(), total=s.f_blocks*s.f_frsize,
                used=(s.f_blocks-s.f_bfree)*s.f_frsize,
                available=s.f_bavail*s.f_frsize, free=s.f_bfree*s.f_frsize)

def opened():
    found = collections.defaultdict(list)
    denied = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    s = fd.stat()
                    if stat.S_ISREG(s.st_mode):
                        found[(s.st_dev, s.st_ino)].append(int(proc.name))
                except (OSError, ProcessLookupError):
                    pass
        except PermissionError:
            denied.append(proc.name)
        except (OSError, ProcessLookupError):
            pass
    return found, denied

def protections():
    p = BC/'outputs/diagnostics/tight_entryfix_20261121_01/cleanup_manifest.json'
    rows = json.loads(p.read_text())['protected']
    existing = {}
    for name in rows:
        path = Path(name)
        if path.is_file():
            existing[str(path.resolve())] = fp(path.resolve())
        else:
            raise RuntimeError('Required protected path missing: '+name)
    for extra in ('dex_protected.json',):
        p = BASE/extra
        if p.exists():
            for name in json.loads(p.read_text()):
                path = Path(name)
                if not path.is_file():
                    raise RuntimeError('Required Dex path missing: '+name)
                existing[str(path.resolve())] = fp(path.resolve())
    return existing

def plan(kind):
    paths = []
    protected = protections()
    inodes = {(x['dev'], x['ino']) for x in protected.values()}
    rejected = []
    if kind == 'videos':
        for row in json.loads((BASE/'videos_inventory.json').read_text()):
            paths.append(Path(row['path']))
    elif kind == 'old_dagger':
        allowed = {'.pt', '.pth', '.h5', '.hdf5', '.npz', '.npy', '.pkl', '.pickle', '.csv'}
        for name in OLD:
            for directory, dirs, files in os.walk(RUN/name, followlinks=False):
                dirs[:] = [n for n in dirs if n != '.git' and not (Path(directory)/n).is_symlink()]
                paths.extend(Path(directory)/n for n in files if Path(n).suffix.lower() in allowed)
    elif kind == 'dex':
        generated = {'deliverables','outputs','logs','checkpoints','runs','wandb','diagnostics',
                     'tb_export','tb_export_core','artifacts','videos','6764','experiments'}
        source = {'.py','.sh','.md','.txt','.yaml','.yml','.toml','.ini','.cfg',
                  '.usd','.usda','.usdc','.usdz','.obj','.stl','.mtl','.urdf','.xml',
                  '.mesh','.dae','.fbx','.glb','.gltf','.mdl','.kit','.cpp','.h','.c','.cu'}
        for root in sorted(DOCS.glob('IsaacLab_DexAssemble*')):
            for directory, dirs, files in os.walk(root, followlinks=False):
                dirs[:] = [n for n in dirs if n != '.git' and not (Path(directory)/n).is_symlink()]
                rel = Path(directory).relative_to(root)
                for name in files:
                    path = Path(directory)/name
                    if not rel.parts or rel.parts[0] not in generated:
                        if '__pycache__' in rel.parts or path.suffix in {'.pyc','.pyo'}:
                            paths.append(path)
                        continue
                    # Assets and runnable source/configuration are outside authorization.
                    if any(n in {'assets','meshes','textures','materials','config','configs','params','source','scripts','apps','docker','workflows'} for n in rel.parts):
                        if path.suffix not in {'.pth','.pt','.mp4','.avi','.npz','.npy','.h5','.pyc','.log','.jsonl'}:
                            continue
                    if path.suffix.lower() in source:
                        # Text logs are generated records, but source/docs stay.
                        if path.suffix.lower() == '.txt' and any(x in name.lower() for x in ('log','stdout','stderr','output')):
                            paths.append(path)
                        continue
                    if path.suffix.lower() == '.json' and any(x in name.lower() for x in ('config','contract','manifest','runtime','protocol','threshold','control','handoff','branch','reference')):
                        continue
                    paths.append(path)
    else:
        raise ValueError(kind)
    rows = []
    for path in sorted(set(paths)):
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            rejected.append(dict(path=str(path), reason='not a direct regular path')); continue
        row = fp(path)
        if kind != 'videos' and ((row['dev'], row['ino']) in inodes or str(path) in protected):
            rejected.append(dict(path=str(path), reason='active dependency path/inode')); continue
        if time.time_ns() - row['mtime_ns'] < 120*10**9:
            rejected.append(dict(path=str(path), reason='recent write')); continue
        rows.append(row)
    inode_groups = collections.defaultdict(list)
    for row in rows:
        inode_groups[(row['dev'],row['ino'])].append(row)
    reclaimable = sum(v[0]['blocks']*512 for v in inode_groups.values() if len(v) == v[0]['nlink'])
    report = dict(version=1, kind=kind, utc=time.time(), files=rows, rejected=rejected,
                  protected=protected, apparent_bytes=sum(r['size'] for r in rows),
                  selected_allocated_bytes=sum(v[0]['blocks']*512 for v in inode_groups.values()),
                  reclaimable_bytes=reclaimable, before=space())
    dump(BASE/(kind+'_plan.json'), report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','protected','rejected')}, indent=2))
    print('files',len(rows),'rejected',len(rejected))

def apply(kind, expected):
    planpath = BASE/(kind+'_plan.json')
    raw = planpath.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError('Reviewed plan hash mismatch')
    p = json.loads(raw)
    active, denied = opened()
    journal = BASE/(kind+'_deleted.jsonl')
    if journal.exists():
        raise RuntimeError('No automatic cleanup resume')
    result = dict(kind=kind, plan_sha256=expected, before=space(), skipped=[], errors=[],
                  inaccessible_processes=denied, deleted=0, apparent_bytes=0,
                  released_allocated_bytes=0)
    with journal.open('x') as stream:
        for row in p['files']:
            path = Path(row['path'])
            try:
                now = fp(path)
                # nlink legitimately decreases when deleting other selected aliases.
                if any(now[k] != row[k] for k in ('dev','ino','size','mtime_ns','mode','blocks')):
                    result['skipped'].append(dict(path=str(path),reason='identity changed')); continue
                if (now['dev'],now['ino']) in active:
                    result['skipped'].append(dict(path=str(path),reason='open',pids=active[(now['dev'],now['ino'])])); continue
                if path.resolve() != path:
                    raise RuntimeError('Parent symlink changed')
                path.unlink()
                result['deleted'] += 1
                result['apparent_bytes'] += now['size']
                if now['nlink'] == 1:
                    result['released_allocated_bytes'] += now['blocks']*512
                stream.write(json.dumps(dict(**now,deleted_utc=time.time()))+'\n')
                if result['deleted'] % 100 == 0:
                    stream.flush(); os.fsync(stream.fileno())
            except OSError as e:
                result['errors'].append(dict(path=str(path),error=repr(e)))
        stream.flush(); os.fsync(stream.fileno())
    changed = []
    for name, old in p['protected'].items():
        try:
            new = fp(Path(name))
            if any(new[k] != old[k] for k in ('dev','ino','size','mtime_ns')):
                changed.append(name)
        except OSError:
            changed.append(name)
    result.update(after=space(), protected_count=len(p['protected']), protected_changed=changed)
    dump(BASE/(kind+'_result.json'),result)
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('operation', choices=['plan','apply'])
    a.add_argument('kind', choices=['videos','old_dagger','dex'])
    a.add_argument('--sha256')
    args = a.parse_args()
    plan(args.kind) if args.operation == 'plan' else apply(args.kind,args.sha256)
