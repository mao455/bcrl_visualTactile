import os,json,subprocess,pathlib,hashlib,time,collections
base=pathlib.Path('/home/CNS2025331827/docs'); root=base/'bc+rl_RSS'; dest=pathlib.Path('/tmp/tight-unify-20261118')
def git(p,*a):
 r=subprocess.run(['git','-C',str(p),*a],capture_output=True,text=True); return r.stdout.strip() if r.returncode==0 else {'error':r.stderr.strip()}
main=git(root,'rev-parse','origin/feature/tight-state-foundation')
proc=[]
for p in pathlib.Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  refs={k:os.readlink(p/k) for k in ['cwd','exe']}; refs['cmdline']=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  env=(p/'environ').read_bytes().split(b'\0'); refs['environment_paths']=[x.decode(errors='replace').split('=',1)[0] for x in env if b'bc+rl_RSS' in x]
  refs['fds']=[os.readlink(f) for f in (p/'fd').iterdir() if f.exists()]
  refs['maps']=[x.split()[-1] for x in (p/'maps').read_text().splitlines() if 'bc+rl_RSS' in x]
  if any('bc+rl_RSS' in str(v) for v in refs.values()):proc.append({'pid':int(p.name),**refs})
 except (OSError,PermissionError):pass
(dest/'process_references.json').write_text(json.dumps(proc,indent=2))
rows=[]; hashes=collections.defaultdict(list)
for d in sorted(base.glob('*bc+rl_RSS*')):
 row={'path':str(d),'realpath':str(d.resolve()),'kind':'symlink' if d.is_symlink() else 'directory'}
 if (d/'.git').exists():
  row.update(kind='git_worktree' if (d/'.git').is_file() else 'git_primary',head=git(d,'rev-parse','HEAD'),branch=git(d,'branch','--show-current'),common_dir=git(d,'rev-parse','--path-format=absolute','--git-common-dir'),status=git(d,'status','--porcelain=v1','--untracked-files=all'),remotes=git(d,'remote','-v'),unique_commits=git(d,'log','--oneline',main+'..HEAD'),difference=git(d,'diff','--name-status',main,'HEAD'),ignored=git(d,'ls-files','--others','--ignored','--exclude-standard'))
 row.update(files=0,code_files=0,logical_bytes=0,allocated_bytes=0,large_files=[],symlinks=[],errors=[])
 seen=set()
 for parent,ds,fs in os.walk(d,followlinks=False):
  for n in ds+fs:
   p=pathlib.Path(parent)/n
   try:
    st=p.lstat()
    if p.is_symlink():row['symlinks'].append({'path':str(p.relative_to(d)),'target':os.readlink(p),'resolved':str(p.resolve()),'exists':p.exists()});continue
    inode=(st.st_dev,st.st_ino)
    if inode not in seen:row['allocated_bytes']+=st.st_blocks*512;seen.add(inode)
    if not p.is_file():continue
    row['files']+=1;row['logical_bytes']+=st.st_size
    if st.st_size>=100*1024**2:row['large_files'].append({'path':str(p.relative_to(d)),'bytes':st.st_size,'allocated':st.st_blocks*512,'nlink':st.st_nlink})
    if p.suffix in ('.py','.sh','.toml','.yaml','.yml','.json') and not any(x in p.relative_to(d).parts for x in ('.git','outputs','.cache','.venv_isaacsim','__pycache__')):
     row['code_files']+=1
     if st.st_size<5*1024**2:hashes[hashlib.sha256(p.read_bytes()).hexdigest()].append(str(p))
   except OSError as e:row['errors'].append(str(e))
 row['process_pids']=[p['pid'] for p in proc if str(d)+'/' in json.dumps(p) or p['cwd']==str(d)]
 row['recommendation']='retain_pending_dependency_and_protection_audit'
 rows.append(row)
 (dest/'directories.json').write_text(json.dumps({'mainline':main,'directories':rows},indent=2))
 print(d.name,row['files'],round(row['allocated_bytes']/1024**3,3),len(row['process_pids']),flush=True)
(dest/'code_hashes.json').write_text(json.dumps(hashes,indent=2))
print('DONE',len(rows),flush=True)
