import os,json,pathlib,subprocess,shutil,collections,time
R=pathlib.Path.cwd();P=R/'research_docs/evidence/project_unification_20261118';D=pathlib.Path('/tmp/tight-unify-20261118');A=R/'outputs/project_archive/20261118'
old=json.loads((D/'directories.json').read_text()); deps=json.loads((D/'dependencies.json').read_text())
wt=subprocess.check_output(['git','worktree','list','--porcelain'],text=True); (A/'audit/worktrees_after.txt').write_text(wt)
rows=[]
for row in old['directories']:
 p=pathlib.Path(row['path']); current=p==R
 head=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
 status=subprocess.check_output(['git','-C',str(p),'status','--porcelain=v1','--untracked-files=all'],text=True).strip()
 unchanged=head==row['head'] and status==row.get('status','')
 rows.append(dict(path=str(p),exists=p.exists(),resolved=str(p.resolve()),head=head,archive_locked=(not current and 'worktree '+str(p.resolve())+'\n' in wt and '\nlocked' in wt.split('worktree '+str(p.resolve())+'\n',1)[1].split('\n\n')[0]),original_status_preserved=unchanged,exception='canonical upgrade' if current else 'private dirty-note snapshot branch' if p.name=='bc+rl_RSS_narrow_followup' else None))
 assert p.exists()
 if not current:assert p.is_symlink() and rows[-1]['archive_locked']
 if not current and p.name!='bc+rl_RSS_narrow_followup':assert unchanged,(str(p),status)
new_broken=[s for s in deps['symlinks'] if s['exists'] and not pathlib.Path(s['path']).exists()];assert not new_broken
broken=[s for s in deps['symlinks'] if not s['exists']]
(A/'audit/preexisting_broken_links.json').write_text(json.dumps(broken,indent=2))
seen=set();allocated=0;files=0
for parent,ds,fs in os.walk(R,followlinks=False):
 for n in ds+fs:
  p=pathlib.Path(parent)/n
  try:s=p.lstat()
  except FileNotFoundError:continue
  key=(s.st_dev,s.st_ino)
  if key not in seen:allocated+=s.st_blocks*512;seen.add(key)
  files+=int(p.is_file() and not p.is_symlink())
refs=[]
for proc in pathlib.Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  cwd=os.readlink(proc/'cwd')
  if ('bc+rl_RSS' in cwd or 'bc+rl_RSS' in cmd) and ('kit' in cmd.lower() or ' -m tools.tight_' in cmd or ' -m visuotactile.' in cmd):refs.append(dict(pid=int(proc.name),cwd=cwd,command=cmd))
 except (OSError,PermissionError):pass
summaries=[json.loads((A/n).read_text()) for n in ['archive_summary.json','archive_final_tree_summary.json']]
result=dict(utc=time.time(),worktrees=rows,parallel_directories=1,legacy_symlink_aliases=130,preexisting_broken_links=len(broken),newly_broken_links=new_broken,link_scope='Original scanned25398 links: preexisting missing historical payloads preserved; current72/130/original400 separately verified',before_allocated_bytes=sum(r['allocated_bytes'] for r in old['directories']),after_unique_inode_allocated_bytes=allocated,after_regular_file_paths=files,dedup_released_allocated_bytes=sum(s['released_allocated_bytes'] for s in summaries),dedup_file_count=sum(s['deduplicated_files'] for s in summaries),disk=shutil.disk_usage(R)._asdict(),owned_research_process_candidates=refs)
(P/'final_paths_and_disk.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='worktrees'})
