import os,pathlib,re,json,collections
B=pathlib.Path('/home/CNS2025331827/docs');R=B/'bc+rl_RSS';S=B/'bc+rl_RSS_continuous_vision_20261114';O=pathlib.Path('/tmp/tight-unify-20261118')
pattern=re.compile(r'bc\+rl_RSS[A-Za-z0-9_-]*')
refs=collections.defaultdict(list);syms=[];scanned=0
roots=[S,R/'outputs',pathlib.Path.home()/'.config/systemd/user',pathlib.Path.home()/'.config/Code/User']
for root in roots:
 for parent,ds,fs in os.walk(root,followlinks=False):
  ds[:]=[x for x in ds if x not in ('.git','__pycache__','.cache','node_modules')]
  for n in ds+fs:
   p=pathlib.Path(parent)/n
   if p.is_symlink():syms.append({'path':str(p),'target':os.readlink(p),'resolved':str(p.resolve()),'exists':p.exists()})
  for n in fs:
   p=pathlib.Path(parent)/n
   if p.is_symlink() or p.suffix not in ('.py','.sh','.json','.yaml','.yml','.toml','.service','.cfg','.ini','.pth','.md'):continue
   try:
    if p.stat().st_size>20*1024**2:continue
    s=p.read_text();scanned+=1
   except (OSError,UnicodeError):continue
   for m in set(pattern.findall(s)):refs[m].append(str(p))
(O/'dependencies.json').write_text(json.dumps({'scanned':scanned,'references':refs,'symlinks':syms},indent=2))
print(scanned,len(refs),'broken',sum(not s['exists'] for s in syms))
