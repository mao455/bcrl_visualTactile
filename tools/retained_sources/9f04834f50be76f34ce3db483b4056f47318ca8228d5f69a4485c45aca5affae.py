import torch,json,pathlib,hashlib
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=pathlib.Path('/tmp/tight-unify-20261118');S=R.parent/'bc+rl_RSS_continuous_vision_20261114';torch.set_num_threads(2)
protected=json.loads((S/'research_docs/evidence/tight_recovery_20261118/protected.json').read_text())['files'];rows=[]
for f,h in protected.items():
 p=pathlib.Path(f);digest=hashlib.file_digest(p.open('rb'),'sha256').hexdigest();assert digest==h,f;rows.append(dict(path=f,sha256=h,bytes=p.stat().st_size))
(O/'protected_before.json').write_text(json.dumps(rows,indent=2))
p=R/'outputs/visuotactile/run/tight_long_20261117_01/round05/learning'
for role in 'AB':
 for f in [p/role/'training/best.pt',p/role/'backend'/role/'training/best.pt',p/role/'training/last.pt']:
  if not f.exists():print('MISSING',f);continue
  x=torch.load(f,map_location='cpu',weights_only=False,mmap=True);print(str(f),list(x))
  for k in ['configuration','contract','frontend_checkpoint','normalization','data','checkpoint','state','rng_state']:
   if k in x:print(k,str(x[k])[:2500])
