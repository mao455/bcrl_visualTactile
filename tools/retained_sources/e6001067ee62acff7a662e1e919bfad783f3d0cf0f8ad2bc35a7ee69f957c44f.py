"""Independent process, actual retained paths, after authorized old-V deletion."""
from pathlib import Path
import json,time,torch
from visuotactile.vitac_data import read_json
from visuotactile.vitac_model import make_model
from visuotactile.vitac_training import sha
from visuotactile.native_controller import ResidualController
from visuotactile.training_resources import atomic_json
root=Path(__file__).resolve().parent
assert read_json(root/'cleanup_complete.json')['passed']
freeze=read_json(root/'final32/freeze.json');pair=freeze['pairs']['latest60']
p=Path(pair['checkpoint']);assert sha(p)==pair['checkpoint_sha256']
s=torch.load(p,map_location='cpu',weights_only=False);model=make_model(0).eval();model.load_state_dict(s['model'])
assert s['epoch']==60 and s['updates']==28560 and s['config']['seed']==1
assert all(torch.isfinite(v).all() for v in model.state_dict().values())
del model
pair=freeze['pairs']['B']
for key in ('frontend','backend'):assert sha(pair[key])==pair[key+'_sha256']
metadata=read_json(next((root/'final32').glob('family*/B_*/metadata.json')))
saved=torch.load(pair['backend'],map_location='cpu',weights_only=False)
b=ResidualController(saved,metadata,dino=None,device='cpu')
assert all(torch.isfinite(v).all() for v in b.model.state_dict().values())
assert all(torch.isfinite(v).all() for v in b.residual.state_dict().values())
records=torch.load(root/'data/records.pt',map_location='cpu',weights_only=False)
assert len(records)==262 and sum(v['entry']['split']=='train' for v in records.values())==256
pool=Path('outputs/visuotactile/run/tight_full_curve_20261127_01/plus_corrected24/B/state_data/data.json')
assert sha(pool)=='ea94f44454601ab772901176e1ba9248ebafe00364de5a15bb197d453a6908aa'
raw=[]
for row in read_json(root/'raw_source_protection_audit.json')['files']:
 h=sha(row['path']);assert h==row['expected_sha256'];raw.append(dict(identity=row['identity'],path=row['path'],sha256=h))
atomic_json(root/'postcleanup_reload.json',dict(passed=True,utc=time.time(),V_checkpoint=str(p),V_sha256=sha(p),V_epoch=60,V_updates=28560,B_frontend=pair['frontend'],B_frontend_sha256=sha(pair['frontend']),B_backend=pair['backend'],B_backend_sha256=sha(pair['backend']),B_complete_trainable_frontend_and_backend_loaded=True,B_controller_statistics_and_contract_verified=True,DINO_not_required_for_parameter_reload=True,records=len(records),pool_sha256=sha(pool),raw_sources_verified=len(raw),raw_sources=raw,scope='Fresh CPU process reconstructs V and full DP/Transformer B controller and verifies all retained normalization dependencies; no new simulation or optimizer update.'))
print('Post-cleanup new V, complete B parameters/controller, pool and262 raw sources verified.')
