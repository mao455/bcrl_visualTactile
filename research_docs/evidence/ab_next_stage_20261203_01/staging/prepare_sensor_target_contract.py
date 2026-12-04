"""Add role-independent target digests; preserve first staging and payloads."""
import importlib.util,json,time
from pathlib import Path
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json
stage=ROOT/'staging/sensor_target_supervision.py'
spec=importlib.util.spec_from_file_location('staged_sensor_targets',stage)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
source=ROOT/'sensor_aligned_targets_staged_v1/manifest.json';manifest=read(source)
out=ROOT/'sensor_aligned_targets_contract_v2';out.mkdir(exist_ok=False)
manifest.update(provenance_refinement=dict(prior_manifest=str(source),prior_sha256=sha256(source),utc=time.time(),
 reason='Original nominal payload identity is frontend-specific; bind the actual identical target tensor independently for A/B while retaining original cache SHA. No targets regenerated or changed.'))
for identity,entry in manifest['episodes'].items():
 tensors=[]
 for role in 'AB':
  rear=ROOT/f'recurrent_local_r04_{role}_e60_attempt01'/role/'backend'/role
  path=rear/'nominal'/(identity+'.pt');index=read(rear/'nominal/index.json')
  assert sha256(path)==index['episodes'][identity]['sha256']
  r=torch.load(path,map_location='cpu',weights_only=False);tensors.append(r['target'])
 assert torch.equal(tensors[0],tensors[1]),identity
 entry['original_target_tensor_sha256']=module.tensor_digest(tensors[0])
atomic_json(out/'manifest.json',manifest)
atomic_json(out/'profile.json',dict(version=module.VERSION,manifest=str(out/'manifest.json'),manifest_sha256=sha256(out/'manifest.json')))
print(json.dumps(dict(episodes=len(manifest['episodes']),targets_bytewise_equal_between_roles=True,staged_only=True)))
