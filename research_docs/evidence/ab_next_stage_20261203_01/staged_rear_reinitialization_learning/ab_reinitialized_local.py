"""Configure matched repaired-estimate local learning and reuse identical frozen nominal inputs."""
import argparse,time
from pathlib import Path
from tools.ab_next_stage import ROOT,read
from visuotactile.compact import sha256
from visuotactile.training_resources import atomic_json

def configure(root,role):
 from tools.ab_local_feedback import configure as base_configure
 from visuotactile.frozen_local_history import PROFILE
 reg=read(root/'registration.json');assert reg['sensor']['estimator_extension']==reg['trained_estimator_extension']
 assert read(ROOT/'frozen_history_gpu_window01/result.json')['passed']
 base_configure(root,role)
 for dest in [root/role/'backend',root/role/'backend'/role]:
  for name in ['configuration.json','session.json']:
   path=dest/name;value=read(path);value['residual_pair']['frozen_local_history_reuse']=PROFILE;atomic_json(path,value)

def reuse(root,role):
 reg=read(root/'registration.json');source=Path(reg['reuse_nominal_root']);rear=root/role/'backend'/role;cfg=read(rear/'configuration.json')['residual_pair']
 assert read(source.parents[2]/'project_exit.json')['children_reaped']
 old=read(source/'nominal/index.json');old_cfg=read(source/'configuration.json')['residual_pair'];data=read(rear/'state_data/data.json')
 assert sha256(rear/'state_data/data.json')==old['data_sha256']==reg['data_sha256']
 assert old['base_sha256']==cfg['bases'][role]['sha256']==reg['frontend_sha256']
 assert sha256(cfg['bases'][role]['checkpoint'])==old['base_sha256']
 assert old['planning_cadence']==cfg['planning_cadence']==old_cfg['planning_cadence']
 assert sha256(rear/'state_data/statistics.pt')==old['statistics_sha256']
 assert old['cache_offline_planning_profile']==read(root/'matched_offline_planning.json')
 assert set(old['episodes'])==set(data['splits']['train']+data['splits']['validation'])
 # residual_setup requires both identity metadata and the original action scales.
 # Validate the complete immutable dependency set before writing any links.
 from visuotactile.fresh_contracts import residual_normalization
 scales=read(source/'nominal/scales.json')
 statistics_sha256=sha256(cfg['residual_statistics_path'])
 normalization=residual_normalization(data,cfg)
 for artifact in (old,scales):
  assert artifact['residual_statistics_sha256']==statistics_sha256
  assert artifact['residual_normalization_identity']==normalization
 expected={identity+'.pt' for identity in old['episodes']}|{'index.json','scales.json'}
 assert {path.name for path in (source/'nominal').iterdir()}==expected,'Unreviewed nominal cache dependency'
 auxiliary={name:sha256(source/'nominal'/name) for name in ('index.json','scales.json')}
 for identity,entry in old['episodes'].items():assert sha256(source/'nominal'/(identity+'.pt'))==entry['sha256'],identity
 destination=rear/'nominal';destination.mkdir(exist_ok=True)
 assert destination.is_dir() and not destination.is_symlink() and not list(destination.iterdir()),'Only the prepared empty destination may receive immutable links'
 for identity in old['episodes']:(destination/(identity+'.pt')).symlink_to(source/'nominal'/(identity+'.pt'))
 for name in auxiliary:(destination/name).symlink_to(source/'nominal'/name)
 assert {path.name for path in destination.iterdir()}==expected
 assert all(sha256(destination/name)==digest for name,digest in auxiliary.items())
 atomic_json(root/'nominal_reuse.json',dict(utc=time.time(),role=role,source=str(source/'nominal'),index_sha256=auxiliary['index.json'],auxiliary_sha256=auxiliary,complete_dependency_files=len(expected),residual_statistics_sha256=statistics_sha256,residual_normalization_identity=normalization,episodes=len(old['episodes']),all_tensor_payload_sha256_checked=True,base_sha256=old['base_sha256'],data_sha256=old['data_sha256'],planning_cadence=old['planning_cadence'],new_frontend_updates=0,scope='Exact frozen frontend, data, normalizers, cadence and matched sampler; only separately attached rear measured-geometry cache differs'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['configure','reuse']);p.add_argument('--root',type=Path,required=True);p.add_argument('--role',choices=['A','B'],required=True);a=p.parse_args();(configure if a.mode=='configure' else reuse)(a.root,a.role)
