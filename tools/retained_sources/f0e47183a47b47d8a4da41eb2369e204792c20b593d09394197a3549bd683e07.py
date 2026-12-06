import copy,importlib.util,json,sys,time
import torch
from tools.ab_next_stage import ROOT,read
from visuotactile.sensor_feedback import profile
from visuotactile.training_resources import atomic_json
from visuotactile.compact import sha256
path=ROOT/'staging/frozen_sensor_cache/offline_sensor_cache.py'
spec=importlib.util.spec_from_file_location('visuotactile.offline_sensor_cache_probe',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
old=profile(ROOT/'sensor_geometry_cache_correction_v1');new=profile(ROOT/'sensor_geometry_cache_r02_v1')
v=dict(sensor_training_cache_override=dict(version=m.VERSION,deployment_sensor=old,training_sensor=new))
snapshot=copy.deepcopy(v);actual,audit=m.resolve(v,old)
assert v==snapshot and actual==new and audit['original_estimates_preserved']==84 and audit['added_estimates']==9
plain,receipt=m.resolve({},old);assert plain==old and receipt is None
rejected=[]
for label,change in [('wrong_deployment',dict(old,normalization_clip=9.)),('wrong_completion',None),('unknown_version',None)]:
 cfg=copy.deepcopy(v);deployed=old
 if label=='wrong_deployment':deployed=change
 elif label=='wrong_completion':cfg['sensor_training_cache_override']['training_sensor']['completion_sha256']='0'*64
 else:cfg['sensor_training_cache_override']['version']='implicit'
 try:m.resolve(cfg,deployed)
 except ValueError:rejected.append(label)
 else:raise AssertionError(label)
assert not torch.cuda.is_initialized()
atomic_json(path.parent/'cpu_gate.json',dict(passed=True,utc=time.time(),extension=audit,rejected=rejected,
 explicit_no_override_preserved=True,input_metadata_not_mutated=True,module_sha256=sha256(path),
 scope='Real existing84-to93 cache extension with exact source/cache hashes and affine; current93-to-new extension still requires actual new data and GPU admission',formal_updates=0,physics_episodes=0))
print(json.dumps(dict(passed=True,extension=audit,rejected=rejected)))
