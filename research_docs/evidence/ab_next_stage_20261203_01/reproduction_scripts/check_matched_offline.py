import sys,importlib.util,json,time
from pathlib import Path
import pytest,torch
from visuotactile.compact import sha256
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');O=R/'staging/matched_offline'
for name in ['offline_planning','native_data']:
 spec=importlib.util.spec_from_file_location('visuotactile.'+name,O/'visuotactile'/(name+'.py'))
 mod=importlib.util.module_from_spec(spec);sys.modules['visuotactile.'+name]=mod;spec.loader.exec_module(mod)
 import visuotactile
 setattr(visuotactile,name,mod)
start=time.time();torch.set_num_threads(1)
code=pytest.main(['-q','tests/test_offline_planning.py','tests/test_residual_cache_planning.py','tests/test_matched_cadence.py',str(O/'test_matched.py')])
assert not torch.cuda.is_initialized()
(O/'regression.json').write_text(json.dumps(dict(exit_code=int(code),passed=code==0,utc=time.time(),wall_s=time.time()-start,
 implementation={name:sha256(O/'visuotactile'/(name+'.py')) for name in ['offline_planning','native_data']},production_changed=False,physics_episodes=0),indent=2))
sys.exit(code)
