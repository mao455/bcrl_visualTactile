import sys,importlib.util
from pathlib import Path
staging=Path(__file__).resolve().parent
for name,path in [('visuotactile.sensor_feedback',staging/'sensor_feedback.py'),
 ('visuotactile.models.native_dp',staging/'integration/visuotactile/models/native_dp.py'),
 ('visuotactile.native_data',staging/'integration/visuotactile/native_data.py')]:
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
 sys.modules[name]=mod;spec.loader.exec_module(mod)
 parent,attr=name.rsplit(".",1)
 setattr(importlib.import_module(parent),attr,mod)
import pytest
sys.path.insert(0,str(Path('tests').resolve()))
raise SystemExit(pytest.main([str(staging/'test_sensor_feedback.py'),'tests/test_target_residual.py','tests/test_horizon12.py','-q']))
