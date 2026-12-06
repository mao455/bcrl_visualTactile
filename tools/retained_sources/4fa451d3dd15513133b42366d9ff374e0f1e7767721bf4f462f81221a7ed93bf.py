from pathlib import Path
import json
from visuotactile.compact import sha256
from tools.ab_next_stage import ROOT
stage=ROOT/'staging/frozen_sensor_cache';stage.mkdir(exist_ok=False)
module='''"""Explicit offline cache extension without altering deployed model metadata."""
import copy
from .sensor_continuation import cache_rebinding
from .sensor_feedback import validate
VERSION='frozen_front_training_sensor_cache_v1'

def resolve(configuration,deployed):
    deployed=validate(deployed)
    override=configuration.get('sensor_training_cache_override')
    if override is None:return deployed,None
    if set(override)!={'version','deployment_sensor','training_sensor'} or override['version']!=VERSION:
        raise ValueError('Unknown training-only sensor cache override')
    if deployed is None or override['deployment_sensor']!=deployed:
        raise ValueError('Training cache override is not bound to deployed sensor identity')
    training=validate(override['training_sensor'])
    audit=cache_rebinding(deployed,training)
    return training,dict(audit,version=VERSION,deployed_profile_unchanged=True,model_parameters_changed=False)

def frontend(configuration,model_profile):
    result=copy.deepcopy(model_profile)
    result['sensor'],audit=resolve(configuration,result['sensor'])
    return result,audit
'''
(stage/'offline_sensor_cache.py').write_text(module)
changes={}
def edit(path,old,new):
 p=Path(path);s=changes.get(path,p.read_text());assert s.count(old)==1,(path,old);changes[path]=s.replace(old,new)
edit('tools/tight_fresh_backend.py',"    session = copy.deepcopy(read(root / 'session.json'))", "    override=root/'sensor_training_cache_override.json'\n    if override.exists():\n        from visuotactile.offline_sensor_cache import resolve\n        v['sensor_training_cache_override']=read(override)\n        _,v['sensor_training_cache_admission']=resolve(v,v.get('sensor_geometry'))\n    session = copy.deepcopy(read(root / 'session.json'))")
edit('tools/tight_finish.py',"        if cadence is not None:identity_fields['planning_cadence']=cadence", "        if v.get('sensor_training_cache_override') is not None:\n            identity_fields['sensor_training_cache_override']=v['sensor_training_cache_override']\n        if cadence is not None:identity_fields['planning_cadence']=cadence")
edit('tools/tight_finish.py',"                        attach(records,data,model.frontend_geometry_profile)", "                        from visuotactile.offline_sensor_cache import frontend\n                        attachment,audit=frontend(v,model.frontend_geometry_profile)\n                        attach(records,data,attachment)\n                        if audit is not None:write(root/'sensor_training_cache_admission.json',audit)")
edit('visuotactile/anchor_continue.py',"    if index.get('planning_cadence')!=cadence:raise ValueError('Backend and cache cadence differ')", "    if index.get('planning_cadence')!=cadence:raise ValueError('Backend and cache cadence differ')\n    if index.get('sensor_training_cache_override')!=v.get('sensor_training_cache_override'):\n        raise ValueError('Backend and nominal cache sensor attachment differ')")
edit('visuotactile/anchor_continue.py',"        configuration['sensor_geometry_cache_audit']=attach_records(records,data,v['sensor_geometry'])", "        from .offline_sensor_cache import resolve\n        attachment,audit=resolve(v,v['sensor_geometry'])\n        configuration['sensor_geometry_cache_audit']=attach_records(records,data,attachment)\n        if audit is not None:configuration['sensor_training_cache_admission']=audit")
for path,s in changes.items():
 p=stage/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
(stage/'source_bindings.json').write_text(json.dumps({p:sha256(p) for p in changes},indent=2))
print(stage)
