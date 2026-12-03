"""Stage an explicitly registered frozen-policy estimator variant; no live edits."""
from pathlib import Path
import json,difflib
from visuotactile.compact import sha256
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01')
O=R/'staging/reinit_runtime';O.mkdir(exist_ok=False)
module='''"""Explicit estimator-only evaluation on unchanged learned A/B weights."""
import copy
from .compact import sha256
from .sensor_feedback import validate as validate_sensor
from .sensor_reinitialization import validate_extension,ReinitializingTracker
VERSION='frozen_frontend_sensor_reinitialize_v1'

def configure_frontend(base, config, expected_frontend_sha):
    if set(config)!={'version','frontend_sha256','extension','gate','gate_sha256'} or config['version']!=VERSION:
        raise ValueError('Unknown estimator-only variant')
    if config['frontend_sha256']!=expected_frontend_sha:
        raise ValueError('Estimator-only variant frontend identity mismatch')
    import json
    if sha256(config['gate'])!=config['gate_sha256'] or not json.loads(open(config['gate']).read())['passed']:
        raise ValueError('Estimator gate identity changed or failed')
    extension=validate_extension(config['extension'])
    if not hasattr(base,'frontend_sensor') or not hasattr(base.model,'frontend_geometry'):
        raise ValueError('Estimator-only variant requires a trained geometric frontend')
    sensor=base.frontend_sensor
    if sensor.episode is not None or sensor.next_tick!=0 or sensor.records:
        raise ValueError('Cannot change estimator after control begins')
    if sensor.config.get('estimator_extension') is not None:
        raise ValueError('Estimator already extended')
    original=copy.deepcopy(sensor.config)
    deployed=validate_sensor(dict(original,estimator_extension=extension))
    if {k:v for k,v in deployed.items() if k!='estimator_extension'}!=original:
        raise ValueError('Estimator-only variant changed other sensor bindings')
    sensor.config=deployed;sensor.tracker_factory=ReinitializingTracker
    base.sensor_runtime_variant=copy.deepcopy(config)
    return dict(version=VERSION,trained_sensor_profile=original,deployed_sensor_profile=deployed,
        frontend_sha256=expected_frontend_sha,weights_changed=False,normalization_changed=False,
        action_contract_changed=False,applied_before_first_observation=True)

def install_controller(controller,saved,config):
    if set(config)!=set(saved):raise ValueError('Estimator variant roles differ')
    receipt={}
    for role,model in controller.models.items():
        receipt[role]=[]
        for base in [lane.base for lane in model.lanes]:
            receipt[role].append(configure_frontend(base,config[role],saved[role]['configuration']['base_sha256']))
    return receipt
'''
sources={'visuotactile/sensor_runtime.py':module};original={}
p=Path('visuotactile/queued_rollout.py');s=p.read_text();original[str(p)]=sha256(p)
needle='            render=RenderLanes(env)'
assert s.count(needle)==1
s=s.replace(needle,"""            if plan.get('sensor_runtime_variant') is not None:
                from .sensor_runtime import install_controller as install_sensor_runtime
                sensor_receipt=install_sensor_runtime(controller,saved,plan['sensor_runtime_variant'])
                atomic_json(output/'sensor_runtime_variant.json',sensor_receipt)
                metadata['sensor_runtime_variant']=sensor_receipt
"""+needle)
sources[str(p)]=s
p=Path('visuotactile/native_controller.py');s=p.read_text();original[str(p)]=sha256(p)
needle="                calibration=self.frontend_sensor.calibration,rows=self.frontend_sensor.records,"
assert s.count(needle)==1
s=s.replace(needle,"                deployed_sensor_profile=self.frontend_sensor.config,\n                runtime_variant=getattr(self,'sensor_runtime_variant',None),\n"+needle)
sources[str(p)]=s
for name,s in sources.items():
 target=O/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(s)
(O/'bindings.json').write_text(json.dumps(dict(original_sources=original,staged_sources={name:sha256(O/name) for name in sources},production_changed=False),indent=2))
(O/'changes.patch').write_text(''.join(''.join(difflib.unified_diff(Path(name).read_text().splitlines(True) if Path(name).exists() else [],s.splitlines(True),fromfile='a/'+name,tofile='b/'+name)) for name,s in sources.items()))
print(json.dumps(dict(staged=list(sources),production_changed=False,experiments_dispatched=0)))
