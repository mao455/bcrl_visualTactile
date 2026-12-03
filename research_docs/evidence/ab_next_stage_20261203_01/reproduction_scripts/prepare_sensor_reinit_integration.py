"""Stage a new optional estimator; do not edit active training/evaluation sources."""
from pathlib import Path
import json,difflib
from visuotactile.compact import sha256
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');OUT=R/'staging/reinit_integration';OUT.mkdir(exist_ok=False)
changes={};bindings={}
p=Path('visuotactile/sensor_feedback.py');s=p.read_text();bindings[str(p)]=sha256(p)
s=s.replace('    validate(result)\n    return result',"    if registration.get('estimator_extension') is not None:\n        result['estimator_extension']=registration['estimator_extension']\n    validate(result)\n    return result",1)
s=s.replace('    return copy.deepcopy(value)\n',"    if value.get('estimator_extension') is not None:\n        from .sensor_reinitialization import validate_extension\n        validate_extension(value['estimator_extension'])\n    return copy.deepcopy(value)\n",1)
s=s.replace('        self.episode=None;self.next_tick=0;self.records=[]',"        from .sensor_pose import RGBDTracker\n        self.tracker_factory=RGBDTracker\n        if config.get('estimator_extension') is not None:\n            from .sensor_reinitialization import ReinitializingTracker\n            self.tracker_factory=ReinitializingTracker\n        self.episode=None;self.next_tick=0;self.records=[]",1)
s=s.replace('self.bridge=ActorBridge(self.calibration);self.tracker=RGBDTracker(self.calibration)','self.bridge=ActorBridge(self.calibration);self.tracker=self.tracker_factory(self.calibration)')
changes[str(p)]=s
# Cache-source SHA binds the exact candidate module body (no dynamic file import at deployment).
module=(R/'staging/sensor_reinitialize_candidate.py').read_text()
module+='''\n\ndef validate_extension(value):
    from .compact import sha256
    from pathlib import Path
    expected=dict(version='current_sensor_lost5_reinitialize12_v1',stale_trigger=5,
        minimum_interval=12,minimum_red_points=40,maximum_rmse_m=.004,maximum_p90_m=.006)
    if any(value.get(k)!=v for k,v in expected.items()) or set(value)!=set(expected)|{'source','source_sha256'}:
        raise ValueError('Unknown sensor reinitialization profile')
    # The registered candidate source contains exactly this tracker class. Runtime
    # validation binds its class body separately from the installation helpers.
    import inspect,hashlib
    registered=Path(value['source'])
    if sha256(registered)!=value['source_sha256']:
        raise ValueError('Registered estimator source changed')
    if inspect.getsource(ReinitializingTracker) not in registered.read_text():
        raise ValueError('Runtime tracker differs from registered candidate')
    return dict(value)
'''
changes['visuotactile/sensor_reinitialization.py']=module
for name,source in changes.items():
 dest=OUT/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(source)
patch=''.join(''.join(difflib.unified_diff(Path(name).read_text().splitlines(True) if Path(name).exists() else [],source.splitlines(True),fromfile='a/'+name,tofile='b/'+name)) for name,source in changes.items())
(OUT/'changes.patch').write_text(patch)
(OUT/'bindings.json').write_text(json.dumps(dict(original_sources=bindings,staged_sources={k:sha256(OUT/k) for k in changes},production_changed=False),indent=2))
print(json.dumps(dict(staged=list(changes),production_changed=False)))
