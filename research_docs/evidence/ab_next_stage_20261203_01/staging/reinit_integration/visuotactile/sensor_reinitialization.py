"""Offline candidate: reacquire long-lost CAD poses from current sensor points."""
import time
import numpy as np
from visuotactile.sensor_pose import RGBDTracker
from visuotactile.sensor_expert_bridge import matrix_pose

class ReinitializingTracker(RGBDTracker):
    def __init__(self,calibration):
        super().__init__(calibration);self.last_attempt=-100000;self.reinitializations=[]
    def update(self,images,valid,poses,geometry,tick):
        start=time.perf_counter();obj,hole,quality=super().update(images,valid,poses,geometry,tick)
        if quality['lost'] and quality['stale_ticks']>=5 and tick-self.last_attempt>=12 and quality['red_points']>=40:
            self.last_attempt=tick
            red,_,_=self.clouds(images,valid,poses)
            candidate,score,p90=self.initialize_object(red)
            accepted=bool(np.isfinite(candidate).all() and np.sqrt(score)<.004 and p90<.006)
            self.reinitializations.append(dict(tick=tick,accepted=accepted,surface_rmse_m=float(np.sqrt(score)),surface_p90_m=p90))
            if accepted:
                self.object=candidate;self.last_valid_tick=tick;obj=matrix_pose(candidate)
                quality.update(lost=False,stale_ticks=0,surface_rmse_m=float(np.sqrt(score)),surface_p90_m=p90,reinitialized=True)
        quality['fit_s']=time.perf_counter()-start
        return obj,hole,quality


def validate_extension(value):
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
