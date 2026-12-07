"""Immutable one-round merged pool, common to reached and command supervision."""
import copy,json
from .dual_data import Pool,path,sha256,atomic_json,ROOT


def supplement_config(method,selection,manifest,*,epochs=8,backend_epochs=60):
    from .dual_training import load_config
    c=copy.deepcopy(load_config(selection['config']));original_stats=json.loads(path(c['statistics']).read_text())
    stats=path(manifest).parent/(method+'_statistics.json')
    value=dict(original_stats,manifest_sha256=sha256(manifest),source='frozen base-train statistics; no refitting on added/development data')
    atomic_json(stats,value)
    c.update(manifest=str(path(manifest).relative_to(ROOT)),statistics=str(stats.relative_to(ROOT)),output='outputs/'+method+'_dagger01',
        epochs=epochs,backend_epochs=backend_epochs,milestones=[epochs],backend_milestones=[10,30,backend_epochs],
        warm_start=dict(frontend=selection['frontend'],frontend_sha256=selection['frontend_sha256'],
                        backend=selection['backend'],backend_sha256=selection['backend_sha256'],config=selection['config'],
                        optimizer='reset for both methods; same AdamW and LR',ema='start selected EMA; preserve prior EMA update age'))
    file=path('outputs/matched_ab_20261207')/(method+'_dagger01_config.json');atomic_json(file,c)
    return str(file.relative_to(ROOT))
