"""Stage matched H/K offline anchor batching; active owners remain unchanged."""
from pathlib import Path
import json,difflib
from visuotactile.compact import sha256
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01');O=R/'staging/matched_offline';O.mkdir(exist_ok=False)
sources={};bindings={}
p=Path('visuotactile/offline_planning.py');s=p.read_text();bindings[str(p)]=sha256(p)
s=s.replace('def validate_profile(value):', '''def matched_profile(max_anchors, horizon, planning_stride):
    original=profile(max_anchors)
    if type(horizon) is not int or horizon not in (12,24) or type(planning_stride) is not int or planning_stride not in (3,6,12):
        raise ValueError('Explicit H12/H24 and K3/K6/K12 required')
    return dict(original,version='offline_matched_anchor_batch_v2',
        planning_interval_ticks=planning_stride,noise_draw_shape=[1,horizon,29])


def validate_profile(value):''')
s=s.replace("    if not isinstance(value, dict) or value != profile(value.get('max_anchors')):\n", "    if isinstance(value,dict) and value.get('version')=='offline_matched_anchor_batch_v2':\n        expected=matched_profile(value.get('max_anchors'),value.get('noise_draw_shape',[None,None])[1],value.get('planning_interval_ticks'))\n    else:expected=profile(value.get('max_anchors')) if isinstance(value,dict) else None\n    if not isinstance(value, dict) or value != expected:\n")
s=s.replace('def contiguous_blocks(ticks, max_anchors):','def contiguous_blocks(ticks, max_anchors, planning_interval=COMMIT):')
s=s.replace('    profile(max_anchors)\n',"    profile(max_anchors)\n    if type(planning_interval) is not int or planning_interval not in (3,6,12):\n        raise ValueError('Unsupported planning interval')\n",1)
s=s.replace('t % COMMIT','t % planning_interval').replace('ticks[index-1] + COMMIT','ticks[index-1] + planning_interval')
s=s.replace("    if (model.horizon != 24 or model.training", "    horizon=config['noise_draw_shape'][1];stride=config['planning_interval_ticks']\n    if (model.horizon != horizon or model.training")
s=s.replace('Eval-only H24 model','Eval-only matched-horizon model').replace("blocks = contiguous_blocks(ticks, config['max_anchors'])","blocks = contiguous_blocks(ticks, config['max_anchors'],stride)")
s=s.replace('cursor += COMMIT','cursor += stride').replace('cursor = ticks[hi-1] + COMMIT','cursor = ticks[hi-1] + stride')
sources[str(p)]=s
p=Path('visuotactile/native_data.py');s=p.read_text();bindings[str(p)]=sha256(p)
a="""        if stride != 12:
            raise ValueError('Offline anchor batching supports K12 only; use serial matched-cadence cache')
        if (transfer_mode!='episode' or scheduler_index_mode!='host' or base.group!='I-HistoryDP'
                or base.modality!='G00' or base.horizon!=24 or base.contract.get('visual_stride')!=1):
            raise ValueError('Offline cache planning requires explicit episode/host H24 G00 every-tick history')"""
b="""        if offline_planning_profile['planning_interval_ticks']!=stride or offline_planning_profile['noise_draw_shape']!=[1,horizon,29]:
            raise ValueError('Offline episode/host anchor profile H/K mismatch; historical profile supports H24/K12 only')
        if (transfer_mode!='episode' or scheduler_index_mode!='host' or base.group!='I-HistoryDP'
                or base.modality!='G00' or base.contract.get('visual_stride')!=1):
            raise ValueError('Offline cache planning requires explicit episode/host G00 every-tick history')"""
assert s.count(a)==1;s=s.replace(a,b);sources[str(p)]=s
for name,s in sources.items():
 target=O/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(s)
(O/'bindings.json').write_text(json.dumps(dict(original_sources=bindings,staged_sources={name:sha256(O/name) for name in sources},production_changed=False),indent=2))
(O/'changes.patch').write_text(''.join(''.join(difflib.unified_diff(Path(name).read_text().splitlines(True),s.splitlines(True),fromfile='a/'+name,tofile='b/'+name)) for name,s in sources.items()))
print(json.dumps(dict(staged=list(sources),production_changed=False)))
