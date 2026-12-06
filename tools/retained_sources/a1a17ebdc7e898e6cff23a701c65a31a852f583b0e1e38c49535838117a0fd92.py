"""Additional completed-study summaries, never launches scientific work."""
from pathlib import Path
import collections,json,time
import numpy as np
from visuotactile.vitac_data import read_json
from visuotactile.vitac_report import collect,write_csv
from visuotactile.training_resources import atomic_json
root=Path(__file__).resolve().parent
assert read_json(root/'pipeline_complete.json')['final32_attempts_exhausted']
rows,summary=collect(root)
index={(x['family'],x['role']):x for x in rows}
commands=[];timings=collections.defaultdict(lambda:collections.defaultdict(list));divergences=[]
def first(a,threshold):
 x=np.flatnonzero(a>threshold);return int(x[0]) if len(x) else None
for row in rows:
 if not(row['software_complete'] and row['legal']):continue
 p=Path(row['result_path']).parent;r=read_json(p/'result.json');a=np.load(p/'trace.npz')
 item=dict(family=row['family'],role=row['role'],steps=row['steps'])
 for name,delta in [('projection',a['command']-a['nominal']),('application',a['target']-a['command']),('substep_target',a['actuator_targets']-a['target'][:,None]),('q_reached_vs_applied',a['joint']-a['target'])]:
  for part,s in [('arm',slice(0,7)),('hand',slice(7,29))]:
   v=np.abs(delta[...,s]);item.update({name+'_'+part+'_mae_rad':float(v.mean()),name+'_'+part+'_p95_rad':float(np.quantile(v,.95)),name+'_'+part+'_max_rad':float(v.max())})
 commands.append(item)
 if row['role']!='B':
  step=np.load(p/'execution_steps.npz');queries=read_json(p/'sensor_query_timestamps.json')['queries']
  for name,data in [('query_wall_s',[q['query_wall_s'] for q in queries]),('role_control_wall_s',step['control_wall_s']),('shared_controller_two_substeps_wall_s',step['end_to_end_wall_s'])]:timings[row['role']][name].extend(np.asarray(data).tolist())
for family in sorted(set(x['family'] for x in rows)):
 a,b=[index[(family,role)] for role in ('latest60','author10')]
 if not all(x['software_complete'] and x['legal'] for x in (a,b)):continue
 x,y=[np.load(Path(z['result_path']).with_name('trace.npz')) for z in (a,b)];n=min(len(x['joint']),len(y['joint']))
 out=dict(family=family,common_prefix_ticks=n,scope='Independent closed loops after identical observable reset; differences are descriptive, not expert error or isolated causal effects.')
 for key,threshold in [('nominal',1e-5),('command',1e-5),('target',1e-5),('joint',1e-4)]:
  delta=np.max(np.abs(x[key][:n]-y[key][:n]),axis=-1);out[key+'_first_difference_tick']=first(delta,threshold);out[key+'_first_tick_max_rad']=float(delta[0]);out[key+'_threshold_rad']=threshold
 bases=[np.asarray(read_json(Path(z['result_path']).with_name('initial_observable.json'))['base_pose_w'])[0,:3] for z in (a,b)]
 delta=np.linalg.norm((x['object'][:n,:3]-bases[0])-(y['object'][:n,:3]-bases[1]),axis=-1);out['object_first_difference_gt1mm_tick']=first(delta,.001)
 divergences.append(out)
pooled={role:{name:dict(count=len(v),p50_s=float(np.median(v)),p95_s=float(np.quantile(v,.95)),max_s=float(np.max(v))) for name,v in fields.items()} for role,fields in timings.items()}
atomic_json(root/'pooled_execution_timing.json',dict(pooled=pooled,scope='All actual legal final V transitions, pooled ticks/queries. Shared controller-through-two-substeps includes any other concurrently active role; startup, waiting, rendering/serialization outside the measured scope can further reduce episode throughput.'))
write_csv(root/'command_chain_by_case.csv',commands);write_csv(root/'paired_closed_loop_divergences.csv',divergences)
atomic_json(root/'failure_stage_census.json',dict(roles={role:dict(legal=sum(x['software_complete'] and bool(x['legal']) for x in rows if x['role']==role),failed_before_held12=[x['family'] for x in rows if x['role']==role and x['software_complete'] and x['legal'] and not x['held12']],held_but_never_near60=[x['family'] for x in rows if x['role']==role and x.get('held12') and not x['held_near_hole60']],near60_but_never_native15=[x['family'] for x in rows if x['role']==role and x.get('held_near_hole60') and not x['first_native15mm_gate']],native15_but_no_subgoal=[x['family'] for x in rows if x['role']==role and x.get('first_native15mm_gate') and not x['native_cumulative10_first_subgoal']],subgoal_but_no_strict=[x['family'] for x in rows if x['role']==role and x.get('native_cumulative10_first_subgoal') and not x['strict_success']]) for role in summary['policies']},scope='First unavailable diagnostic stage among legal episodes, descriptive. Native15mm is reported independently and the five stages must not be treated as a mathematically nested funnel.'))
print(json.dumps(pooled,indent=2))
