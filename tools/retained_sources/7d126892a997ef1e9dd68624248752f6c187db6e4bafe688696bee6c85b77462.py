import json, math, statistics
from pathlib import Path
from datetime import datetime,timezone
root=Path('outputs/visuotactile/run/tight_dagger_matched_20261112_01');out=Path('outputs/visuotactile/run/tight_performance_20261112_01/baseline.json');cutoff=1794471527.445513
j=lambda p:json.loads(p.read_text());session=j(root/'session.json');raw=[];malformed=0
for line in (root/'resources/shared.jsonl').read_text().splitlines():
 try:r=json.loads(line)
 except json.JSONDecodeError:malformed+=1;continue
 if r['utc_epoch']<=cutoff:raw.append(r)
raw.sort(key=lambda r:r['utc_epoch'])
def stats(start,end):
 rows=[r for r in raw if start<=r['utc_epoch']<=end];segments=[]
 for a,b in zip(raw,raw[1:]):
  lo=max(start,a['utc_epoch']);hi=min(end,b['utc_epoch'])
  if hi>lo:segments.append((hi-lo,a))
 cover=sum(w for w,_ in segments)
 return dict(interval_start_utc=datetime.fromtimestamp(start,timezone.utc).isoformat(),interval_end_utc=datetime.fromtimestamp(end,timezone.utc).isoformat(),interval_wall_s=end-start,samples=len(rows),covered_s=cover,whole_gpu_time_weighted_mean_percent=sum(w*r['gpu_util_percent'] for w,r in segments)/cover if cover else None,sampled_gpu_peak_percent=max([r['gpu_util_percent'] for r in rows],default=None),stored_rolling60_peak_percent=max([r['rolling_60s_percent'] for r in rows if r.get('rolling_60s_percent') is not None],default=None),min_gpu_free_mib=min([r['gpu_free_mib'] for r in rows],default=None),max_gpu_used_mib=max([r['gpu_used_mib'] for r in rows],default=None),min_ram_available_gib=min([r['ram_available_bytes']/2**30 for r in rows],default=None),max_internal_sample_gap_s=max([b['utc_epoch']-a['utc_epoch'] for a,b in zip(rows,rows[1:])],default=None),samples_pause_reasons=sum(bool(r.get('pause_reasons')) for r in rows),samples_nonzero_pacing=sum(bool(r.get('pacing_ratio')) for r in rows),samples_external_gpu_tag=sum(bool(r.get('external_gpu_processes')) for r in rows))
stages=[]
for p in sorted((root/'stages').glob('*_allocation.json'),key=lambda p:j(p)['created']):
 key=p.stem.removesuffix('_allocation');allocation=j(p);receipt=root/'stages'/f'{key}.json';r=j(receipt) if receipt.exists() else None
 if allocation['created']>cutoff:continue
 completed=r is not None and r['utc']<=cutoff
 end=r['utc'] if completed else cutoff
 stages.append(dict(name=key,status_at_cutoff='COMPLETE' if completed else 'RUNNING',owner_wall_s=end-allocation['created'],receipt=str(receipt) if completed else None,resources=stats(allocation['created'],end)))
collections={}
for g in ('QG01','G01'):
 rows=j(root/f'round_01/{g}/collection_results.json');results=[x['result'] for x in rows];legal=[r for r in results if r.get('legal')]
 sums={k:sum(r.get('wall_profile',{}).get(k,0) for r in legal) for k in ('expert_inference_s','environment_step_render_s','numeric_write_s','compact_append_s','finalize_verify_s')}
 # The result schema stores a synchronized controller wall distribution.
 student=0
 for r in legal:
  v=r.get('native_inference',{}).get('summary',{}).get('combined_controller',{})
  for k,x in v.items():
   if isinstance(x,dict) and 'mean' in x:student+=x['mean']*x.get('count',r['steps']);break
 accepted=sum(bool(r.get('dagger',{}).get('expert_takeover_success') and r.get('dagger',{}).get('expert_valid_ticks',0)>0) for r in legal)
 collections[g]=dict(attempts=len(results),legal=len(legal),expert_recovery_accepted=accepted,student_autonomous_success=sum(bool(r.get('dagger',{}).get('student_autonomous_success')) for r in legal),control_ticks=sum(r.get('steps',0) for r in legal),synchronous_call_wall_profile_s=sums,limitations='Expert recovery success is not autonomous policy success. Timers exclude resource waits; numerical write includes host conversion; compact includes encoding/I/O; full initialization not covered.')
phase0={}
for g in ('QG01','G01'):
 p=root/f'phase0/{g}/backend/{g}/training/summary.json'
 if p.exists():phase0[g]=j(p)
start=session.get('started',session.get('start_utc_epoch',1794453760.7487526))
if not isinstance(start,(int,float)):start=1794453760.7487526
r=dict(version='cpu_performance_baseline_v1',run=str(root),source_head='78dc92f3429bf3efc16f6ab4e919a009df703be5',cutoff_epoch=cutoff,cutoff_utc=datetime.fromtimestamp(cutoff,timezone.utc).isoformat(),gpu_model='NVIDIA GeForce RTX 4090 D',scope='Frozen read-only baseline snapshot; no GPU/Kit launched, no complete corrected round1 student evaluation available at cutoff.',resources=stats(start,cutoff),malformed_monitor_rows=malformed,stage_timing_scope='Allocation.created to successful stage receipt.utc, includes launch/load/save/reap; incomplete frontend is elapsed only.',stages=stages,collections=collections,cpu_baseline=dict(allowed_cpus=[22,23],physical_cores_distinct=True,nice=19,OMP_NUM_THREADS=2,MKL_NUM_THREADS=2,OPENBLAS_NUM_THREADS=2,owner_threads=4,frontend_threads=10,monitor_threads=1),phase0_training_scope='Rear-only scale adaptation, frontend0, not a complete DAgger round',phase0_training=phase0,telemetry_caveats=['Whole-card, not per-process utilization. Stored rolling60 values at stage boundary may include previous stage.','1762 samples external tags include our phase0 backend PIDs1999697 and2006994: worker ledger proves ownership; exact --root ownership matching omits nested backend/group root. Do not infer outside contention from this tag.','Initial monitor coverage begins about3.21s after owner start.'],training_snapshot=dict(group='QG01',update1327=1327,target_updates=1355,anchor_epochs=5.87859071087423,updates_per_hour=676.516598,resource_wait_s=41.900350,logged_first1336_update_mean_s=4.896821150,logged_last100_update_mean_s=4.981425252,logged_first1336_geometry_mean_s=0.0183450385,geometry_over_update_wall_ratio=0.0183450385/4.896821150,scope='progress.json and first1336 logged updates read once, slightly different snapshot instants; geometry timer is a subspan, not end-to-end cost attribution.'),pending_stages_at_cutoff=['A final selected DP prediction-cache generation','A round1 rear training','B round1 DP/cache/rear','A/B round1 autonomous10 evaluation'])
out.write_text(json.dumps(r,indent=2)+'\n');print(out);print(json.dumps(r['resources']))
