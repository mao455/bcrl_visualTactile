import sqlite3,pathlib,json,collections,csv
R=pathlib.Path('/home/CNS2025331827/docs/bc+rl_RSS');O=R/'outputs/maintenance_20261123';ACTIVE='tight_paired_dagger_20261122_01'
c=sqlite3.connect(O/'inventory.sqlite');c.execute('pragma case_sensitive_like=ON')
# Historical sweep inventories are descriptions, not dependencies of DP/nominal/rear/eval.
# Protect every live file and every model/feature/normalizer until a separate proof permits removal.
c.execute("update files set protected=0,reason='needs_individual_use_reference_audit'")
for prefix in ['outputs/visuotactile/run/'+ACTIVE,'outputs/diagnostics/'+ACTIVE,'outputs/visuotactile/data','assets','pretrained_assembly','pretrained_policy']:
 c.execute("update files set protected=1,reason='active_tree_or_original_data_asset' where path>=? and path<?",(prefix+'/',prefix+'0'))
c.execute("update files set protected=1,reason='model_feature_rng_or_normalizer_requires_individual_proof' where kind in ('frozen_visual_features','normalization','encoder_or_expert','checkpoint_or_tensor_unchecked','derived_tensor','rng_state')")
c.execute("update files set protected=1,reason='source_tree_not_changed_during_training' where path not like 'outputs/%'")
# Real training and future evaluation dependencies: data/cache/continuation/config/session manifests.
seen=set();q=collections.deque()
for (p,) in c.execute("select path from files where path like ? and path like '%.json'",('outputs/visuotactile/run/'+ACTIVE+'/%',)):
 n=pathlib.Path(p).name
 if n in ('data.json','cache_index.json','continuation.json','configuration.json','session.json','registration.json','frozen_visual_io.json','frozen_visual_hotset.json','selected.json','deployment.json','active_training_expansion.json','training_expansion_registry.json') or 'pair' in n:q.append(p)
files={p for (p,) in c.execute('select path from files')}
while q:
 p=q.popleft()
 if p in seen:continue
 seen.add(p)
 for t,field in c.execute('select target,field from refs where referrer=?',(p,)).fetchall():
  if t in files:
   c.execute("update files set protected=1,reason='direct_actual_training_or_evaluation_manifest_reference' where path=?",(t,))
   if t.endswith('.json') and ('data' in t or 'config' in t or 'continuation' in t or 'cache' in t):q.append(t)
  elif pathlib.Path(t).name in ('state_data','perception','nominal'):
   c.execute("update files set protected=1,reason='actual_training_state_or_feature_directory' where path>=? and path<?",(t+'/',t+'0'))
c.commit()
with (O/'runtime/protected_paths.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','device','inode','logical_bytes','reason']);w.writerows(c.execute('select path,device,inode,logical_bytes,reason from files where protected=1'))
summary=dict(parsed_manifest_nodes=len(seen),protected_paths=c.execute('select count(*) from files where protected=1').fetchone()[0],cold_media=c.execute("select count(*),sum(logical_bytes) from files where protected=0 and kind='exported_media' and path like 'outputs/visuotactile/run/%'").fetchone(),previous_conservative_sweep='references.json retains overbroad audit graph; descriptive historical inventory edges are excluded from runtime dependency claims')
(O/'runtime/dependency_scope.json').write_text(json.dumps(summary,indent=2));print(summary);c.close()
