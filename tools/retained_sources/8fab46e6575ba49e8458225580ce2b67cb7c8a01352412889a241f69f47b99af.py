from round2 import *
keep=json.load(open(W/'keep_paths.json'));deleted={json.loads(l)['path'] for l in open(W/'deletions.jsonl')}
# The source-only ledger from round1 remains intact; round2 consumers and deletion actions are added.
c=sqlite3.connect(O/'inventory.sqlite',timeout=60);c.execute('pragma temp_store=MEMORY')
c.execute('create table if not exists cleanup_round2_retained(path text,task text,entry_or_manifest text,field text,primary key(path,task,entry_or_manifest,field))')
for p,uses in keep.items():
 if p in deleted:continue
 for u in uses:c.execute('insert or ignore into cleanup_round2_retained values(?,?,?,?)',(p,u['task'],u['entry'],u['field']))
c.execute('create index if not exists cleanup_round2_retained_path on cleanup_round2_retained(path)')
c.execute("update files set protected=0 where protected=1 and action!='deleted' and path like 'outputs/%' and not exists(select 1 from cleanup_round2_retained r where r.path=files.path)")
c.execute("update files set protected=1 where action!='deleted' and exists(select 1 from cleanup_round2_retained r where r.path=files.path)")
c.execute("update files set reason='round2:compact_case_result_configuration_or_source_retained; historical_inventory_reference_is_not_future_payload_use' where action!='deleted' and protected=0")
c.commit();print('integrity',c.execute('pragma quick_check').fetchone()[0],flush=True)
# Export the original per-file history including both rounds' actions. Current full-project lstat is separate snapshot.sqlite.
with gzip.open(O/'files.csv.gz','wt',newline='') as f:
 cursor=c.execute('select * from files order by path');w=csv.writer(f);w.writerow([d[0] for d in cursor.description]);w.writerows(cursor)
with (W/'deletions.csv').open('w') as f:
 cursor=c.execute('select * from cleanup_round2 order by deleted_at,path');w=csv.writer(f);w.writerow([d[0] for d in cursor.description]);w.writerows(cursor)
c.close()
# Rewrite the positive current-consumer CSV after the two narrowly proven current-run retirement batches.
with (W/'retained_dependencies.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','task','entry_or_manifest','field'])
 for p,uses in sorted(keep.items()):
  if p not in deleted:
   for u in uses:w.writerow([p,u['task'],u['entry'],u['field']])
# Historical conservative holds are explicitly superseded, not silently claimed as unresolved today.
old=O/'blocked_items.csv';hist=O/'blocked_items_round1.csv'
if not hist.exists():hist.write_bytes(old.read_bytes())
with old.open('w') as f:
 w=csv.writer(f);w.writerow(['path','status','specific_pending_dependency','evidence'])
 w.writerow(['outputs/visuotactile/run/'+ACTIVE,'pending_chain_retained','recovery08 own-DP nominal completion159 existing + remaining; paired rear/development/sealed test/noise audit','round2/retained_dependencies.csv; runtime/future_dependencies.csv'])
 w.writerow(['all non-admitted current collection numeric/RNG histories','pending_noise_audit','audit_collection_recovery05.py noise() still reads numeric schedules and RNG endpoints;38 heavy compact captures retired separately','round2/current_nonpool_raw_retirement_proof.json'])
# Correct the display-only668 count in main feature CSV and plan summary.
p=W/'feature_audit.csv'
with p.open() as f:reader=csv.DictReader(f);header=reader.fieldnames;rows=list(reader)
with p.open('w') as f:
 w=csv.DictWriter(f,fieldnames=header);w.writeheader()
 for a in rows:
  if a['path'].endswith('.json'):a['decision']='keep_historical_retirement_receipt';a['reason']='Small JSON tombstone, not a tensor; earlier release excluded.'
  w.writerow(a)
p=W/'plan_summary.json';d=json.load(open(p));d['features']={'retain_actual_tensor':261,'keep_historical_retirement_receipt':407};d['feature_bytes']={'retain_actual_tensor':121935626240,'keep_historical_retirement_receipt':1667072};d['note']='Initial plan only; total actual deletions including later investigated groups are in round2/deletions.csv and final_summary.json';p.write_text(json.dumps(d,indent=2))
print('delivery ledgers prepared',now(),flush=True)
