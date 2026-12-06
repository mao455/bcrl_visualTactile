from round2 import *
review=json.load(open(W/'current_nonpool_raw_review.json'));keep=json.load(open(W/'keep_paths.json'))
# Future08 stage population audited: CUDA noise() reads numeric schedules/RNG receipts;
# complete raw payload SHA was already recorded by the closed CPU integrity() stage.
# DP/nominal/rear read only raw sources in the current data manifests and cached feature shards.
# Exporter/final assembler read bounded JSON/CSV and selected checkpoint metadata, not raw captures.
proof=dict(as_of=now(),retiring_paths=len(review),reader_analysis={
 'tools.tight_paired_learning':'current learning/A,B state_data/data.json raw entries all excluded from this deletion',
 'tools.tight_fresh_backend':'state_data/cache_index and own nominal only; current261 sources excluded',
 'audit_collection_recovery05.py:noise':'inputs() outcomes/assignments + numeric_schedule + RNG start/end; no raw compact capture reads',
 'audit_collection_recovery05.py:integrity':'already completed at collection_integrity_recovery05_actual01; full capture SHA receipts retained; not a future08 stage',
 'export_final_evidence_recovery08.py':'closed_receipt_gate consumes stored integrity/noise receipts; raw HDF5 excluded from allowlist',
 'final_compute_recovery08.py':'owner timing + collection_summary JSON, no raw capture reader'},
 complete_numeric_history_remains=True,current_all_cases_denominators_remain=True,old_exporter_preservation_prose='Historical exporter string saying raw failures remain local is superseded by this authorized cleanup; source not edited')
dump('current_nonpool_raw_retirement_proof.json',proof)
rawsources=set()
for role in 'AB':
 data=json.load(open(AR/'learning'/role/'state_data/data.json'));rawsources.update(str(pathlib.Path(e['path']).resolve()) for e in data['entries'].values())
reg=json.load(open(DIAG/'BACKEND_RECOVERY08_REGISTRATION.json'));bound=json.dumps({k:reg[k] for k in ['preserved_dp','preserved_cache','preserved_receipts_sha256','scientific_configuration_sha256']})
_,opened=processes();openkeys={(x['device'],x['inode']) for x in opened};rows=[]
for a in review:
 p=R/a['path'];result=a['result'];assert str(p.resolve()) not in rawsources
 assert str(p) not in bound and a['path'] not in bound
 assert result.get('success') is not True and result.get('accepted_for_training') is not True
 ep=R/a['episode'];assert (ep/'result.json').exists()
 # Every pending CUDA audit must retain its independent numeric schedule and endpoint/RNG files.
 numeric=ep/'numeric.h5';compressed=ep/'numeric.h5.zst'
 assert numeric.exists() or compressed.exists(),str(ep)
 s=p.lstat();assert s.st_size==a['bytes'] and (s.st_dev,s.st_ino) not in openkeys
 row=dict(path=a['path'],run=ACTIVE,kind='closed_nonadmitted_full_capture',seed=str(result.get('seed','unknown')),outcome='failed_or_incomplete',device=s.st_dev,inode=s.st_ino,nlink_before=s.st_nlink,logical_bytes=s.st_size,allocated_bytes=s.st_blocks*512,freed_allocated_bytes=s.st_blocks*512 if s.st_nlink==1 else 0,deleted_at=now(),reason='closed_nonadmitted_capture_not_in_current_pool_or_future08_readers_numeric_and_results_kept',action='deleted',round='round2')
 p.unlink();rows.append(row)
 with (W/'deletions.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
 keep.pop(a['path'],None)
with (O/'deletions.csv').open('a') as f:
 writer=csv.writer(f)
 for a in rows:writer.writerow([a['path'],'deleted',a['device'],a['inode'],a['nlink_before'],a['logical_bytes'],a['allocated_bytes'],a['freed_allocated_bytes'],'','',a['seed'],'round2:'+a['reason']])
c=sqlite3.connect(O/'inventory.sqlite',timeout=60)
for a in rows:
 c.execute('insert into cleanup_round2 values(?,?,?,?,?,?,?,?,?,?,?,?,?)',tuple(a[k] for k in ['path','deleted_at','reason','device','inode','nlink_before','logical_bytes','allocated_bytes','freed_allocated_bytes','run','kind','seed','outcome']))
 c.execute("update files set action='deleted',protected=0,reason=? where path=?",('round2:'+a['reason'],a['path']))
c.commit();c.close();dump('keep_paths.json',keep)
dump('current_nonpool_raw_retirement_result.json',dict(as_of=now(),paths=len(rows),freed_allocated_bytes=sum(a['freed_allocated_bytes'] for a in rows),proof='current_nonpool_raw_retirement_proof.json',all_current261_raw_and_features_untouched=True))
print(json.dumps(json.load(open(W/'current_nonpool_raw_retirement_result.json'))))
