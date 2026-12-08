"""Audit the original pool and freeze only qualified historical B corrections.

No collection; no source mutation. Cleanup is a separate explicit operation.
"""
import copy,json,time
from pathlib import Path
import h5py,torch
from visuotactile.dual_data import Pool,path,sha256,atomic_json,ROOT
from visuotactile.dual_temporal import overlap_weights,action_windows
from visuotactile.dual_dagger_collection import record_from_capture,training_fingerprint
from tools.tight_ab_oracle_check import probe

OUT=path('outputs/matched_a1a2b_20261208')
DEST=path('data/dagger_shared01/qualified_b_v2')

def audit():
    torch.set_num_threads(2)
    base=Pool();entries=copy.deepcopy(base.manifest['entries']);records=dict(base.records);splits=copy.deepcopy(base.manifest['splits'])
    base_rows=[];hashed={};groups={s:{k:[] for k in ('all','contact','no_contact')} for s in splits}
    for split in splits:
        for i in base.ids(split):
            tr=base.trajectory(i);d=tr.data;e=tr.entry
            if str(tr.source) not in hashed:hashed[str(tr.source)]=sha256(tr.source)
            assert hashed[str(tr.source)]==e['source_sha256'],i
            with h5py.File(tr.source,'r') as f:
                ep=f['episodes'][e['episode']]
                z=torch.from_numpy(ep['transition/diagnostics_after/joint_position_rad'][:]).float()
                assert torch.equal(z[d['supervision_mask']],d['q_reached'][d['supervision_mask']]),('supervised after-transition z',i)
                masked_z_difference=int(((z-d['q_reached']).abs().amax(-1)>0).logical_and(~d['supervision_mask']).sum())
                pd=torch.from_numpy(ep['transition/actuator_substep_target_rad'][:]).float()
                assert torch.equal(pd,d['u'][:,None].expand_as(pd)),('PD',i)
                request=torch.from_numpy(ep['transition/position_requested_rad'][:]).float() if 'position_requested_rad' in ep['transition'] else d['u']
                assert torch.equal(d['robot'][1:,116:145],request[:-1]),('issued history',i)
                assert torch.equal(d['robot'][1:,145:174],d['u'][:-1]),('applied history',i)
                next_error=float((z[:-1]-d['q'][1:]).abs().max())
            anchors,w,_=overlap_weights(d,12);_,valid,ix=action_windows(d,anchors,12)
            coefficients=torch.zeros(len(tr));coefficients.scatter_add_(0,ix[valid],w[valid])
            torch.testing.assert_close(coefficients,d['supervision_mask'].float(),atol=3e-7,rtol=0)
            contact=(d['force'].reshape(len(tr),5,3).norm(dim=-1)>.1).any(-1)
            for name,mask in [('all',d['supervision_mask']),('contact',d['supervision_mask']&contact),('no_contact',d['supervision_mask']&~contact)]:
                groups[split][name].append(dict(tr.record,supervision_mask=mask))
            base_rows.append(dict(identity=i,split=split,path=str(tr.source.relative_to(ROOT)),sha256=hashed[str(tr.source)],history_ticks=len(tr),supervised_ticks=int(d['supervision_mask'].sum()),family=e['family'],after_equals_next_q_max_rad=next_error,masked_prefix_placeholder_z_rows=masked_z_difference,source_coefficient_max_error=float((coefficients-d['supervision_mask'].float()).abs().max())))
    assert sum(r['history_ticks'] for r in base_rows if r['split']=='train')==41886
    assert sum(r['supervised_ticks'] for r in base_rows if r['split']=='train')==26165
    assert len({r['family'] for r in base_rows if r['split']=='train'})==68
    atomic_json(OUT/'base_data_audit.json',dict(utc=time.time(),manifest_sha256=sha256(base.manifest_path),rows=base_rows,oracle={s:{k:probe(v) for k,v in g.items()} for s,g in groups.items()},backend_weighting='one complete trajectory per update; arm/hand equal, valid ticks normalized within that trajectory; not global source-action weighting'))
    root=path('outputs/matched_ab_20261207/dagger01');plan=json.loads((root/'plan.json').read_text());audited=[];seen={};provenance={}
    train_families={e['family'] for e in base.manifest['entries'].values() if e['split']=='train'}
    for method in ('visual_history_a','visual_history_b'):
        result=json.loads((root/method/'result.json').read_text());assert result['software_complete'] and len(result['rows'])==8
        parent=plan['methods'][method]
        for field in ('frontend','backend'):
            assert sha256(parent[field])==parent[field+'_sha256']
        for row in result['rows']:
            source=path(row['source']);digest=sha256(source)
            assert digest==row['source_sha256'];assert row['family'] in train_families
            assert row['software_complete'] and row['method']==method
            with h5py.File(source,'r') as f:
                assert set(f['episodes'])=={row['identity']},'Mixed source container must be quarantined'
                meta=json.loads(f.attrs['metadata_json'])
                capture_provenance={k:v for k,v in meta.items() if any(word in k.lower() for word in ('policy','student','checkpoint','dagger'))}
            record,_=record_from_capture(source,row['identity'])
            accepted=bool(row.get('accepted_for_training'))
            if accepted:assert row['legal'] and row['strict_success'] and record['supervision_mask'].any()
            item=dict(identity=row['identity'],method=method,family=row['family'],path=str(source.relative_to(ROOT)),sha256=digest,size=source.stat().st_size,nlink=source.stat().st_nlink,
                student=parent,capture_provenance=capture_provenance,actual_executor='student prefix / recorded expert takeover; trace and PD targets verified',history_runtime='proposal_history_v1; numeric issued/executed history reconstructed from receipts',accepted_previously=accepted,supervised_ticks=int(record['supervision_mask'].sum()),decision='exclude_A0_new_capture' if method=='visual_history_a' else ('retain_B_correction' if accepted else 'retain_B_unaccepted_opportunity'))
            if method=='visual_history_b' and accepted:
                fp=training_fingerprint(source,row['identity'],record);item['training_sha256']=fp
                if fp in seen:item['decision']='retain_duplicate_B_raw';item['canonical']=seen[fp]
                else:
                    i=row['identity'];seen[fp]=i;records[i]=record;splits['train'].append(i)
                    entries[i]=dict(path=str(source.relative_to(ROOT)),episode=i,family=row['family'],source_sha256=digest,split='train',length=len(record['time']),trajectory_kind='expert_takeover_v1',method=method,round_index=1,supervision_mask=record['supervision_mask'].tolist(),control_segment=record['control_segment'].tolist(),training_sha256=fp,history_runtime=item['history_runtime'])
                    provenance[i]=dict(source_method=method,student=parent,source_sha256=digest,history_runtime=item['history_runtime'])
            audited.append(item)
    DEST.mkdir(parents=True,exist_ok=True)
    target=DEST/'observations.pt';manifest=DEST/'manifest.json'
    if not target.exists():torch.save(records,target)
    value=dict(base.manifest,observations=str(target.relative_to(ROOT)),observations_sha256=sha256(target),entries=entries,splits=splits,original_manifest=str(base.manifest_path.relative_to(ROOT)),original_manifest_sha256=sha256(base.manifest_path),shared_methods=['visual_history_a1','visual_history_a2','visual_history_b'],shared_round_index=1,dagger_provenance=provenance,source_description='shared historical B correction pool; no fresh A1/A2/B collection',development_data_admitted=False)
    if manifest.exists():assert json.loads(manifest.read_text())==value
    else:atomic_json(manifest,value)
    clean=Pool(manifest)
    for i in base.records:
        for k,v in base.records[i].items():
            if isinstance(v,torch.Tensor):assert torch.equal(v,clean.records[i][k]),(i,k)
    for i in clean.ids('train')+clean.ids('validation'):clean.trajectory(i)
    result=dict(utc=time.time(),base_manifest_sha256=sha256(base.manifest_path),qualified_manifest=str(manifest.relative_to(ROOT)),qualified_manifest_sha256=sha256(manifest),rows=audited,base_train_histories=125,train_histories=len(splits['train']),validation_histories=len(splits['validation']),added_histories=len(provenance),added_valid_ticks=sum(int(records[i]['supervision_mask'].sum()) for i in provenance),all_valid_ticks=sum(int(records[i]['supervision_mask'].sum()) for i in splits['train']),registered_opportunities=16,new_collection=0,baseline_records_exactly_preserved=True)
    atomic_json(OUT/'historical_pool_audit.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)

if __name__=='__main__':audit()
