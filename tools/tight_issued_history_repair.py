"""Resume the existing experiment after an execution-history correction.

Reuses the singleton matched owner. Never collects data, changes a parent binding,
restarts completed training, or overwrites legacy evaluations.
"""
import json
from visuotactile.dual_data import path,sha256,atomic_json,Pool
from visuotactile.dual_training import load_config
from visuotactile.dual_runtime import CONTROLLER_RUNTIME,EVALUATION_DIRECTORY
from tools.tight_ab_selection import paired,verified_result

METHODS=('visual_history_a','visual_history_b')
OUT=path('outputs/matched_ab_20261207')


def register():
    gate_file=OUT/'selection.json';gate=json.loads(gate_file.read_text())
    supplements={m:str((OUT/(m+'_dagger01_config.json')).relative_to(path('.'))) for m in METHODS}
    for method in METHODS:
        parent=gate['methods'][method]
        for key in ('frontend','backend','evaluation'):
            if sha256(parent[key])!=parent[key+'_sha256']:
                raise ValueError('Immutable DAgger parent evidence changed')
        capture=OUT/'dagger01'/method/'result.json'
        if not capture.exists():raise ValueError('Repair requires the already completed single shared collection')
        c=load_config(supplements[method])
        if not (path(c['output'])/'frontend.pt').exists():raise ValueError('Existing supplement frontend required')
    manifests={load_config(f)['manifest'] for f in supplements.values()}
    if len(manifests)!=1:raise ValueError('A/B must retain the same shared dataset')
    manifest=manifests.pop()
    value=dict(controller_runtime=CONTROLLER_RUNTIME,evaluation_directory=EVALUATION_DIRECTORY,
        parent_selection_sha256=sha256(gate_file),collection_plan_sha256=sha256(OUT/'dagger01/plan.json'),
        manifest=manifest,manifest_sha256=sha256(manifest),
        configs={f:sha256(f) for f in [*(f'configs/{m}.json' for m in METHODS),*supplements.values()]},
        priority=['A base backend60','B base backend60','B base frontend60'],
        stages=[10,30,60],no_new_collection=True,no_retraining_completed_updates=True,
        comparison='All new comparisons share issued_receipt_history_v2; legacy outcomes retained separately',
        dagger_parent_rule='Actual acquisition and supplement parents remain frozen in selection.json; corrected selection never rebinds them',
        sealed_test_opened=False)
    file=OUT/'issued_history_repair_plan.json'
    if file.exists() and json.loads(file.read_text())!=value:raise ValueError('Repair registration changed')
    atomic_json(file,value)
    return gate,supplements,value


def execute_repair(owner):
    gate,supplements,registration=register()
    owner.update(state='repair_registered',controller_runtime=CONTROLLER_RUNTIME,task=None,child_pid=None,error=None)
    def evaluate(config,stage,epoch):
        return owner.evaluate(config,stage,epoch,evaluation_root=EVALUATION_DIRECTORY)
    # Fixed final weights first; all stages use the same already-opened cases.
    for method in METHODS:evaluate(f'configs/{method}.json','backend',60)
    evaluate('configs/visual_history_b.json','frontend',60)
    for method in METHODS:
        for epoch in (10,30):evaluate(f'configs/{method}.json','backend',epoch)
    selected={m:owner.select(f'configs/{m}.json',evaluation_root=EVALUATION_DIRECTORY) for m in METHODS}
    atomic_json(OUT/'issued_history_repaired_selection.json',dict(controller_runtime=CONTROLLER_RUNTIME,methods=selected,
        acquisition_selection_retained=str((OUT/'selection.json').relative_to(path('.')))))
    for method,config in supplements.items():
        # train_to is a durable-update check and strict resume, not a fresh run.
        for epoch in (10,30,60):
            owner.train_to(config,'backend',epoch)
            evaluate(config,'backend',epoch)
    values={};comparisons={};parent_values={}
    for method in METHODS:
        values[method+'_base']=json.loads(path(selected[method]['evaluation']).read_text())
        c=load_config(supplements[method]);directory=path(c['output'])
        values[method+'_dagger']=verified_result(directory/f'{EVALUATION_DIRECTORY}/backend_epoch_0060/result.json',
            method,directory/'frontend.pt',directory/'backend_epoch_0060.pt')
        parent_epoch=gate['methods'][method]['epoch']
        base=load_config(f'configs/{method}.json');base_dir=path(base['output'])
        parent_values[method]=verified_result(base_dir/f'{EVALUATION_DIRECTORY}/backend_epoch_{parent_epoch:04d}/result.json',
            method,base_dir/'frontend.pt',base_dir/f'backend_epoch_{parent_epoch:04d}.pt')
        comparisons[method+'_dagger_vs_corrected_best']=paired(values[method+'_base'],values[method+'_dagger'])
        comparisons[method+'_dagger_vs_actual_parent']=paired(parent_values[method],values[method+'_dagger'])
    comparisons['base_A_vs_B']=paired(values[METHODS[0]+'_base'],values[METHODS[1]+'_base'])
    comparisons['dagger_A_vs_B']=paired(values[METHODS[0]+'_dagger'],values[METHODS[1]+'_dagger'])
    runtime_changes={}
    for method in METHODS:
        base_dir=path(load_config(f'configs/{method}.json')['output'])
        for epoch in (10,30,60):
            old=json.loads((base_dir/f'expanded/backend_epoch_{epoch:04d}/result.json').read_text())
            new=json.loads((base_dir/f'{EVALUATION_DIRECTORY}/backend_epoch_{epoch:04d}/result.json').read_text())
            runtime_changes[f'{method}_{epoch}']=paired(old,new,allow_runtime_change=True)
    pool=Pool(registration['manifest'])
    result=dict(controller_runtime=CONTROLLER_RUNTIME,comparisons=comparisons,selected=selected,
        acquisition_parents=gate['methods'],runtime_change_diagnostics=runtime_changes,
        summaries={k:v['summary'] for k,v in values.items()},shared_pool_histories=len(pool.ids('train')),
        admitted_new_histories=len(pool.ids('train'))-len(Pool().ids('train')),sealed_test_opened=False,
        limitations=['Single shared collection was generated with the legacy controller and its original selection; no retroactive claim of collection with the repaired controller.'])
    atomic_json(OUT/'final_result.json',result)
    from tools.tight_matched_finalize import finalize
    owner.update(state='finalizing',task='verify_cleanup_commit',child_pid=None)
    finalize(supplements,owner.history,evaluation_root=EVALUATION_DIRECTORY)
    owner.update(state='complete',task=None,child_pid=None,all_own_workers_exited=True)
    from tools.tight_matched_report import write_report
    write_report()
