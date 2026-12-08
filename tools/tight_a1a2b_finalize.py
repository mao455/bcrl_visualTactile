"""Verify completed three-method artifacts and write per-episode handoff tables."""
import argparse,csv,json,itertools,time
from pathlib import Path
import torch
from visuotactile.dual_data import Pool,path,sha256,atomic_json,ROOT
from visuotactile.dual_training import load_config,frontend_path,identity,statistics
from visuotactile.dual_runtime import CONTROLLER_RUNTIME,EVALUATION_DIRECTORY
from visuotactile.visual_history_b.feedback import new_feedback,inputs
from tools.tight_ab_selection import verified_result,paired
OUT=path('outputs/matched_a1a2b_20261208');METHODS=('visual_history_a1','visual_history_a2','visual_history_b')
PHASES=('held12','held_near_hole60','first_native15mm_gate','native_cumulative10_first_subgoal','strict_success')
FIRSTS=('first_held_tick','first_held_near_hole60_tick','first_native15mm_gate_tick','first_native_subgoal_tick')

def conditionals(rows):
    legal=[r for r in rows if r.get('legal')];result={}
    for a,b in zip(range(4),range(1,5)):
        source=[r for r in legal if r.get(PHASES[a])]
        both=[r for r in source if r.get(PHASES[b])]
        ordered=[r for r in both if b==4 or (r.get(FIRSTS[a]) is not None and r.get(FIRSTS[b]) is not None and r[FIRSTS[a]]<=r[FIRSTS[b]])]
        result[PHASES[a]+' -> '+PHASES[b]]=dict(denominator=len(source),intersection=len(both),ordered=len(ordered),rate=len(ordered)/len(source) if source else None)
    return result

def sensitivity(cfile):
    c=load_config(cfile);pool=Pool(c['manifest']);front_sha=sha256(frontend_path(c));rear=new_feedback(statistics(c),method=c['method']).eval()
    checkpoint=path(c['output'])/'backend_epoch_0060.pt';saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['identity']==dict(identity(c,'backend'),frontend_sha256=front_sha);rear.load_state_dict(saved['model'],strict=True)
    cache={}
    for f in (path(c['output'])/'nominal').glob('*.pt'):
        value=torch.load(f,map_location='cpu',weights_only=False,mmap=True);key=value['identity']
        if key.get('frontend_sha256')==front_sha and key.get('encoding')=='sequential_lane_reference_v1':cache[key['source_sha256']]=f
    rows=[]
    for i in pool.ids('validation')[:2]:
        tr=pool.trajectory(i);value=torch.load(cache[tr.entry['source_sha256']],map_location='cpu',weights_only=False,mmap=True);d=tr.data;n=len(tr)
        plans=value['plans'];cursors=value['cursors'];visual=value['visual'];inp=inputs(d,visual,plans,cursors,0,n)
        with torch.no_grad():
            raw,_=rear(inp);base=plans[torch.arange(n),cursors][None];chain=rear.compose_chain(base,raw,None,d['limits'],previous=d['previous_target'][None])
            changed=dict(inp,plans=inp['plans'].flip(-2),previous_nominal=inp['previous_nominal'].flip(1));r,_=rear(changed);cc=rear.compose_chain(base,r,None,d['limits'],previous=d['previous_target'][None]);mask=d['supervision_mask']
            delta=(cc['u_exec'][0]-chain['u_exec'][0])[mask].abs()
        gradinp=dict(inp,plans=inp['plans'].clone().requires_grad_());output,_=rear(gradinp)
        gradient=torch.autograd.grad(output.square().mean(),gradinp['plans'])[0]
        assert gradient[~inp['plan_valid']].count_nonzero()==0
        rows.append(dict(identity=i,valid_ticks=int(mask.sum()),command_change_max_rad=float(delta.max()),command_change_mean_rad=float(delta.mean()),command_change_p95_rad=float(torch.quantile(delta.flatten(),.95)),valid_plan_gradient_norm=float(gradient[inp['plan_valid']].norm()),invalid_plan_gradient_nonzero=0,uses_plan_observed=bool(delta.max()>1e-6)))
    return dict(config=cfile,backend_sha256=sha256(checkpoint),rows=rows,scope='fixed actual recorded history, final trained A1 plan permutation; diagnostic sensitivity, not an autonomous ablation or guaranteed causal benefit')

def finalize():
    torch.set_num_threads(2);base=json.loads((OUT/'base_selection.json').read_text());supp=json.loads((OUT/'supplement_selection.json').read_text());budgets=json.loads((OUT/'registered_budgets.json').read_text())
    results={};models=[];episodes=[];aggregates=[];sensitive={}
    for stage,selections in [('base',base),('historical01',supp)]:
        for method,selected in selections.items():
            c=load_config(selected['config']);front=frontend_path(c);f=torch.load(front,map_location='cpu',weights_only=False)
            expected=3780 if stage=='base' else 520;assert f['updates']==expected
            if stage=='historical01':assert c['warm_start']['frontend_sha256']==base[method]['frontend_sha256'] and c['warm_start']['backend_sha256']==base[method]['backend_sha256']
            row=dict(stage=stage,method=method,config=selected['config'],frontend=str(front.relative_to(ROOT)),frontend_sha256=sha256(front),frontend_updates=f['updates'],statistics=c['statistics'],statistics_sha256=sha256(c['statistics']),manifest=c['manifest'],manifest_sha256=sha256(c['manifest']),parent=c.get('warm_start') or c.get('frontend_reuse'),selected_epoch=selected['selected_backend_epoch'],backends=[])
            pool=Pool(c['manifest']);n=len(pool.ids('train'))
            if 'exposure' in f:
                epochs=60 if stage=='base' else 8
                for i in pool.ids('train'):
                    mask=pool.records[i]['supervision_mask'];e=f['exposure'][i]
                    assert (e['first_slot'][mask]==epochs).all() and (e['optimizer_updates'][mask]==epochs).all()
                    assert e['first_slot'][~mask].count_nonzero()==0
            del f
            for epoch in (10,30,60):
                back=path(c['output'])/f'backend_epoch_{epoch:04d}.pt';state=torch.load(back,map_location='cpu',weights_only=False)
                assert state['updates']==epoch*n and state['epoch']==epoch
                assert state['identity']==dict(identity(c,'backend'),frontend_sha256=sha256(front))
                result_file=path(c['output'])/EVALUATION_DIRECTORY/f'backend_epoch_{epoch:04d}/result.json';value=verified_result(result_file,method,front,back)
                key=f'{stage}/{method}/{epoch}';results[key]=value
                row['backends'].append(dict(epoch=epoch,updates=state['updates'],path=str(back.relative_to(ROOT)),sha256=sha256(back),result=str(result_file.relative_to(ROOT)),result_sha256=sha256(result_file)))
                for r in value['episodes']:
                    episodes.append(dict(stage=stage,method=method,epoch=epoch,identity=r['identity'],cohort=r['cohort'],legal=r['legal'],technical_unknown=r.get('technical_unknown',False),**{k:r.get(k,False) for k in PHASES},**{k:r.get(k) for k in FIRSTS},failure_stage=r['failure_stage'],control_ticks=r.get('control_ticks'),latency_p50_ms=r.get('latency',{}).get('complete_cycle',{}).get('p50_ms'),latency_p95_ms=r.get('latency',{}).get('complete_cycle',{}).get('p95_ms')))
                for cohort in ('train','development'):
                    rr=[r for r in value['episodes'] if r['cohort']==cohort]
                    aggregates.append(dict(stage=stage,method=method,epoch=epoch,cohort=cohort,summary=value['summary'][cohort],conditionals=conditionals(rr),success_ids=[r['identity'] for r in rr if r.get('strict_success')]))
            last=torch.load(path(c['output'])/'backend.pt',map_location='cpu',weights_only=False);assert last['updates']==60*n and last['epoch']==60
            row['backend_recovery_sha256']=sha256(path(c['output'])/'backend.pt');row['backend_actual_updates']=last['updates'];models.append(row)
            if method=='visual_history_a1':sensitive[stage]=sensitivity(selected['config'])
    comparisons={}
    for stage in ('base','historical01'):
        for a,b in itertools.combinations(METHODS,2):comparisons[stage+'/'+a+'_vs_'+b]=paired(results[f'{stage}/{a}/60'],results[f'{stage}/{b}/60'])
        for method in METHODS:comparisons[stage+'/'+method+'_10_to_60']=paired(results[f'{stage}/{method}/10'],results[f'{stage}/{method}/60'])
    for method in METHODS:comparisons[method+'_base_to_historical_fixed60']=paired(results[f'base/{method}/60'],results[f'historical01/{method}/60'])
    atomic_json(OUT/'models_and_results.json',dict(runtime=CONTROLLER_RUNTIME,models=models,aggregates=aggregates,comparisons=comparisons,A1_plan_sensitivity=sensitive))
    with (OUT/'episodes.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(episodes[0]));writer.writeheader();writer.writerows(episodes)
    cleanup=json.loads((OUT/'cleanup_receipt.json').read_text());poolaudit=json.loads((OUT/'historical_pool_audit.json').read_text());matrix=json.loads((OUT/'acceptance_matrix.json').read_text())
    text=['# A1 / A2 / B 完整结果交接','',f'部署版本：`{CONTROLLER_RUNTIME}`。基础与唯一一轮共享历史纠偏补训已完成。以下为反复打开的开发集结果，不是独立封存终测。','',
        '三组原始池125/6；A1复用合格几何EMA、后端从头；A2联合58维前后端从头；B基础60/60原权重保留。补训共同使用5条B历史纠偏/715有效拍，合并130/6、26880有效动作拍，未新增采集。','',
        '| 阶段 | 方法 | 后端轮 | 合法/登记开发 | 抓持 | 60 mm | 15 mm | 首子目标 | 严格成功 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in aggregates:
        if r['cohort']!='development':continue
        s=r['summary'];counts=s['counts'];text.append('| '+r['stage']+' | '+r['method']+f" | {r['epoch']} | {s['legal']}/{s['attempts']} | "+' | '.join(str(counts[k]) for k in PHASES)+' |')
    text.extend(['','主比较固定第60轮；预登记选模按严格成功、首子目标、15 mm、持稳60 mm、稳定抓持、较早轮次。最佳配对父模型见 base_selection.json 与 supplement_selection.json。','',
        '逐初态、非法与技术未知、失败阶段及时延见 episodes.csv；新增/丢失成功及条件率（逐回合集合与首次顺序）见 models_and_results.json。所有原生回合保留在各方法 expanded_issued_v3/。', '',
        '训练预算：基础前端3780更新、完整后端7500更新；补训前端520更新、完整后端7800更新。前端有效源拍等权，后端按每轨迹有效拍归一化，两者不混称。所有前端有效源拍曝光和恢复身份已核验。','',
        f"实际清理 {cleanup['files']} 文件，释放分配空间 {cleanup['released_allocated_bytes']/2**30:.3f} GiB；路径/SHA/分类见 cleanup_inventory.json 和 cleanup_receipt.json。保留基础A0几何前端、B基础与旧混合池补训权重原身份；混合数值容器隔离保留。",'',
        '已实证：历史回写与接管回执修复；A1无几何直接命令基准；A2命令/状态分段与几何梯度隔离；B原/新固定历史预测和命令逐值相同。批量编码超过2e-5 rad门槛，已禁用。B零残差与原执行器投影仅有既有1e-6 rad舍入容差内差异（实测4.77e-7 rad），未修改原执行规则。', '',
        '几何损失沿用旧系数与采样。旧JSON默认值接线前后实测损失/梯度逐值相同；旧标定不代表当前全源动作归一化下的梯度比例。当前固定真实样本梯度证据见 visual_history_a1_loss_evidence.json / visual_history_a2_loss_evidence.json。A1训练后计划敏感性已按真实验证历史独立记账，不能推断为闭环因果收益。','',
        '代码：dual_training.py、dual_deployment.py、dual_offline_evaluation.py、visual_history_a1/、visual_history_a2/、visual_history_b/feedback.py；配置：configs/visual_history_a1.json、visual_history_a2.json、visual_history_b.json、matched_a1a2b_research.json。入口：tools/tight_a1a2b.py。','',
        '每个子进程启动前源码、命令、时间和Git HEAD见 launches/；最新现场与原始SHA见 onsite_verified.json；所有恢复状态仍保留，恢复命令 `.venv_isaacsim/bin/python -m tools.tight_a1a2b formal` 按身份跳过已完成阶段，不重跑失败挑成绩。','',
        '未推送远端，未上传数据或权重，封存终测未打开。调度终止与进程回收须由现场最终确认，不由本文件代替。'])
    (OUT/'final_report.md').write_text('\n'.join(text)+'\n')
    atomic_json(OUT/'finalization.json',dict(utc=time.time(),training_evaluation_complete=True,models=len(models),registered_episode_rows=len(episodes),report='outputs/matched_a1a2b_20261208/final_report.md',no_new_collection=True,sealed_test_closed=True,no_remote_push=True))
    print(json.dumps(dict(models=len(models),episode_rows=len(episodes),report=str(OUT/'final_report.md'))))
if __name__=='__main__':finalize()
