"""The repair queue reuses weights/data and cannot launch another collection."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from tools import tight_issued_history_repair as repair
from tools.tight_ab_selection import verified_result
from visuotactile.dual_runtime import CONTROLLER_RUNTIME


def test_legacy_result_is_rejected_by_default(tmp_path):
    file=tmp_path/'old.json'
    file.write_text(json.dumps(dict(registration={},software_complete=True,complete_native_episodes=True,
                                   method='visual_history_a',frontend_only=False)))
    with pytest.raises(ValueError,match='Controller runtime mismatch'):
        verified_result(file,'visual_history_a','unused','unused')


def test_repair_queue_order_preserves_parent_and_only_continues_backends(tmp_path,monkeypatch):
    out=tmp_path/'outputs/matched';out.mkdir(parents=True)
    monkeypatch.setattr(repair,'OUT',out)
    monkeypatch.setattr(repair,'path',lambda p:tmp_path/p if not Path(p).is_absolute() else Path(p))
    methods=repair.METHODS;supplements={m:m+'_dagger_config' for m in methods}
    def config(file):
        method=next(m for m in methods if m in str(file))
        return dict(output='outputs/'+method+('_dagger01' if 'dagger_config' in str(file) else ''))
    monkeypatch.setattr(repair,'load_config',config)
    gate=dict(methods={m:dict(epoch=60) for m in methods})
    monkeypatch.setattr(repair,'register',lambda:(gate,supplements,dict(manifest='shared')))
    monkeypatch.setattr(repair,'Pool',lambda manifest=None:SimpleNamespace(ids=lambda split:[1,2] if manifest else [1]))
    monkeypatch.setattr(repair,'verified_result',lambda file,*args:json.loads(Path(file).read_text()))
    from tools import tight_matched_finalize,tight_matched_report
    final=[]
    monkeypatch.setattr(tight_matched_finalize,'finalize',lambda *args,**kwargs:final.append(kwargs))
    monkeypatch.setattr(tight_matched_report,'write_report',lambda:None)
    row=dict(identity='dev1',cohort='development',legal=True,strict_success=False)
    sample=dict(episodes=[row],summary={},registration=dict(controller_runtime=CONTROLLER_RUNTIME))
    calls=[]
    class Owner:
        history=[]
        def evaluate(self,file,stage,epoch,*,evaluation_root):
            calls.append(('evaluate',file,stage,epoch,evaluation_root))
            target=tmp_path/config(file)['output']/evaluation_root/f'{stage}_epoch_{epoch:04d}'/'result.json'
            target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(sample))
            return str(target)
        def train_to(self,file,stage,epoch):calls.append(('train',file,stage,epoch))
        def select(self,file,*,evaluation_root):
            return dict(evaluation=str(tmp_path/config(file)['output']/evaluation_root/'backend_epoch_0060/result.json'),selected_backend_epoch=60)
        def update(self,**kwargs):pass
    for m in methods:
        for epoch in (10,30,60):
            old=tmp_path/config(f'configs/{m}.json')['output']/f'expanded/backend_epoch_{epoch:04d}/result.json'
            old.parent.mkdir(parents=True,exist_ok=True);old.write_text(json.dumps(dict(sample,registration={})))
    repair.execute_repair(Owner())
    assert [(c[1],c[2],c[3]) for c in calls[:3]]==[(f'configs/{methods[0]}.json','backend',60),(f'configs/{methods[1]}.json','backend',60),(f'configs/{methods[1]}.json','frontend',60)]
    trains=[c for c in calls if c[0]=='train']
    assert len(trains)==6 and all(c[2]=='backend' and 'dagger_config' in c[1] for c in trains)
    assert all(c[4]==__import__('visuotactile.dual_runtime',fromlist=['EVALUATION_DIRECTORY']).EVALUATION_DIRECTORY for c in calls if c[0]=='evaluate')
    result=json.loads((out/'final_result.json').read_text())
    assert result['acquisition_parents']==gate['methods'] and result['admitted_new_histories']==1
    assert final==[dict(evaluation_root=__import__('visuotactile.dual_runtime',fromlist=['EVALUATION_DIRECTORY']).EVALUATION_DIRECTORY)]
