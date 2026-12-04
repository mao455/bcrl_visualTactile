import copy,json
from pathlib import Path
import pytest
from visuotactile.fresh_contracts import residual_normalization
from visuotactile.sensor_takeover_data_contract import FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01/sensor_takeover01_attempt01/learning_data_attempt01')
pytestmark=pytest.mark.skipif(not (R/'A/state_data/data.json').exists(),reason='Requires locally audited actual sensor-teacher takeover fixture')
def data(role='A'):return json.loads((R/role/'state_data/data.json').read_text())
def check(d):return residual_normalization(d,dict(fresh_data_contract=FRESH_SENSOR_TAKEOVER_AGGREGATE_CONTRACT))
@pytest.mark.parametrize('role',['A','B'])
def test_actual_extended_pool(role):assert check(data(role))=='u_expert_fresh_train_only_affine_v1'
@pytest.mark.parametrize('field,value',[('teacher_observation_source','native_truth'),('trajectory_kind','full_expert_demonstration_v1'),('split','validation'),('training_expansion',{}),('source_sha256',''),('initial_configuration_sha256',''),('seed',291203200)])
def test_reject_misbound_suffix(field,value):
 d=data();i=d['aggregation']['new_training_ids'][0];d['entries'][i][field]=value
 with pytest.raises(ValueError):check(d)
def test_reject_original_full_demo_change():
 d=data();i=next(i for i in d['aggregation']['original_training_ids'] if d['entries'][i].get('trajectory_kind')=='full_expert_demonstration_v1')
 d['entries'][i]['source_sha256']='0'*64
 with pytest.raises(ValueError):check(d)
def test_reject_source_manifest_change():
 d=data();d['aggregation']['source_manifest']['sha256']='0'*64
 with pytest.raises(ValueError):check(d)
def test_reject_prefix_supervision_claim():
 d=data();d['aggregation']['student_prefix_supervised']=True
 with pytest.raises(ValueError):check(d)
def test_reject_validation_family_alias():
 d=data();i=d['aggregation']['new_training_ids'][0];d['entries'][i]['family']=d['entries'][d['splits']['validation'][0]]['family']
 with pytest.raises(ValueError):check(d)
def test_reject_changed_affine_population():
 d=data();d['normalization_train_ids'][0]=d['aggregation']['new_training_ids'][0]
 with pytest.raises(ValueError):check(d)
