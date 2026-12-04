import copy,json
from pathlib import Path
import pytest
from visuotactile.fresh_contracts import residual_normalization,FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT,FRESH_AGGREGATE_CONTRACT
R=Path('outputs/visuotactile/run/ab_next_stage_20261203_01')
pytestmark=pytest.mark.skipif(not (R/'sensor_teacher_round01_attempt01/learning_data_attempt01/A/state_data/data.json').exists(),reason='Requires locally audited actual sensor-teacher capture fixture')
def data(role='A'):return json.loads((R/f'sensor_teacher_round01_attempt01/learning_data_attempt01/{role}/state_data/data.json').read_text())
def check(d):return residual_normalization(d,dict(fresh_data_contract=FRESH_SENSOR_TEACHER_AGGREGATE_CONTRACT))
@pytest.mark.parametrize('role',['A','B'])
def test_actual_registered_population(role):assert check(data(role))=='u_expert_fresh_train_only_affine_v1'
def test_takeover_contract_cannot_accept_full_demonstrations():
 with pytest.raises(ValueError):residual_normalization(data(),dict(fresh_data_contract=FRESH_AGGREGATE_CONTRACT))
@pytest.mark.parametrize('field,value',[('teacher_observation_source','native_truth'),('trajectory_kind','expert_takeover_v1'),('split','validation'),('expert_speed',{}),('training_expansion',{}),('source_sha256',''),('initial_configuration_sha256','')])
def test_actual_source_binding_required(field,value):
 d=data();i=d['aggregation']['new_training_ids'][0];d['entries'][i][field]=value
 with pytest.raises(ValueError):check(d)
def test_reject_old_family_alias():
 d=data();i=d['aggregation']['new_training_ids'][0];d['entries'][i]['family']=d['entries'][d['splits']['validation'][0]]['family']
 with pytest.raises(ValueError):check(d)
def test_reject_duplicate_seed():
 d=data();i,j=d['aggregation']['new_training_ids'][:2];d['entries'][j]['seed']=d['entries'][i]['seed']
 with pytest.raises(ValueError):check(d)
def test_reject_validation_training_overlap():
 d=data();d['splits']['validation'][0]=d['splits']['train'][0]
 with pytest.raises(ValueError):check(d)
def test_original_affine_scope_required():
 d=data();d['normalization_scope']='refit118'
 with pytest.raises(ValueError):check(d)
def test_no_unexecuted_prefix_conversion():
 d=data();d['aggregation']['student_prefix_supervised']=True
 with pytest.raises(ValueError):check(d)
