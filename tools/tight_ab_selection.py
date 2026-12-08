"""Identical preregistered selection and paired outcome comparisons."""
from visuotactile.dual_data import path,sha256
from visuotactile.dual_evaluation import specifications
import json
from visuotactile.dual_runtime import CONTROLLER_RUNTIME,evaluation_runtime

PHASES=('strict_success','native_cumulative10_first_subgoal','first_native15mm_gate','held_near_hole60','held12')

def verified_result(file,method,frontend,backend,*,expected_runtime=CONTROLLER_RUNTIME):
    value=json.loads(path(file).read_text());reg=value['registration'];expected=specifications('expanded')
    if not value.get('software_complete') or not value.get('complete_native_episodes') or value['method']!=method or value.get('frontend_only'):
        raise ValueError('Complete matched policy evaluation required')
    if evaluation_runtime(value)!=expected_runtime:raise ValueError('Controller runtime mismatch; reevaluate in a separate directory')
    rows=value['episodes']
    if len(rows)!=len(expected) or {r['identity'] for r in rows}!={r['identity'] for r in expected}:raise ValueError('Missing/duplicate paired cases')
    if reg['frontend_sha256']!=sha256(frontend) or reg['backend_sha256']!=sha256(backend):raise ValueError('Checkpoint evaluation identity mismatch')
    for row in rows:
        if not row.get('software_complete'):raise ValueError('Technical unknown cannot silently become failure')
        if row['legal']:
            if not (row['terminal']['terminated'] or row['terminal']['truncated']):raise ValueError('Incomplete native episode')
            if max(row['maximum_command_to_pd_error_rad'],row['maximum_pd_substep_target_error_rad'])>1e-6:raise ValueError('Native execution mismatch')
    return value

def rank(value,epoch):
    rows=[r for r in value['episodes'] if r['cohort']=='development']
    return tuple(sum(bool(r.get(k)) for r in rows if r['legal']) for k in PHASES)+(-epoch,)

def paired(before,after,*,allow_runtime_change=False):
    if evaluation_runtime(before)!=evaluation_runtime(after) and not allow_runtime_change:
        raise ValueError('Cannot pool different controller runtimes')
    a={r['identity']:r for r in before['episodes']};b={r['identity']:r for r in after['episodes']}
    if a.keys()!=b.keys():raise ValueError('Pairing differs')
    pairs=[i for i in a if a[i]['legal'] and b[i]['legal'] and a[i]['cohort']=='development']
    lost=[i for i in pairs if a[i]['strict_success'] and not b[i]['strict_success']]
    gained=[i for i in pairs if not a[i]['strict_success'] and b[i]['strict_success']]
    return dict(runtime_before=evaluation_runtime(before),runtime_after=evaluation_runtime(after),runtime_change_diagnostic=allow_runtime_change,legal_pairs=len(pairs),gained=gained,lost=lost,net=len(gained)-len(lost),
        phase_differences={k:sum(bool(b[i].get(k))-bool(a[i].get(k)) for i in pairs) for k in PHASES},
        excluded_illegal_pairs=[i for i in a if not (a[i]['legal'] and b[i]['legal'])])
