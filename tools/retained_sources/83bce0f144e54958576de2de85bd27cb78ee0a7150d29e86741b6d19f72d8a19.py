from pathlib import Path
stage=Path('outputs/visuotactile/run/ab_next_stage_20261203_01/staging')
p=Path('visuotactile/horizon12.py');s=p.read_text()
s=s.replace("def validate(value):\n    if value != profile(): raise ValueError('Explicit registered H24 to H12 transfer required')", """def continuation_profile():
    return dict(version='trained_h12_continuation_v1',source_horizon=12,horizon=12,
        training_anchor_stride=12,geometry_supervision_ticks=12,
        frontend='Copy every trained H12 EMA tensor and affine exactly; continue genuine12-slot denoising',
        backend='Copy every trained H12 rear tensor exactly, including all12 position rows',
        requires_training_before_deployment=True)


def validate(value):
    if value not in (profile(),continuation_profile()): raise ValueError('Explicit H12 transfer or continuation required')""")
s=s.replace("source['contract']!=continuous_image_contract(supervision,24)","source['contract']!=continuous_image_contract(supervision,spec['source_horizon'])")
s=s.replace("raise ValueError('Trained H24 source and explicit H12 target with identical supervision required')", "raise ValueError('Trained registered source horizon and H12 target with identical supervision required')")
s=s.replace("    model.load_state_dict(source['ema'],strict=True)","    if spec==continuation_profile():\n        from .models.native_dp import load_policy\n        checked=load_policy(source);assert checked.horizon==12;del checked\n    model.load_state_dict(source['ema'],strict=True)")
s=s.replace("    if (saved['contract']['horizon']!=24 or model.horizon!=12", "    if spec==continuation_profile():\n        validate_trained_backend(saved)\n        if model.horizon!=12 or state['plan_position.weight'].shape!=(12,model.width):\n            raise ValueError('H12 continuation must retain all12 position rows')\n        return dict(state)\n    if (saved['contract']['horizon']!=24 or model.horizon!=12")
s=s.replace("cfg.get('continuation_audit',{}).get('horizon_adaptation')!=profile()", "cfg.get('continuation_audit',{}).get('horizon_adaptation')!=cfg.get('horizon_adaptation')")
(stage/'horizon12.py').write_text(s)
p=Path('tools/tight_fresh_backend.py');s=p.read_text();needle="        if prior_saved['configuration']['base_sha256'] != prior['sha256']:"
assert needle in s
s=s.replace(needle,"        if v.get('plan_horizon')==12 and prior_saved['contract'].get('horizon')==12:\n            from visuotactile.horizon12 import continuation_profile\n            v['horizon_adaptation']=continuation_profile()\n"+needle)
(stage/'tight_fresh_backend.py').write_text(s)
p=Path('visuotactile/anchor_continue.py');s=p.read_text();needle="parameters='All prior parameters; plan_position.weight first12 rows, all other tensors exact')";assert needle in s
s=s.replace(needle,"parameters=('All trained H12 parameters and12 position rows exact' if horizon_adaptation['source_horizon']==12 else 'All prior parameters; plan_position.weight first12 rows, all other tensors exact'))")
(stage/'anchor_continue.py').write_text(s)
