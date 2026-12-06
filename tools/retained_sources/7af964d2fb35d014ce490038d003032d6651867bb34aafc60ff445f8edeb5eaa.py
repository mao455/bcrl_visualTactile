"""One bounded released-expert viewing run; native task/control left unchanged."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path.cwd()))
p = argparse.ArgumentParser()
p.add_argument('--problem', required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(exist_ok=False)
(a.output / 'phase.json').write_text(json.dumps(dict(phase='initializing')))
checkpoint = Path('pretrained_assembly') / a.problem / 'model.pth'
assert checkpoint.is_file(), checkpoint
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
os.environ.setdefault('MALLOC_ARENA_MAX', '2')
from visuotactile.native_evaluation import disable_omniclient_watches
controls = disable_omniclient_watches()
(a.output / 'runtime_controls.json').write_text(json.dumps(controls, indent=2))
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, enable_cameras=True, device='cpu', kit_args=(
    '--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=2 '
    '--/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false')).app
env = None
try:
    import numpy as np
    import torch
    from PIL import Image
    import isaacsimenvs
    from evaluation.eval_isaacsim import _load_env_cfg, _configure_agent
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights
    from visuotactile.sim.environment import InstrumentedAssemblyEnv
    torch.set_num_threads(2)
    task = 'Isaacsimenvs-PreciseAssembly-Direct-v0'
    cfg = _load_env_cfg(task)
    cfg.seed = 17
    cfg.scene.num_envs = 1
    cfg.sim.device = 'cpu'
    cfg.precise_assembly.problem = a.problem
    cfg.student_obs.image_modality = 'rgbd'
    cfg.student_obs.camera_backend = 'standard'
    cfg.student_obs.camera_update_period_s = 0.
    cfg.student_obs.image_width = cfg.student_obs.image_input_width = 960
    cfg.student_obs.image_height = cfg.student_obs.image_input_height = 540
    cfg.student_obs.horizontal_aperture_offset = 0.
    cfg.student_obs.vertical_aperture_offset = 0.
    cfg.sim.render.rendering_mode = 'quality'
    cfg.sim.render.antialiasing_mode = 'Off'
    # Single-view legacy observation packet supports native task identities;
    # no changes to the tight-insertion-only learned policy vocabulary.
    env = InstrumentedAssemblyEnv(cfg, perception_version=1, wrench_frame_mode='legacy')
    env.configure_camera_views()
    acfg = _configure_agent(task, 'rl_games_sapg_cfg_entry_point', rl_device='cpu',
        num_envs=1, deterministic=True, games=1, extra_overrides={})
    wrapped = register_rlgames_env(env, rl_device='cpu',
        clip_obs=acfg['params']['env']['clip_observations'], clip_actions=1.)
    runner = Runner()
    runner.load(acfg)
    runner.reset()
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, str(checkpoint)))
    player.has_batch_dimension = True
    player.reset()
    if player.intr_reward_coef_embd is not None:
        player.intr_reward_coef_embd.fill_(50.)
    obs, _ = env.reset(seed=17)
    (a.output / 'phase.json').write_text(json.dumps(dict(phase='running')))
    rows = []
    terminated_early = False
    for tick in range(30):
        with torch.no_grad():
            x = player.obs_to_torch(obs['policy'])
            if player.intr_reward_coef_embd is not None:
                x = torch.cat([x, player.intr_reward_coef_embd], dim=1)
            command = player.get_action(x, is_deterministic=True)
        # Preserve the last real pre-action image if the next step terminates.
        last_rgb = env.student_camera.data.output['rgb'][0, ..., :3].cpu().numpy().copy()
        obs, reward, term, trunc, _ = env.step(command)
        rows.append(dict(command=command.cpu().numpy().copy(),
                         q=env.last_transition['joint_position_after_rad'].cpu().numpy().copy()
                         if 'joint_position_after_rad' in env.last_transition else env.robot.data.joint_pos.cpu().numpy().copy()))
        if bool((term | trunc).any()):
            terminated_early = True
            break
    if not terminated_early:
        last_rgb = env.student_camera.data.output['rgb'][0, ..., :3].cpu().numpy().copy()
    assert last_rgb.shape == (540, 960, 3), last_rgb.shape
    assert last_rgb.std() > 8, 'Blank screenshot'
    Image.fromarray(last_rgb.astype(np.uint8)).save(a.output / 'screenshot.png')
    np.savez_compressed(a.output / 'viewing_trace.npz',
        **{k: np.stack([row[k] for row in rows]) for k in rows[0]})
    result = dict(problem=a.problem, seed=17, steps=len(rows),
        screenshot_control_tick=len(rows)-int(terminated_early),
        screenshot='screenshot.png', screenshot_shape=list(last_rgb.shape),
        ended_early=terminated_early, viewing_only=True, success_evaluated=False,
        physics_hz=120, control_hz=60, teacher_group=0,
        checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        utc_epoch=time.time(), camera_eye=[.6,-.8,1.1], camera_target=[0.,.15,.65])
    (a.output / 'result.json').write_text(json.dumps(result, indent=2))
    print('SCREENSHOT_SAVED ' + str(a.output / 'screenshot.png'), flush=True)
finally:
    if env is not None:
        env.close()
    app.close()
