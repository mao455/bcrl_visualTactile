"""C's two perception interfaces; all planning/action math remains native B."""
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .models.native_dp import NativePolicy, mlp
from .position_control import continuous_image_contract
from .transdex_author import author_classes

ENCODER = 'transdex_C_perception_v1'


@contextmanager
def restore_batchnorm(module):
    """Recomputation must not count a second BatchNorm running-stat update."""
    saved = [(m, m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
        for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    try:
        yield
    finally:
        with torch.no_grad():
            for m, mean, var, count in saved:
                m.running_mean.copy_(mean)
                m.running_var.copy_(var)
                m.num_batches_tracked.copy_(count)


class TransDexVision(nn.Module):
    transdex = True

    def __init__(self):
        super().__init__()
        author = author_classes()
        self.point_encoder = author.MaskPointTransformer(256, 384, 12, 6, 32, 64, 512)
        self.overall_point_encoder = author.PointEncoderXYZRGB(6, 384, True, 'layernorm', True)
        self.projection = nn.Linear(384, 128)
        self.branch = nn.Embedding(2, 128)
        self.age = mlp(1, 128)
        self.queries = nn.Parameter(torch.randn(4, 128)*.02)
        self.attention = nn.MultiheadAttention(128, 4, batch_first=True)

    def spatial(self, global_points, local_points):
        local, _ = self.point_encoder(local_points[..., :3].contiguous())
        overall = self.overall_point_encoder(global_points[..., :6])
        local = torch.where(local_points[..., 3].bool().any(-1, keepdim=True), local, 0.)
        overall = torch.where(global_points[..., 6].bool().any(-1, keepdim=True), overall, 0.)
        return torch.stack((local, overall), 1)

    def spatial_batch(self, global_points, local_points):
        result = []
        for start in range(0, len(global_points), 16):
            a, b = global_points[start:start+16], local_points[start:start+16]
            if self.training and torch.is_grad_enabled():
                value = checkpoint(self.spatial, a, b, use_reentrant=False,
                    context_fn=lambda: (nullcontext(), restore_batchnorm(self)))
            else:
                value = self.spatial(a, b)
            result.append(value)
        result = torch.cat(result)
        if hasattr(self, '_spatial_capture'):
            if self.training or any(p.requires_grad for p in self.parameters()):
                raise ValueError('Only frozen C point modules may be captured')
            self._spatial_capture.append(result.detach())
        return result

    def forward(self, patches, depth):
        singleton = patches.ndim == 2
        if singleton:
            patches, depth = patches[None], depth[None]
        features = self.spatial_batch(patches, depth)
        tokens = self.projection(features)+self.branch.weight
        return tokens[0] if singleton else tokens

    def read_batch(self, tokens, ages, valid):
        # A point cloud merges all three cameras; a frame is usable only when
        # every camera is valid. Actual maximum camera age is explicitly fed.
        if tokens.shape[-2:] != (2, 128) or ages.shape[-1] != 3 or valid.shape != ages.shape:
            raise ValueError('C point tokens and three camera acquisition stamps required')
        if tokens.ndim == 3:
            tokens, ages, valid = tokens[:, None], ages[:, None], valid[:, None]
        age = ages.max(-1).values
        frame_valid = valid.all(-1)
        values = tokens+self.age(age[..., None].float())[..., None, :]
        padding = ~frame_valid[..., None].expand(*frame_valid.shape, 2).flatten(1)
        if padding.all(-1).any():
            raise ValueError('No valid causal C point cloud')
        readout, _ = self.attention(self.queries[None].expand(len(values), -1, -1),
            values.flatten(1, 2), values.flatten(1, 2), key_padding_mask=padding, need_weights=False)
        return readout.flatten(1)

    def read(self, tokens, ages, valid):
        return self.read_batch(tokens[None], ages[None], valid[None])


def frontend_contract():
    return dict(continuous_image_contract('u_expert'), perception_encoder=ENCODER)


def install_frontend(model):
    device = model.robot_mean.device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026111401)
        model.vision = TransDexVision().to(device)
    model.contract = frontend_contract()
    return model


def copy_compatible(model, state, *, encoder_prefix):
    current = model.state_dict()
    copied, initialized = [], []
    for name, value in current.items():
        if not name.startswith(encoder_prefix) and name in state and state[name].shape == value.shape:
            current[name] = state[name].to(value)
            copied.append(name)
        else:
            initialized.append(name)
    model.load_state_dict(current, strict=True)
    return dict(copied=copied, initialized=initialized, encoder_prefix=encoder_prefix,
        trainable=[name for name, p in model.named_parameters() if p.requires_grad], frozen=[],
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


def load_frontend(payload, device='cpu', ema=True):
    if payload['contract'] != frontend_contract() or payload['group'] != 'I-HistoryDP':
        raise ValueError('Explicit trained C frontend identity required')
    model = install_frontend(NativePolicy('I-HistoryDP', 24, modality='G00')).to(device)
    model.load_state_dict(payload['ema'] if ema else payload['model'], strict=True)
    return model.eval()


class ForcePointFusion(nn.Module):
    """Five real force queries; FK positions locate regions, not contact points.

    The latest six physical samples span at most three control ticks. Each
    sample retains force, FK, validity and the available RGB-D spatial tokens.
    Learned 64D recurrence is reset only at a true episode boundary.
    """
    def __init__(self):
        super().__init__()
        a = author_classes()
        self.finger_id = nn.Embedding(5, 8)
        self.force_encoder = nn.Sequential(nn.Linear(20, 128), nn.SiLU(), nn.Linear(128, 384))
        self.mini_pointnet = a.MiniPointNet(384, 120)
        self.self_attention_blocks = nn.ModuleList([a.SelfAttentionBlock(384, 6, 512) for _ in range(6)])
        self.cross_attention_blocks = nn.ModuleList([a.CrossAttentionBlock(384, 6, 512) for _ in range(6)])
        self.projection = nn.Linear(384, 64)
        self.memory = nn.GRUCell(64, 64)

    @staticmethod
    def masked_attention(self_block, cross_block, keys, queries, padding):
        # Same author equations/parameters, with the sensor adaptation's
        # explicit key mask (upstream dense arrays have no padding mask).
        attention = self_block.multihead_attn.MultiHead_Attention
        attended, _ = attention(keys, keys, keys, key_padding_mask=padding, need_weights=False)
        keys = self_block.norm1(keys+attended)
        keys = self_block.norm2(keys+self_block.feed_forward(keys))
        keys = torch.where(padding[..., None], 0., keys)
        attention = cross_block.multihead_attn.MultiHead_Attention
        attended, _ = attention(queries, keys, keys, key_padding_mask=padding, need_weights=False)
        queries = cross_block.norm1(queries+attended)
        queries = cross_block.norm1(queries+cross_block.feed_forward(queries))
        return keys, queries

    def forward(self, tactile, valid, state=None, *, return_state=False, return_sequence=False):
        expected = {'force_w_N', 'force_local_N', 'position_base_m', 'rotation_base', 'time_s', 'spatial'}
        if set(tactile) != expected:
            raise ValueError('C fusion requires real force/FK/stamps plus frozen C spatial tokens')
        force = tactile['force_w_N']
        b, steps, fingers, _ = force.shape
        if fingers != 5 or valid.shape != (b, steps) or tactile['spatial'].shape != (b, steps, 2, 384):
            raise ValueError('C five-finger / two-spatial-token contract differs')
        local = tactile['force_local_N']
        position = torch.where(valid[..., None, None], tactile['position_base_m'], 0.)
        magnitude = force.norm(dim=-1, keepdim=True)
        contact = magnitude > .1
        ids = self.finger_id(torch.arange(5, device=force.device))[None, None].expand(b, steps, -1, -1)
        signed_log = lambda x: x.sign()*torch.log1p(x.abs())
        flags = valid[..., None, None].expand(b, steps, 5, 1)
        if steps % 2:
            raise ValueError('C preserves both physical samples of every control tick')
        age_s = tactile['time_s'][:, 1::2].repeat_interleave(2, 1)-tactile['time_s']
        age = age_s.to(force)[..., None, None].expand(b, steps, 5, 1)
        features = torch.cat((signed_log(force), signed_log(local), position, ids,
                              contact.float(), flags.float(), age), -1)
        queries = self.force_encoder(torch.where(flags, features, 0.))
        # Author MiniPointNet pads five observed fingertip regions to120. The
        # explicit measurement-valid mask distinguishes unavailable readings.
        locations = self.mini_pointnet(position.reshape(b*steps, 5, 3)).reshape(b, steps, 1, 384)
        locations = torch.where(valid[..., None, None], locations, 0.)
        spatial = torch.cat((tactile['spatial'], locations), 2)
        history = force.new_zeros(b, 0, 3, 384) if state is None else state['spatial']
        past_valid = torch.zeros(b, 0, dtype=torch.bool, device=force.device) if state is None else state['spatial_valid']
        hidden = force.new_zeros(b, 64) if state is None else state['hidden']
        # The temporal axis is gathered causally before batching attention.
        # Left padding is explicit; it never contains a later physical sample.
        prefix = torch.cat((force.new_zeros(b, 5-history.shape[1], 3, 384), history), 1)
        all_spatial = torch.cat((prefix, spatial), 1)
        prefix_valid = torch.cat((torch.zeros(b, 5-past_valid.shape[1], dtype=torch.bool, device=force.device), past_valid), 1)
        all_valid = torch.cat((prefix_valid, torch.ones(b, steps, dtype=torch.bool, device=force.device)), 1)
        indices = torch.arange(steps, device=force.device)[:, None]+torch.arange(6, device=force.device)[None]
        keys = all_spatial[:, indices].reshape(b*steps, 18, 384)
        padding = (~all_valid[:, indices])[..., None].expand(-1, -1, -1, 3).reshape(b*steps, 18)
        q = queries.reshape(b*steps, 5, 384)
        for self_block, cross_block in zip(self.self_attention_blocks, self.cross_attention_blocks):
            keys, q = self.masked_attention(self_block, cross_block, keys, q, padding)
        features = self.projection(q.mean(1)).reshape(b, steps, 64)
        output = []
        for tick in range(steps):
            hidden = torch.where(valid[:, tick, None], self.memory(features[:, tick], hidden), hidden)
            output.append(hidden)
        next_state = dict(spatial=all_spatial[:, -5:], spatial_valid=all_valid[:, -5:], hidden=hidden)
        result = torch.stack(output, 1) if return_sequence else hidden
        return (result, next_state) if return_state else result


def install_backend(model):
    device = model.robot_mean.device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026111404)
        model.tactile = ForcePointFusion().to(device)
    return model
