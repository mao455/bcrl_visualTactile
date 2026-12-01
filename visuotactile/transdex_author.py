"""Hash-locked TransDex perception classes, without its robot/action heads.

Only the upstream indentation typo is repaired before AST parsing. Class bodies
are compiled verbatim from the checkout. CUDA pointops is replaced by the same
FPS/KNN/index operations in torch, with a deterministic first point (index 0).
"""
import ast
from functools import lru_cache
import hashlib
from pathlib import Path
import types

import torch
from torch import nn

REVISION = 'a4151879701bfb85a45447fa6d99fea07dd8c7dc'
HASHES = {
    'FusionNetwork.py': 'a89a4b77c419532bae9261429375887f060b5bbb1c7fad3d16b2dab0e52eb34c',
    'transformer.py': '4583ae353a405068667d4dc5f8bf7facace7e883472b05e4e9f813ae93bcce17',
}


class TorchPointOps:
    @staticmethod
    @torch.no_grad()
    def fps(x, k):
        b, n, _ = x.shape
        if n < k:
            raise ValueError('FPS requires at least k real/explicitly padded points')
        distance = x.new_full((b, n), 1e10)
        farthest = torch.zeros(b, dtype=torch.long, device=x.device)
        indices = []
        rows = torch.arange(b, device=x.device)
        for _ in range(k):
            indices.append(farthest)
            center = x[rows, farthest]
            distance = torch.minimum(distance, (x-center[:, None]).square().sum(-1))
            farthest = distance.max(-1).indices
        return x[rows[:, None], torch.stack(indices, 1)]

    @staticmethod
    @torch.no_grad()
    def knn(center, xyz, k):
        distance = torch.cdist(center, xyz)
        values, indices = distance.topk(k, largest=False, sorted=True)
        return indices, values

    @staticmethod
    def index_points(points, indices):
        shape = indices.shape
        result = points.gather(1, indices.reshape(shape[0], -1)[..., None].expand(-1, -1, 3))
        return result.reshape(*shape, 3)


@lru_cache(maxsize=1)
def author_classes():
    from timm.models.layers import DropPath, trunc_normal_
    root = Path(__file__).resolve().parents[1] / 'outputs/third_party/TransDex-a4151879/policy_ws/src/VTFusion/src'
    namespace = dict(torch=torch, nn=nn, DropPath=DropPath, trunc_normal_=trunc_normal_,
                     pointops=TorchPointOps, cprint=lambda *a, **k: None)
    selected = {
        'transformer.py': ('Group', 'Encoder', 'Mlp', 'Attention', 'Block', 'TransformerEncoder'),
        'FusionNetwork.py': ('MiniPointNet', 'MaskPointTransformer', 'PointEncoderXYZRGB',
                             'MultiHeadAttention', 'FeedForward', 'SelfAttentionBlock', 'CrossAttentionBlock'),
    }
    for name, names in selected.items():
        raw = (root/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != HASHES[name]:
            raise ValueError('Author source changed: '+name)
        source = raw.decode()
        if name == 'FusionNetwork.py':
            old = '\n       neighborhood, center = self.group_divider(points)\n'
            if source.count(old) != 1:
                raise ValueError('Author indentation repair no longer uniquely applies')
            source = source.replace(old, '\n        neighborhood, center = self.group_divider(points)\n')
        tree = ast.parse(source, filename=str(root/name))
        nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
        if tuple(n.name for n in nodes) != names:
            raise ValueError('Requested author classes changed')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(root/name), 'exec'), namespace)
    return types.SimpleNamespace(**{n: namespace[n] for names in selected.values() for n in names})
