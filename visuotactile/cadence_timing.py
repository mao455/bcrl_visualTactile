"""Per-call wall measurements, with batch attribution made explicit."""
import numpy as np


def summarize(rows):
    summaries = {}
    for name, selected in (
        ('all', rows), ('warm', [r for r in rows if r['tick'] >= 12]),
        ('warm_planning', [r for r in rows if r['tick'] >= 12 and r['planning']]),
        ('warm_feedback', [r for r in rows if r['tick'] >= 12 and not r['planning']])):
        summaries[name] = {'ticks': len(selected)}
        for key in ('controller_s', 'dino_s', 'observation_to_next_observation_s'):
            x = np.array([r[key] for r in selected])
            summaries[name][key] = (dict(p50=float(np.median(x)), p95=float(np.percentile(x, 95)),
                maximum=float(x.max()), total=float(x.sum())) if len(x) else None)
    return dict(version='synchronized_cadence_wall_v1', rows=rows, summaries=summaries,
        warmup_ticks=12, synchronization='CUDA synchronize before/after complete controller and shared DINO; after physics/render',
        controller_scope='Current RGB-D through shared DINO, per-role histories/DDIM/backend, to ready action; full active batch wall time attributed to each lane, never sum lanes',
        loop_scope='Observation availability through controller and native physics/render to next observation; includes current resource wait; excludes record serialization and episode initialization/finalization',
        caveat='Synchronous simulation throughput; no asynchronous sensor exposure or real hardware deadline claim; synchronization overhead included')
