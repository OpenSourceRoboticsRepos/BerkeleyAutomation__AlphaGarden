"""Run all pruning policies on the same test gardens.

Usage: evaluate.py <out folder> <first seed> <number of gardens> <processes> <level-per-day file> [<net.npz> ...]
Files of finished gardens are kept, so the script can be started again.
"""
import multiprocessing as mp
import os
import sys

import numpy as np

import fastgarden as fg
from garden_image import Painter

DAYS = 100
_state = {}


def run(seed, policy, nets, by_day, painter):
    g = fg.Garden(seed, run_seed=seed)
    levels, before = [], None
    while g.day < DAYS:
        day = g.day
        if policy.startswith('fixed'):
            g.rate = float(policy.split()[1])
        elif day >= fg.PRUNE_DELAY:
            if policy == 'variable':
                g.rate = g.choose()
            elif policy == 'day':
                g.rate = float(by_day[day - fg.PRUNE_DELAY])
            elif policy.startswith('net'):
                import torch
                import policy_net
                image = painter(g.plants)
                if policy.endswith('released'):     # eval_policy.py: image of the day before, RGB instead of BGR
                    x = policy_net.inputs(before, g)
                else:
                    x = policy_net.inputs(image[..., ::-1], g)
                with torch.no_grad():
                    g.rate = min(1.0, max(0.0, nets[int(policy.split()[1])](x).item()))
        if policy.endswith('released') and day >= fg.PRUNE_DELAY - 1:
            before = painter(g.plants)
        levels.append(g.rate)
        g.step('water' if policy == 'none' else 'analytic')
    return np.array(g.coverage), np.array(g.diversity), np.array(g.mme), np.array(g.water_use), np.array(levels)


def garden(job):
    folder, seed, by_day_file, net_files = job
    path = f'{folder}/e{seed:06d}.npz'
    old = dict(np.load(path)) if os.path.exists(path) else {}
    if not _state:
        import torch
        import policy_net
        torch.set_num_threads(1)
        _state['nets'] = [policy_net.load(f) for f in net_files]
        _state['painter'] = Painter()
        _state['by_day'] = np.load(by_day_file) if by_day_file != '-' else None
    policies = ['none', 'fixed 0.01', 'fixed 0.05', 'fixed 0.15', 'variable']
    if _state['by_day'] is not None:
        policies.append('day')
    for n in range(len(net_files)):
        policies += [f'net {n}', f'net {n} released'][:2 if n == 0 else 1]
    new = [p for p in policies if p not in old]
    for p in new:
        old[p] = np.stack(run(seed, p, _state['nets'], _state['by_day'], _state['painter']))
    if new:
        np.savez(path + '.tmp.npz', **old)
        os.rename(path + '.tmp.npz', path)
    return seed


if __name__ == '__main__':
    out, first, number, procs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(out, exist_ok=True)
    jobs = [(out, s, sys.argv[5], sys.argv[6:]) for s in range(first, first + number)]
    with mp.get_context('spawn').Pool(procs) as pool:
        for n, s in enumerate(pool.imap_unordered(garden, jobs), 1):
            if n % 10 == 0 or n == len(jobs):
                print(f'{n}/{len(jobs)} gardens', flush=True)
