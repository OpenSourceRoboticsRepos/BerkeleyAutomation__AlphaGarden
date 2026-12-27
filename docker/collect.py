"""Demonstrations of the lookahead policy (Variable Pruning) on fast/slow gardens, one per day from day 20.

Usage: collect.py <out folder> <first seed> <number of gardens> <processes>
Files hold 25 gardens each. Existing files are kept, so the script can be started again.
The network looks at every 4th pixel of the image only (F.interpolate, 0.25), so only these are stored, together with the
sums needed for the mean and standard deviation of the full image (moments.py).
"""
import multiprocessing as mp
import os
import sys

import numpy as np

import fastgarden as fg
from garden_image import Painter

CHUNK, DAYS = 25, 100
_painter = None


def eight(a):
    """The 8 rotations and flips of data_aug.py, of an array with rows and columns first."""
    out = []
    for flip in (False, True):
        for k in range(4):
            r = np.rot90(a, k)
            out.append(np.fliplr(r) if flip else r)
    return out


def small(image):
    return image[:372:4, :372:4]


def chunk(job):
    global _painter
    path, seeds = job
    if os.path.exists(path):
        return path
    _painter = _painter or Painter()
    keep = {k: [] for k in ('seed', 'day', 'level', 'options', 'value', 'state', 'water', 'cover', 'image', 'images8')}
    sums = np.zeros((2, 373, 373, 3))
    curves = []
    for seed in seeds:
        g = fg.Garden(seed, run_seed=seed)
        while g.day < DAYS:
            if g.day >= fg.PRUNE_DELAY:
                g.rate = g.choose()
                image = _painter(g.plants)[..., ::-1]        # BGR, as cv2.imread gives it in dataset.py
                keep['seed'].append(seed)
                keep['day'].append(g.day)
                keep['level'].append(g.rate)
                keep['options'].append(g.last_options[0])
                keep['value'].append(g.last_options[1])
                keep['state'].append(g.type_grid() * 4 + g.health.astype(np.uint8))
                keep['water'].append(g.water.astype(np.float16))
                keep['cover'].append(g.cover_with_soil())
                keep['image'].append(small(image))
                versions = eight(image) if g.rate != 0.05 else [image]
                for v in versions:
                    v = v.astype(np.float64)
                    sums[0] += v
                    sums[1] += v * v
                if g.rate != 0.05:
                    keep['images8'].append(np.stack([small(v) for v in versions]))
            g.step()
        curves.append([g.coverage, g.diversity, g.mme])
    out = {k: np.array(v) for k, v in keep.items()}
    np.savez(path + '.tmp.npz', sums=sums, curves=np.array(curves), **out)
    os.rename(path + '.tmp.npz', path)
    return path


if __name__ == '__main__':
    folder, first, number, procs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(folder, exist_ok=True)
    jobs = [(f'{folder}/g{s:06d}.npz', range(s, s + CHUNK)) for s in range(first, first + number, CHUNK)]
    with mp.get_context('spawn').Pool(procs) as pool:
        for n, p in enumerate(pool.imap_unordered(chunk, jobs), 1):
            print(f'{n}/{len(jobs)} {p}', flush=True)
