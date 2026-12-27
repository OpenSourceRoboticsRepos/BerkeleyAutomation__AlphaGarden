"""Tables of the replication.

Usage: analyze.py placement <folder>
       analyze.py policies <folder of evaluate.py>
       analyze.py demos <folder of test demonstrations> <level-per-day file> <net.npz> ...
"""
import glob
import sys

import numpy as np

RNG = np.random.default_rng(0)
LEVELS = np.array([0.05, 0.1, 0.16, 0.2, 0.3, 0.4])


def interval(x, f=np.mean, n=5000):
    x = np.asarray(x)
    b = [f(x[RNG.integers(0, len(x), len(x))]) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def show(name, x):
    lo, hi = interval(x)
    return f'{name} {np.mean(x):.3f} [{lo:.3f}, {hi:.3f}]'


def placement(folder):
    groups = sorted({'_'.join(f.split('/')[-1].split('_')[:3]) for f in glob.glob(folder + '/p*.npz')})
    for g in groups:
        runs = [np.load(f) for f in sorted(glob.glob(f'{folder}/{g}_*.npz'))]
        print(f'== {g}: {len(runs)} seeds; plants moved by the solver {np.mean([r["info_moved"] for r in runs]):.1f}, '
              f'score {np.mean([r["info_before"] for r in runs]):.4f} -> {np.mean([r["info_after"] for r in runs]):.4f}')
        names = [k for k in ('random', 'inner', 'grid', 'solver', 'authors') if k in runs[0].files]
        for label, a, b in (('days 20-70', 20, 71), ('days 20-50', 20, 51), ('days 0-99', 0, 100)):
            v = {k: np.array([r[k][:, a:b].mean(1) for r in runs]) for k in names}
            for m, metric in enumerate(('coverage', 'diversity', 'mme')):
                line = ', '.join(f'{k} {v[k][:, m].mean():.3f}' for k in names)
                for k in names[1:]:
                    pair = np.stack([v[k][:, m], v['random'][:, m]], 1)
                    lo, hi = interval(pair, lambda q: q[:, 0].mean() / q[:, 1].mean())
                    line += f'; {k}/random {pair[:, 0].mean() / pair[:, 1].mean():.3f} [{lo:.3f}, {hi:.3f}]'
                if 'inner' in names:
                    pair = np.stack([v['solver'][:, m], v['inner'][:, m]], 1)
                    lo, hi = interval(pair, lambda q: q[:, 0].mean() / q[:, 1].mean())
                    line += f'; solver/inner {pair[:, 0].mean() / pair[:, 1].mean():.3f} [{lo:.3f}, {hi:.3f}]'
                line += '; ' + show('solver-grid', v['solver'][:, m] - v['grid'][:, m])
                print(f'{label} {metric}: {line}')


def policies(folder):
    runs = [np.load(f) for f in sorted(glob.glob(folder + '/e*.npz'))]
    names = list(runs[0].files)
    print(len(runs), 'gardens')
    data = {k: np.stack([r[k] for r in runs]) for k in names}      # garden, quantity, day
    for a, b in ((20, 51), (20, 100)):
        print(f'== days {a} to {b - 1}')
        ref = data['variable'][:, :, a:b].mean(2)
        for k in names:
            v = data[k][:, :, a:b].mean(2)
            line = ' '.join(show(n, v[:, i]) for i, n in enumerate(('coverage', 'diversity', 'mme')))
            d = v[:, 2] - ref[:, 2]
            print(f'{k:16s} {line} | {show("mme - variable", d)} {show("|mme - variable|", np.abs(d))} | '
                  f'liters {data[k][:, 3].sum(1).mean() * 1000:.1f} mean level {data[k][:, 4, a:b].mean():.3f}')
        base = np.abs(data['fixed 0.05'][:, 2, a:b].mean(1) - ref[:, 2])
        for k in names:
            if k.startswith('net') or k == 'day':
                print(show(f'{k}: closer to variable than always 5 % by', base - np.abs(data[k][:, 2, a:b].mean(1) - ref[:, 2])))
        for k in ('fixed 0.05', 'fixed 0.15', 'fixed 0.01'):
            print(show(f'variable - {k}, mme', ref[:, 2] - data[k][:, 2, a:b].mean(1)))
    lv = data['variable'][:, 4]
    for a, b in ((20, 51), (51, 71), (71, 100), (20, 100)):
        x = lv[:, a:b].round(3)
        print(f'lookahead levels, days {a}-{b - 1}:', {float(k): round(float(np.mean(x == k)), 3) for k in LEVELS})
    for k in names:
        if k.startswith('net'):
            x = data[k][:, 4, 20:]
            near = np.abs(x[..., None] - LEVELS).argmin(-1)
            print(f'{k}: output 5/50/95 % {np.percentile(x, [5, 50, 95]).round(3)}, nearest level',
                  {float(LEVELS[i]): round(float(np.mean(near == i)), 3) for i in range(6)})


def demos(folder, by_day, nets):
    import torch
    import train_policy as tp
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = tp.Data(folder, device)
    level, day = data.d['level'], data.d['day']
    out = {'constant 5 %': np.full(len(level), 0.05), 'best constant': np.full(len(level), level.mean()),
           'mean level of the day': np.load(by_day)[day - 20]}
    files = [np.load(f) for f in sorted(glob.glob(folder + '/g*.npz'))]
    options = np.concatenate([f['options'][:, :, :2] for f in files])
    value = np.concatenate([f['value'] for f in files])
    for f in nets:
        d = np.load(f)
        net = tp.FastNet(np.zeros((3, 373, 373), np.float32), np.ones((3, 373, 373), np.float32), None, None).to(device)
        net.load_state_dict({k[2:]: torch.from_numpy(d[k]) for k in d.files if k.startswith('w.')})
        net.input_cc_mean, net.input_cc_std = d['cc_mean'], d['cc_std']
        net.input_raw_mean, net.input_raw_std = (d['vec_mean'], d['raw_mean']), (d['vec_std'], d['raw_std'])
        net.set_constants(device)
        out[f.split('/')[-1]] = tp.predict(net, data)
    print(f'{len(level)} days of {len(np.unique(data.d["seed"])) if "seed" in data.d else "?"} gardens, '
          f'share of 5 %: {np.mean(level == 0.05):.3f}')
    same = np.ptp(value, 1) == 0
    print(f'all six levels give exactly the same result (nothing is pruned): {same.mean():.3f} of the days, '
          f'{np.mean(same[level == 0.05]):.3f} of the days with 5 %')
    by = [round(float(same[(day >= a) & (day < a + 10)].mean()), 2) for a in range(20, 100, 10)]
    print('  by decade from day 20:', by, ' share of 5 %:',
          [round(float(np.mean(level[(day >= a) & (day < a + 10)] == 0.05)), 2) for a in range(20, 100, 10)])
    best = value.max(1)
    print(f'gain of the best level over 5 % in the weighted score, days without 5 %: '
          f'median {np.median((best - value[:, 0])[level > 0.05]):.4f}; options shape {options.shape}')
    for sel, name in ((np.ones(len(level), bool), 'days 20-99'), (day <= 50, 'days 20-50')):
        for k, p in out.items():
            s = tp.score(p[sel], level[sel]) if np.ptp(p[sel]) else dict(mse=float(np.mean((p[sel] - level[sel]) ** 2)))
            r2 = 1 - np.mean((p[sel] - level[sel]) ** 2) / np.var(level[sel])
            print(f'{name} {k}: ' + ' '.join(f'{a} {b:.4f}' for a, b in s.items()) + f' R2 {r2:.3f}')


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'placement':
        placement(sys.argv[2])
    elif what == 'policies':
        policies(sys.argv[2])
    else:
        demos(sys.argv[2], sys.argv[3], sys.argv[4:])
