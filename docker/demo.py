"""Short demonstration on the CPU. Every part runs in its own process, because two versions of the simulator are used.

1. The authors' simulator and the fast version used for the experiments give the same garden, value by value.
2. Seed placement: the solver's layout against random places.
3. Pruning policies on gardens that were not used for training.
4. Time for one decision: the authors' lookahead against the network.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.path.join(HERE, 'pruning_net.npz')
passed = []


def call(script, *args):
    r = subprocess.run([sys.executable, os.path.join(HERE, script), *map(str, args)], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True, check=False)
    if r.returncode:
        print(r.stderr[-2000:])
        raise SystemExit(f'[demo] RESULT: FAIL ({script})')
    return r.stdout


def judge(ok, text):
    passed.append(bool(ok))
    print(f'[demo] {"ok  " if ok else "FAIL"} {text}', flush=True)


work = tempfile.mkdtemp(prefix='demo_')
out = call('check_fast.py', 1, 22)
judge('RESULT: EQUAL' in out, 'simulator: 22 days and two lookahead decisions equal to the authors\' code')

call('seed_placement.py', work + '/placement', 20, 'on', 'ba', 500, 6, 2)
runs = [np.load(f'{work}/placement/p20_on_ba_{s}.npz') for s in range(500, 506)]
cov, div = ({k: np.mean([r[k][i, 20:71] for r in runs]) for k in ('random', 'grid', 'solver')} for i in (0, 1))
judge(cov['solver'] > cov['random'], 'seed placement, 6 gardens of 20 plants, days 20 to 70: coverage '
      + ', '.join(f'{k} {v:.2f}' for k, v in cov.items()) + '; diversity ' + ', '.join(f'{k} {v:.2f}' for k, v in div.items()))

call('evaluate.py', work + '/policies', 400000, 6, 2, '-', NET)
runs = [np.load(f'{work}/policies/e{s:06d}.npz') for s in range(400000, 400006)]
score = {k: np.mean([r[k][:3, 20:51].mean(1) for r in runs], 0) for k in runs[0].files}
print('[demo] pruning, 6 gardens, days 20 to 50:  coverage diversity entropy with soil')
for name, key in (('no pruning', 'none'), ('always 15 %', 'fixed 0.15'), ('always 5 %', 'fixed 0.05'),
                  ('lookahead', 'variable'), ('network', 'net 0')):
    print(f'[demo]      {name:12s} ' + ' '.join(f'{v:9.3f}' for v in score[key]))
judge(score['variable'][2] > max(score['fixed 0.15'][2], score['none'][2]),
      'lookahead has more entropy than no pruning and always 15 %')
judge(score['net 0'][2] > score['none'][2], 'network has more entropy than no pruning')
print('[demo]      not as in the paper: the network does not reach the lookahead, and always 5 % does as well as the lookahead')

call('time_policies.py', NET, work + '/time.json', 400000, 20)
t = json.load(open(work + '/time.json'))['mean']
judge(t['ratio_with_image'] > 100, f'one decision: authors\' lookahead {t["original_lookahead"]:.1f} s, network '
      f'{1000 * t["network_with_inputs"]:.0f} ms + {1000 * t["original_image"]:.0f} ms for drawing its image '
      f'(ratio {t["ratio_with_image"]:.0f}); compiled lookahead {1000 * t["fast_lookahead"]:.0f} ms')
print('[demo] RESULT:', 'PASS' if all(passed) else 'FAIL')
sys.exit(not all(passed))
