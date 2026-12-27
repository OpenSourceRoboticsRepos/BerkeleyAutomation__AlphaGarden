"""Time per decision (one prune level for one day) of the lookahead and of the network, in one process with one thread.

Usage: time_policies.py <net.npz> <out.json> [<garden seed> [<last day>]]
CPU seconds of the process are counted, so waiting does not count. The GPU row uses the wall clock.
"""
import json
import os
import random
import sys
import time

net_file, out_file = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 900000
last = int(sys.argv[4]) if len(sys.argv) > 4 else 50

import original  # noqa: E402

net_file, out_file = os.path.abspath(net_file), os.path.abspath(out_file)
original.use_work_folder()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import fastgarden as fg  # noqa: E402
import policy_net  # noqa: E402
from garden_image import Painter  # noqa: E402
from simulator.baselines import analytic_policy  # noqa: E402

torch.set_num_threads(1)
net = policy_net.load(net_file)
env, per_day = original.make_env(seed)
random.seed(seed)
obs = env.reset()
fast = fg.Garden(seed, run_seed=seed)
paint = Painter()
fast.choose()       # compile before timing
times = {k: [] for k in ('original_lookahead', 'original_image', 'network_with_inputs', 'fast_lookahead', 'fast_image')}


def clock(name, f):
    t = time.process_time()
    r = f()
    times[name].append(time.process_time() - t)
    return r


def ask(image):
    """What evaluate_learned_policy_serial does with an image and an observation"""
    x = torch.from_numpy(np.expand_dims(np.transpose(image, (2, 0, 1)), 0).copy()).float()
    raw = torch.from_numpy(np.expand_dims(np.transpose(obs[2], (2, 0, 1)), 0)).float()
    cover = torch.from_numpy(np.transpose(env.get_global_cc_vec(), (1, 0))).float()
    with torch.no_grad():
        return net((x, raw, cover)).item(), (x, raw, cover)


for day in range(last + 1):
    if day >= 20 and day % 5 == 0:
        clock('original_lookahead', lambda: original.lookahead(env, day * per_day, obs, per_day, fg.PRUNE_LEVELS))
        image = clock('original_image', lambda: env.wrapper_env.get_canopy_image(None, True))
        level, x = clock('network_with_inputs', lambda: ask(image))
        clock('fast_lookahead', fast.choose)
        clock('fast_image', lambda: paint(fast.plants))
        print(day, {k: round(v[-1], 5) for k, v in times.items()}, flush=True)
    for i in range(per_day):
        w = env.wrapper_env
        action = analytic_policy.policy(day * per_day + i, obs, env.get_global_cc_vec(), 15, 30, 5, 5, 1, 1.0, 1,
                                        per_day, vectorized=False)[0]
        w.centers_to_execute.append(env.sector)
        w.actions_to_execute.append(action)
        if len(w.actions_to_execute) == per_day:
            w.garden.perform_timestep(sectors=w.centers_to_execute, actions=w.actions_to_execute)
            w.actions_to_execute, w.centers_to_execute = [], []
            w.plant_centers = np.copy(w.plant_centers_original)
            w.non_plant_centers = np.copy(w.non_plant_centers_original)
        obs = env._next_observation()
    fast.step()

if torch.cuda.is_available():
    gpu = policy_net.load(net_file, 'cuda')
    for n in range(30):
        t = time.perf_counter()
        with torch.no_grad():
            gpu(tuple(v.cuda() for v in x)).item()
        if n >= 10:
            times.setdefault('network_gpu', []).append(time.perf_counter() - t)
mean = {k: float(np.mean(v)) for k, v in times.items()}
mean['ratio_with_image'] = mean['original_lookahead'] / (mean['original_image'] + mean['network_with_inputs'])
mean['ratio_network_only'] = mean['original_lookahead'] / mean['network_with_inputs']
mean['ratio_fast_lookahead'] = mean['fast_lookahead'] / (mean['fast_image'] + mean['network_with_inputs'])
json.dump(dict(mean=mean, all=times), open(out_file, 'w'), indent=1)
print(json.dumps(mean, indent=1))
