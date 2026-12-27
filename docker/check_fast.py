"""Run the authors' simulator and fastgarden.py side by side and compare every value.

Usage: check_fast.py <garden seed> <days> [plain]
The original goes through Python sets when it shares water between plants; their order has no meaning but decides
which plant drinks first. Here the original gets a sorted order so that both can be compared exactly
('plain' leaves the order as it is; then small differences are expected).
"""
import random
import sys
import time

import original

original.use_work_folder()

import numpy as np  # noqa: E402
import simulator.garden as garden_module  # noqa: E402
from simulator.baselines import analytic_policy  # noqa: E402

import fastgarden as fg  # noqa: E402
from garden_image import Painter  # noqa: E402

seed, days = int(sys.argv[1]), int(sys.argv[2])
if 'plain' not in sys.argv:
    garden_module.list = lambda x: sorted(x) if isinstance(x, set) else [*x]

env, per_day = original.make_env(seed, days)
random.seed(seed)
obs = env.reset()
g0 = env.wrapper_env.garden
g0.grid['health'][:] = 0          # np.empty() in the original
fast = fg.Garden(seed, run_seed=seed)
paint = Painter()
worst = dict.fromkeys(['water', 'radius', 'height', 'health', 'type', 'options', 'level', 'image'], 0.0)
t_look = t_day = f_look = f_day = 0.0
levels = []


def note(key, a, b):
    worst[key] = max(worst[key], float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))))


for day in range(days):
    grid = env.wrapper_env.garden
    if day >= 20:
        t = time.time()
        level, options = original.lookahead(env, day * per_day, obs, per_day, fg.PRUNE_LEVELS)
        t_look += time.time() - t
        env.set_prune_rate(level)
        t = time.time()
        fast.rate = fast.choose()
        f_look += time.time() - t
        note('options', options, fast.last_options[0][:, :2])
        note('level', level, fast.rate)
        levels.append(level)
    if day % 10 == 0:
        note('image', env.wrapper_env.get_canopy_image(None, True), paint(fast.plants))
    t = time.time()
    for i in range(per_day):
        action = analytic_policy.policy(day * per_day + i, obs, env.get_global_cc_vec(), 15, 30, 5, 5, 1, 1.0, 1,
                                        per_day, vectorized=False)[0]
        # what env.step() does, without drawing the image 110 times a day
        w = env.wrapper_env
        w.centers_to_execute.append(env.sector)
        w.actions_to_execute.append(action)
        if len(w.actions_to_execute) == per_day:
            w.garden.perform_timestep(sectors=w.centers_to_execute, actions=w.actions_to_execute)
            w.actions_to_execute, w.centers_to_execute = [], []
            w.plant_centers = np.copy(w.plant_centers_original)
            w.non_plant_centers = np.copy(w.non_plant_centers_original)
        obs = env._next_observation()
    t_day += time.time() - t
    t = time.time()
    fast.step()
    f_day += time.time() - t
    ps = [p for d in grid.plants for p in d.values()]
    note('water', grid.grid['water'], fast.water)
    note('health', grid.grid['health'], fast.health)
    note('radius', [p.radius for p in ps], fast.plants['radius'])
    note('height', [p.height for p in ps], fast.plants['height'])
    note('type', np.argmax(grid.get_plant_prob_full(), 2), fast.type_grid())
note('options', grid.coverage, fast.coverage)
note('options', grid.diversity, fast.diversity)
note('options', grid.entropy_1, fast.mme)
print('largest differences:', worst)
print('levels:', levels)
print('coverage of the last day', grid.coverage[-1], fast.coverage[-1])
n = max(1, days - 20)
print(f'seconds per day: original lookahead {t_look / n:.2f}, day {t_day / days:.2f}; '
      f'fast lookahead {f_look / n:.4f}, day {f_day / days:.4f}')
print('RESULT:', 'EQUAL' if max(worst.values()) == 0 else 'DIFFERENT')
