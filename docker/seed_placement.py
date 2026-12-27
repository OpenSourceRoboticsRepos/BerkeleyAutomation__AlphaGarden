"""Seed placement: the repository's solver (seed_solver.py) against random places, in the simulator of the master branch.

Usage: seed_placement.py check <plants> <seed> <days>
       seed_placement.py <out folder> <plants> <companions: on|off> <policy: ba|i> <first seed> <number> <processes>
Layouts: random  same plants at random places of the garden (randomize_seed_coords in plant_type.py)
         grid    the solver's grid, types in random order
         solver  the solver's result
         inner   random places, but not nearer to the edge than the solver's grid (added after the first results)
         authors Learning/placement_20.p (only with 20 plants)
The released matrix PLANTS_RELATION is all zeros. 'on' uses the matrix that stands in a comment just above it.
"""
import contextlib
import io
import multiprocessing as mp
import os
import pickle
import re
import sys
import tempfile

import numpy as np

MASTER = os.environ.get('ALPHAGARDEN_MASTER', '/opt/master')
DAYS = 100


def commented_matrix(path):
    """The commented-out PLANTS_RELATION of plant_presets.py as nested dictionary."""
    rows = {}
    for line in open(path):
        m = re.match(r'#\s+"(\w+)":\s*\{(.*)\}', line)
        if m:
            row = {}
            for name, value in re.findall(r'"(\w+)":\s*(-?[\w.]+)', m.group(2)):
                row[name] = 0.0 if value == 'SRV' else float(value)
            rows[m.group(1)] = row
    return rows


def setup(plants, companions):
    """Import the master simulator with the wanted number of plants."""
    os.chdir(tempfile.mkdtemp(prefix='placement_'))
    os.makedirs('data_img')
    os.environ['NUMBA_CACHE_DIR'] = os.getcwd()     # the constants differ from the ICRA branch
    sys.path[:0] = [MASTER + '/Simulator', MASTER + '/Simulator/simulator', MASTER + '/Learning',
                    MASTER + '/Learning/gym_simalphagarden/agenv', MASTER + '/Learning/gym_simalphagarden/wrapper']
    import simulator.sim_globals as sg
    sg.NUM_PLANTS = plants
    import simulator.garden as garden
    garden.save_sectors = garden.save_water_grid = lambda *a, **k: None      # these only write files
    from simulator import plant_presets, plant_type
    matrix = commented_matrix(MASTER + '/Simulator/simulator/plant_presets.py')
    if len(matrix) != 10 or any(len(r) != 10 for r in matrix.values()):
        raise RuntimeError('matrix not found')
    if companions == 'on':
        plant_type.PLANTS_RELATION.update(matrix)
    import seed_solver
    names = list(plant_presets.PLANT_TYPES)
    m = np.array([[plant_type.PLANTS_RELATION[a][b] for b in names] for a in names])

    def scores(points, labels, n):
        """compute_scores of seed_solver.py without the Python loops"""
        d2 = ((points[:, None] - points[None]) ** 2).sum(2)
        a = -(m[np.ix_(labels, labels)] / (d2 + 1e-5)) * (1.0 - np.eye(n))
        return a.sum()

    seed_solver.PLANTS_RELATION = plant_type.PLANTS_RELATION
    rng = np.random.RandomState(0)
    pts, lab = rng.rand(plants, 2) * 100, rng.randint(0, 10, plants)
    if not np.isclose(scores(pts, lab, plants), seed_solver.compute_scores(pts, lab, plants)):
        raise RuntimeError('score differs from the original')
    seed_solver.compute_scores = scores
    return seed_solver, scores


def prepare(layout, seed):
    """New maximum radii for this seed (drawn at import in the original) and the layout file."""
    from simulator import plant_presets
    rng = np.random.RandomState(seed)
    for name, (mean, std) in plant_presets.MAX_RADIUS.items():
        plant_presets.PLANT_TYPES[name]['r_max'] = max(1, rng.normal(mean, std))
    with open('layout.p', 'wb') as f:
        pickle.dump([layout[0], layout[1]], f)
    return layout[2]


def simulate(layout, policy_name, seed, plants):
    from fastmaster import MasterGarden
    g = MasterGarden(seed, seed, 'layout.p', prepare(layout, seed))
    for _ in range(DAYS):
        g.step(policy_name)
    return np.array([g.coverage, g.diversity, g.mme])


def simulate_original(layout, policy_name, seed, plants, days):
    """The same with the authors' code; returns also the final state."""
    from simulator.baselines import analytic_policy
    from simalphagarden.envs import SimAlphaGardenEnv
    from simulator.SimAlphaGardenWrapper import SimAlphaGardenWrapper
    scatter = prepare(layout, seed)
    w = SimAlphaGardenWrapper(DAYS * 1000, 150, 150, 15, 30, 5, 5, seed=seed, randomize_seed_coords=scatter,
                              plant_seed_config_file_path='layout.p')
    env = SimAlphaGardenEnv(w, 150, 150, 13, 15, 30, 0, 1, 0, 22500, 10, eval=True)
    import random
    random.seed(seed)
    per_day = int(plants + 0.1 * plants)
    obs = env.reset()
    w.garden.grid['health'][:] = 0
    for day in range(days):
        for i in range(per_day):
            if policy_name == 'i':
                action = 1
            else:
                action = analytic_policy.policy(day * per_day + i, obs, env.get_global_cc_vec(), 15, 30, 5, 5, 1, 1.0,
                                                1, per_day, vectorized=False)[0]
            w.centers_to_execute.append(env.sector)
            w.actions_to_execute.append(action)
            if len(w.actions_to_execute) == per_day:
                w.garden.perform_timestep(sectors=w.centers_to_execute, actions=w.actions_to_execute)
                w.actions_to_execute, w.centers_to_execute = [], []
                w.plant_centers = np.copy(w.plant_centers_original)
                w.non_plant_centers = np.copy(w.non_plant_centers_original)
            obs = env._next_observation()
    g = w.garden
    return g


def layouts(solver, scores, plants, seed):
    labels = np.repeat(np.arange(10), plants // 10)
    np.random.RandomState(1000 + seed).shuffle(labels)
    points, solved, score = solver.find_labels(plants, labels, seed)
    out = {'random': (labels, points * 1.5, True), 'grid': (labels, points * 1.5, False),
           'solver': (solved, points * 1.5, False)}
    free = np.random.RandomState(2000 + seed).permutation(136 * 136)[:plants]      # random, 7 to 142 like the grid
    out['inner'] = labels, np.stack([free // 136 + 7, free % 136 + 7], 1), False
    info = dict(before=scores(points, labels, plants), after=score, moved=int(np.sum(solved != labels)))
    if plants == 20:
        with open(MASTER + '/Learning/placement_20.p', 'rb') as f:
            lab, pts = pickle.load(f)
        out['authors'] = lab, pts, False
    return out, info


_solver = {}


def trial(job):
    folder, plants, companions, policy, seed = job
    path = f'{folder}/p{plants}_{companions}_{policy}_{seed:03d}.npz'
    if os.path.exists(path):
        return path, 'kept'
    if not _solver:
        _solver['s'] = setup(plants, companions)
    with contextlib.redirect_stdout(io.StringIO()):
        todo, info = layouts(*_solver['s'], plants, seed)
        out = {k: simulate(v, policy, seed, plants) for k, v in todo.items()}
    np.savez(path + '.tmp.npz', **out, **{'info_' + k: v for k, v in info.items()})
    os.rename(path + '.tmp.npz', path)
    return path, info


def check(plants, seed, days):
    """Compare fastmaster.py with the authors' simulator."""
    solver, scores = setup(plants, 'on')
    import simulator.garden as garden_module
    from fastmaster import MasterGarden
    garden_module.list = lambda x: sorted(x) if isinstance(x, set) else [*x]     # see check_fast.py
    with contextlib.redirect_stdout(io.StringIO()):
        todo, _ = layouts(solver, scores, plants, seed)
        worst = {}
        for name in ('random', 'solver'):
            g = simulate_original(todo[name], 'ba', seed, plants, days)
            f = MasterGarden(seed, seed, 'layout.p', prepare(todo[name], seed))
            for _ in range(days):
                f.step()
            ps = [p for d in g.plants for p in d.values()]
            pairs = dict(water=(g.grid['water'], f.water), health=(g.grid['health'], f.health),
                         radius=([p.radius for p in ps], f.plants['radius']), coverage=(g.coverage, f.coverage),
                         diversity=(g.diversity, f.diversity), mme=(g.mme1, f.mme))
            worst[name] = {k: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
                           for k, (a, b) in pairs.items()}
    print('largest differences', worst)
    print('RESULT:', 'EQUAL' if max(max(v.values()) for v in worst.values()) == 0 else 'DIFFERENT')


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
        sys.exit()
    folder, n, comp, pol, first, number, procs = sys.argv[1:8]
    folder = os.path.abspath(folder)
    os.makedirs(folder, exist_ok=True)
    jobs = [(folder, int(n), comp, pol, s) for s in range(int(first), int(first) + int(number))]
    with mp.get_context('spawn').Pool(int(procs)) as pool:
        for r in pool.imap_unordered(trial, jobs):
            print(*r, flush=True)
