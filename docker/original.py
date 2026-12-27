"""Helpers to run the authors' own code of branch IRCA_REPRO without a display. Nothing is changed in their files."""
import os
import tempfile


def use_work_folder():
    """The original writes Coords/ and prune_rate_metrics/ into the current folder."""
    folder = tempfile.mkdtemp(prefix='alphagarden_')
    os.chdir(folder)
    os.makedirs('Coords')
    return folder


def make_env(seed, days=100):
    """The environment of eval_policy.py (init_env), with the image returned instead of saved."""
    from simalphagarden.envs import SimAlphaGardenEnv
    from simulator.SimAlphaGardenWrapper import SimAlphaGardenWrapper
    from simulator.sim_globals import COLS, NUM_PLANTS, PERCENT_NON_PLANT_CENTERS, ROWS
    per_day = int(NUM_PLANTS + PERCENT_NON_PLANT_CENTERS * NUM_PLANTS)
    wrapper = SimAlphaGardenWrapper(per_day * days, ROWS, COLS, 15, 30, 5, 5, step=1, seed=seed)
    types = wrapper.PlantType.num_plant_types
    env = SimAlphaGardenEnv(wrapper, ROWS, COLS, types + 3, 15, 30, 0, 1, 0, ROWS * COLS, types, eval=True)
    return env, per_day


def lookahead(env, step_index, obs, per_day, levels):
    """The loop over prune levels in eval_policy.py / data_collection.py. Returns level, scores."""
    import numpy as np
    from simulator.baselines import wrapper_analytic_policy
    from simulator.sim_globals import NUM_IRR_ACTIONS, PRUNE_DELAY, IRRIGATION_AMOUNT
    w1 = (step_index / per_day - PRUNE_DELAY) / 50
    scores, options = [], []
    for level in levels:
        state = env.get_simulator_state_copy()
        cov, div = wrapper_analytic_policy.wrapperPolicy(
            [], env, env.wrapper_env.rows, env.wrapper_env.cols, step_index, obs, env.get_global_cc_vec(), 15, 30,
            5, 5, 1, 1.0, NUM_IRR_ACTIONS, per_day, state, level, IRRIGATION_AMOUNT, vectorized=False)
        options.append((cov, div))
        scores.append((1 - w1) * cov + w1 * div)
    return levels[int(np.argmax(scores))], np.array(options)
