# CLAUDE.md

AlphaGardenSim: a simulator of a garden with many plant types (light, water, growth, pruning), and policies to water and
prune it. Paper: "Learning Seed Placements and Automation Policies for Polyculture Farming with Companion Plants" (ICRA 2021).
The repository also holds the software of the real garden (`State-Estimation`, `Actuation`, `Segmentation`, `Center-Tracking`),
which is not used here.

## Two versions of the code

- **This branch (from master, 2022):** `Simulator/simulator/seed_solver.py` (seed placement) and a newer soil and plant model.
- **Branch `IRCA_REPRO` (commit 0f2e908, February 2021):** the pruning policies of the paper. Its `Learning/net.py` has the
  published 18,244 parameters and one output (the prune level). `docker/fetch_icra_code.sh` downloads the needed files.

## Main files

- `Simulator/simulator/garden.py`: one day of the garden (`perform_timestep`), coverage, diversity, entropy with soil (mme).
- `Simulator/simulator/plant_stage.py`, `plant_presets.py`: life of a plant, plant types.
- `Simulator/simulator/baselines/analytic_policy.py`: water and prune decisions for one sector.
- `Simulator/simulator/baselines/wrapper_analytic_policy.py`: lookahead (simulates one day for each prune level).
- `Learning/data_collection.py`, `train.py`, `trainer.py`, `net.py`, `eval_policy.py`: demonstrations, training, evaluation.

## Docker (added by the replication, no upstream file is changed)

- `docker/run_demo.sh`: builds `docker/Dockerfile.demo` and runs `docker/demo.py` on the CPU (PASS/FAIL).
- `docker/Dockerfile.train` and `docker/full_run.sh`: all experiments (NVIDIA GPU for the training).
- `docker/fastgarden.py`, `fastmaster.py`: compiled versions of the two simulators. They draw the same random numbers as the
  originals; `check_fast.py` and `seed_placement.py check` compare them value by value. Run these after any change.
- `docker/seed_placement.py`, `collect.py`, `train_policy.py`, `evaluate.py`, `time_policies.py`, `analyze.py`: experiments.
- `docker/pruning_net.npz`: network trained in this replication (not by the authors).

The numba cache keeps the constants of the simulator it was compiled with: use another `NUMBA_CACHE_DIR` when they change.
