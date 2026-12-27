---
venue: ICRA
year: 2021
repo: BerkeleyAutomation__AlphaGarden
url: https://github.com/BerkeleyAutomation/AlphaGarden
commit: 66cebfb
paper: "Learning Seed Placements and Automation Policies for Polyculture Farming with Companion Plants"
languages: Python (PyTorch)
ros: none
upstream_docker: "Dockerfile broken (pip install stops at the State-Estimation package)"
replication_files: "CLAUDE.md, docker/ (Dockerfile.demo, Dockerfile.train, run_demo.sh, demo.py, full_run.sh, fetch_icra_code.sh, fastgarden.py, fastmaster.py, check_fast.py, seed_placement.py, collect.py, train_policy.py, evaluate.py, time_policies.py, analyze.py, pruning_net.npz and helpers)"
base_image: "python:3.11-slim-bookworm (demo), pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime (training)"
gpu_required: "optional"
data: "synthetic (the simulator generates everything, as in the paper)"
demo: "simulator check, seed placement, pruning policies with the network trained here, and time per decision, on the CPU"
run_command: "docker/run_demo.sh"
result: partial
result_detail: "Seed placement: +41 % coverage and +2.7 % diversity against random places (abstract: +60 %, +10 %), nearly all of it from the regular grid. Learned pruning: 79 % of the entropy and 84 % of the coverage of the lookahead, and worse than always pruning 5 %, which equals the lookahead. Speed: 211 and 323 times faster than the lookahead with the image drawing, 875 and 1314 times without (abstract: 1000)"
fixes: "pruning code taken from the authors' branch IRCA_REPRO; both simulators compiled with numba and checked value by value; companion matrix taken from a comment, because the released one is zero; one demonstration per day; soil sensor module replaced by a stub"
image_size: 1.44 GB (training image 6.75 GB)
build_minutes: 10
work_minutes: 400
date: "2026-12-27"
---

## Summary

The paper simulates a garden with many plant types. It proposes an algorithm that places the seeds, and a network that learns how strongly to prune
each day from a slow policy that simulates one day ahead (the lookahead).

**The text of the paper was not accessible.** The only copy hosted by an author answers automated requests with 403, and no other open copy was found. The
claims tested here come from its abstract. All other numbers come from later documents of the same group and are marked as such.

- **Seed placement: partly reproduced.** With 20 plants, coverage is 41 % higher than with random places (abstract: 60 %) and diversity 2.7 % higher (abstract:
  10 %). Almost all of this comes from the regular grid on which the algorithm works, not from the choice of neighbours.
- **Learned pruning: not reproduced.** The trained network does worse than the lookahead it imitates. It is no better than a rule that only knows the day.
- **The benchmark does not need a network.** In the period used by the authors (days 20 to 50) the lookahead picks the 5 % level on 99 % of the days.
  "Always 5 %" gives the same garden quality at no cost.
- **Speed: the order of magnitude is right for the network alone** (875 and 1314 times faster). With the drawing of its input image it is 211 and 323.
  A compiled version of the same lookahead takes 4 ms, less than the network with the authors' code.

The training was shorter than the authors' and used fewer gardens, so this does not show that their network failed.

## Repository

Two versions of the code were needed:

- **Branch `IRCA_REPRO`** (0f2e908, February 2021): lookahead, data collection, training. Its `net.py` has exactly the 18,244 parameters given in the T-ASE
  article, and one output, the prune level. No trained pruning network is released.
- **master** (66cebfb): the only version with the seed placement (`seed_solver.py`), on a later soil and plant model.

Documents used for details:

- *T-ASE*: Avigal et al., IEEE T-ASE 2022, "Simulating Polyculture Farming to Learn Automation Policies". The Berkeley report EECS-2022-95 has the same table.
- The abstract of the ICRA paper.

The README contains the MIT licence text; there is no LICENSE file.

The online soil sensor module is not needed for the simulations; it was replaced by a stub, and everything ran without network.

## Steps

1. **Upstream Dockerfile:** `pip install -r requirements.txt` stops with `More than one .egg-info directory found`.
2. **Criterion** written on 2026-12-26 at 20:41, before the evaluated runs. Later addenda are dated; no limit was changed.
3. **Speed of the simulator.** One lookahead decision takes 7 to 19 s, so 1000 gardens would need more than a week. Both simulators were rewritten with numba, with the same
   arithmetic and the same random numbers. Water, plant sizes, health, scores, chosen levels and images are identical to the original: two gardens over 100 days and one over 60 (branch),
   and 20 and 100 plants over 60 and 45 days (master). For this check the original got a fixed order in which overlapping plants drink; in the original that order has no meaning.
4. **Seed placement:** 40 seeds per setting.
5. **Demonstrations:** 1000 gardens for training, 100 for validation, 200 for testing, one demonstration per day from day 20 to 99.
6. **Training** with the published recipe: Adadelta, squared error, batches of 300, rare levels used 8 times by rotations and flips.

| | T-ASE | Seed 0 | Seed 1 |
|---|---|---|---|
| Gardens | 6,500 | 1,000 | 1,000 |
| Demonstrations, without rotations | 520,000 | 80,000 | 80,000 |
| Passes over the data | 55 | 50 | 12 |
| Updates | not given | 37,100 | 8,904 |

   The learning rate falls by 10 % after every two passes (seed 0) or every pass (seed 1). Seed 1 was cut from 25 to 12 passes during the run, for lack of time.
7. **Evaluation** in the simulator on the 200 test gardens, with the same plants and random numbers for all policies.

Hardware: RTX 3080 Laptop (16 GB), 2 CPU cores. Training kept the GPU active for 75 minutes; pauses to limit the temperature added 2.2 hours.

## Result

Metrics as in `garden.py`: **coverage** is the share of the ground hidden by plants, **diversity** the normalised entropy of the visible area over the 10 plant types,
and **entropy with soil** (mme) the same with bare soil as an 11th type. Brackets: 95 % interval over gardens.

### Checks fixed in advance

| Check | Limit | Result | Verdict |
|---|---|---|---|
| A1 Coverage, solver / random | 1.4 to 1.8 | 1.412 [1.362, 1.470] | pass, just |
| A2 Diversity, solver / random | 1.05 to 1.15 | 1.027 [1.023, 1.031] | **fail** |
| A3 Solver better than its own grid with types in random order | above 0 | coverage +0.011 [0.003, 0.019] | pass, tiny effect |
| B1 Entropy of the lookahead above fixed 15 % and 1 % | above 0 | +0.233 and +0.245 | pass |
| B2 Six T-ASE values for lookahead and fixed 15 % | 0.05 | 2 of 6 (the diversities) | **fail** |
| B3 Lookahead picks 5 % on days 20 to 99 | 92 to 98 % | 75.1 % | **fail** |
| C1 Network reaches 90 % of the lookahead (days 20 to 50) | three metrics | coverage 84 %, entropy 79 %, diversity 103 % | **fail** |
| C2 Network's error 20 % below a constant and the day rule | | higher than both | **fail** |
| C3 Network finds the days with 10 % or more | at least 50 %, at most 5 % false | 99 %, but 67 % false | **fail** |
| C4 Network closer to the lookahead than always 5 % (days 20 to 99) | above 0 | 0.005 [-0.005, 0.015] | **fail** |
| D1 Speed, everything included | 1000 | 211 and 323 | **fail** |

C1 to C4 are for seed 0. Seed 1 fails the same checks.

### Seed placement

Setting chosen in advance: 20 plants, two of each type as in the authors' `placement_20.p`, mean over days 20 to 70, fixed 15 % pruning (the default). "Grid" is the solver's own grid with the types
in random order.

| 20 plants, days 20 to 70 | Random | Grid | Solver | Authors' layout |
|---|---|---|---|---|
| Coverage | 0.490 | 0.681 | 0.692 | 0.545 |
| Diversity | 0.923 | 0.949 | 0.948 | 0.929 |

The gain depends on the number of plants, the pruning and the days. The abstract does not say which setting it uses.

| Solver against random | Coverage | Diversity |
|---|---|---|
| **20 plants, days 20 to 70 (set in advance)** | **+41 %** | **+2.7 %** |
| 20 plants, days 20 to 50 | +40 % | +3.5 % |
| 20 plants, days 0 to 99 | +36 % | +3.1 % |
| 20 plants, no pruning, days 20 to 70 | +11 % | +19 % |
| 100 plants, days 20 to 70 | +14 % | +1.5 % |
| 100 plants, days 20 to 50 | +9 % | +1.4 % |
| 100 plants, days 0 to 99 | +12 % | +3.5 % |
| 20 plants, released matrix of zeros, days 20 to 70 | +40 % | +2.8 % |

- **The released solver optimises nothing.** The matrix that says which plants help each other is all zeros on master (`plant_presets.py:90-116`), so every arrangement gets the same score.
  The runs above use the matrix that stands in a comment at line 92, except the last row.
- **The authors' layout** `placement_20.p` is not on a grid, so it does not come from this solver as released. It gives +11 % coverage.
- Random places nearer to the centre (as near as the grid) do not change the result: +38 % (added afterwards).

### Pruning policies

200 test gardens with fast and slow plants, 100 plants each.

| Days 20 to 50 | Coverage | Diversity | Entropy with soil | Entropy in T-ASE |
|---|---|---|---|---|
| No pruning | 0.986 | 0.089 | 0.099 | - |
| Always 1 % | 0.961 | 0.402 | 0.425 | - |
| **Always 5 %** | 0.677 | 0.662 | **0.672** | - |
| Always 15 % | 0.287 | 0.759 | 0.436 | 0.37 |
| Mean level of the day (no network) | 0.674 | 0.663 | 0.671 | - |
| **Lookahead** | 0.675 | 0.664 | **0.669** | 0.55 |
| **Network, seed 0** | 0.564 | 0.687 | **0.531** | 0.53 |
| Network, seed 1 | 0.536 | 0.689 | 0.511 | - |

The equal 0.53 of the network is a coincidence of two different settings: compared with its own lookahead, the network reaches 96 % in T-ASE and 79 % here.

| Days 20 to 99 | Coverage | Diversity | Entropy with soil |
|---|---|---|---|
| Always 5 % | 0.408 | 0.738 | 0.474 |
| Mean level of the day | 0.345 | 0.788 | 0.405 |
| Lookahead | 0.340 | 0.794 | 0.391 |
| Network, seed 0 | 0.281 | 0.806 | 0.318 |
| Network, seed 1 | 0.269 | 0.800 | 0.308 |

- **The lookahead does beat the fixed levels 1 % and 15 %**, the comparison made in T-ASE. That article does not list "always 5 %".
- **Over all days "always 5 %" has a higher entropy than the lookahead.** The lookahead does not maximise this entropy. It maximises a weighted sum of coverage and diversity,
  and after day 70 the weight of coverage is negative (`data_collection.py:59-66` of the branch). T-ASE describes the entropy as the goal.
- **Water** is about 80 l per garden in the code's units, against about 20 l in T-ASE. The branch waters 5 times as much per action as master (0.001 against 0.0002). Were the T-ASE values computed with
  later settings? That would explain part of the failed check B2.

### What the network learned

Error on the 16,000 days of the test gardens (target: the level chosen by the lookahead):

| | Squared error | Correlation |
|---|---|---|
| Always 5 % | 0.0220 | - |
| Best constant | 0.0172 | - |
| Mean level of the day | **0.0128** | 0.505 |
| Network, seed 0 | 0.0208 | 0.513 |
| Network, seed 1 | 0.0178 | 0.529 |

- **The correlation stopped at about 0.51 to 0.53** within the first 10 of 50 passes and did not rise afterwards. The simple day rule reaches 0.505. So the network predicts
  hardly more than what the date alone tells: little pruning before day 50, more afterwards. Whether it uses the image, the plant sizes or something else for this was not tested.
- **Its error is no better than that of a constant.** It answers too high: half of its levels are above 22 %, while the lookahead picks 5 % on 75 % of the days. The published recipe
  shows the rare levels 8 times during training, which pushes the answers up. Such a network prunes too much early on, and the garden loses coverage.
- **Too short a training?** The training error still fell slowly (0.0111 after 10 passes, 0.0097 after 50), while the validation error did not improve. More gardens could still help.
- **The target is hard to learn.** On 33 % of the days nothing is pruned, all six levels give exactly the same result, and the code then takes 5 %. On the days with another choice, the gain over 5 % is
  only 0.006 (median) in the weighted score.

### Speed

Time for one decision (one level for one day), mean of 7 days, one CPU thread, two gardens:

| | Garden 1 | Garden 2 |
|---|---|---|
| Authors' lookahead (copies the garden and simulates one day, for 6 levels) | 7.32 s | 10.75 s |
| Authors' drawing of the garden image | 26 ms | 25 ms |
| Network, including the conversion of its inputs | 8.4 ms | 8.2 ms |
| Compiled lookahead of this replication (same result) | 4.3 ms | 3.7 ms |
| Network on the GPU, including the copy of the inputs | 1.7 ms | 1.7 ms |

| Ratio | Garden 1 | Garden 2 |
|---|---|---|
| **Authors' code**, lookahead / (image + network) (check D1) | 211 | 323 |
| Authors' code, lookahead / network without the image | 875 | 1314 |
| **Compiled code**, lookahead / (fast image + network) | 0.18 | 0.15 |

- T-ASE gives 336.18 s against 0.22 s, a ratio of about 1500. Divided by 30 days this is 11 s and 7 ms, close to the first and third rows. If so, the drawing of the image was not counted.
- **The advantage comes from the slow Python loops of the simulator.** With the same calculation compiled, the lookahead is 6 times faster than the network with its image.

### Differences and possible errors in the code

- **Pruning at the edge.** `enumerate_grid()` treats a bound of 0 as "no bound" (`garden.py:390` in the branch, `:441` in master). A plant within 2 points of the upper or left edge therefore causes every
  visible plant of the garden to be pruned. Without this error (added afterwards) the entropy of the lookahead rises from 0.669 to 0.707, and that of "always 5 %" from 0.672 to 0.707. The placement gain
  changes from 41 % to 39 %.
- **Image in training and use.** Training reads the image as BGR (`dataset.py:24`), while `eval_policy.py:133` passes RGB, and the image of the day before. Evaluated in that way, the network gives 0.525 instead of 0.531.
- **Data collection as released** stores 110 images per day, also before day 20 (`SimAlphaGardenWrapper.py:415`). The 520,000 demonstrations of T-ASE fit one per day, which is what was done here.
- **Germination.** The branch does not pass the germination times of the plant table to the plants (`plant_type.py:56`), so all types germinate after about 3 days. T-ASE gives 9.8 and 25.6 days.
- **Seeds.** The order of the observations comes from an unseeded generator (`SimAlphaGardenWrapper.py:169`), so the original is not repeatable.
- On master `NUM_PLANTS` is 16, but the default layout has 20 plants. The number of steps per day then does not fit; it was set to the real number of plants here.

### Demo

`docker/run_demo.sh`, CPU:

```
[demo] ok   simulator: 22 days and two lookahead decisions equal to the authors' code
[demo] ok   seed placement, 6 gardens of 20 plants, days 20 to 70: coverage random 0.50, grid 0.70, solver 0.70; diversity random 0.92, grid 0.95, solver 0.94
[demo] pruning, 6 gardens, days 20 to 50:  coverage diversity entropy with soil
[demo]      no pruning       0.989     0.062     0.074
[demo]      always 15 %      0.349     0.771     0.524
[demo]      always 5 %       0.768     0.656     0.704
[demo]      lookahead        0.767     0.657     0.704
[demo]      network          0.542     0.720     0.574
[demo] ok   lookahead has more entropy than no pruning and always 15 %
[demo] ok   network has more entropy than no pruning
[demo]      not as in the paper: the network does not reach the lookahead, and always 5 % does as well as the lookahead
[demo] ok   one decision: authors' lookahead 10.5 s, network 11 ms + 26 ms for drawing its image (ratio 288); compiled lookahead 6 ms
[demo] RESULT: PASS
```

The network in the demo was trained in this replication. The first draft of the demo also required 90 % of the lookahead's entropy; this was removed before the first run, because the main experiment had
already shown that it fails (check C1).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BerkeleyAutomation__AlphaGarden.git
cd BerkeleyAutomation__AlphaGarden
docker/run_demo.sh
```

All experiments (NVIDIA GPU with 16 GB, 20 GB of RAM, 25 GB of disk). `<work>` is an empty folder that user 1000 can write to:

```
docker build -f docker/Dockerfile.train -t osrr/berkeleyautomation__alphagarden:train .
docker run --rm --gpus all --memory 20g --shm-size 2g -v <work>:/work osrr/berkeleyautomation__alphagarden:train ./full_run.sh
```

The stages `check`, `placement`, `data`, `train`, `evaluate`, `time` and `edge` can be run one by one by adding their names. On this laptop, with its pauses: about 10 minutes for the placement, 35 for the
data, 3.5 hours for the training and 25 minutes for the rest, plus about an hour for `check`. `full_run.sh` was put together from the commands that were used, and tested with the
finished data, networks and evaluations in place, not from start to end. The stage `check` was run only as separate commands.

## Limitations / notes

- The paper itself could not be read, so its settings (number of plants, days, companion matrix, plant types) are not known. They may differ from those used here.
- The training used about a sixth of the published number of gardens. The two networks differ in both seed and length, so the variation between seeds alone is not known.
- The seed placement was tested in the later simulator of master, which may not be the one of the paper.
- The compiled lookahead shows how the speed comparison depends on the implementation. It is not part of the authors' work.
- The software of the real garden (cameras, segmentation, robot) was not tested.
