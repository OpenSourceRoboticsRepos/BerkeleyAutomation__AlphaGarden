#!/bin/bash
# Fetch the simulator and learning code of the authors' branch IRCA_REPRO (25 Feb 2021) at a fixed commit.
# Usage: fetch_icra_code.sh <folder>
set -euo pipefail
OUT=$1
SHA=0f2e908
SHA_FULL=0f2e908339c062701edb665d50d07a82075a0183
BASE="https://raw.githubusercontent.com/BerkeleyAutomation/AlphaGarden/$SHA_FULL"
FILES="
Learning/constants.py Learning/dataset.py Learning/logger.py Learning/moments.py
Learning/net.py Learning/train.py Learning/trainer.py
Learning/gym_simalphagarden/agenv/simalphagarden/__init__.py
Learning/gym_simalphagarden/agenv/simalphagarden/envs/__init__.py
Learning/gym_simalphagarden/agenv/simalphagarden/envs/simalphagarden_env.py
Learning/gym_simalphagarden/wrapper/wrapperenv/__init__.py
Learning/gym_simalphagarden/wrapper/wrapperenv/wrapper_interface.py
Simulator/simulator/SimAlphaGardenWrapper.py Simulator/simulator/garden.py
Simulator/simulator/garden_state.py Simulator/simulator/logger.py
Simulator/simulator/plant.py Simulator/simulator/plant_presets.py
Simulator/simulator/plant_stage.py Simulator/simulator/plant_type.py
Simulator/simulator/sim_globals.py Simulator/simulator/simulator_params.py
Simulator/simulator/visualizer.py
Simulator/simulator/baselines/analytic_policy.py
Simulator/simulator/baselines/wrapper_analytic_policy.py
"
for f in $FILES; do
    mkdir -p "$OUT/$(dirname "$f")"
    curl -fsSL --retry 5 -o "$OUT/$f" "$BASE/$f"
done
echo "fetched $(echo "$FILES" | wc -w) files of commit $SHA into $OUT"
