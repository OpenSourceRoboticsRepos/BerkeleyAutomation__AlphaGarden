#!/bin/bash
# All experiments of the replication. Runs inside the image of docker/Dockerfile.train, with a folder mounted at /work:
#   docker run --rm --gpus all --memory 20g --shm-size 2g -v <work>:/work <image> ./full_run.sh [stage ...]
# Stages: check placement data train evaluate time edge (default: all). Finished files are kept, so a stage can be started again.
# PROCS (default 2) = simulator processes.
set -euo pipefail
cd /opt/replication
W=/work
P=${PROCS:-2}
export NUMBA_CACHE_DIR=$W/numba
[ $# -gt 0 ] || set -- check placement data train evaluate time edge
for stage in "$@"; do
    echo "== $stage $(date '+%F %T')"
    case $stage in
    check)
        python check_fast.py 1 100
        python seed_placement.py check 20 5 60
        python seed_placement.py check 100 6 45 ;;
    placement)
        python seed_placement.py $W/placement 20 on ba 0 40 "$P"
        python seed_placement.py $W/placement 20 off ba 0 40 "$P"
        python seed_placement.py $W/placement 20 on i 0 40 "$P"
        python seed_placement.py $W/placement 100 on ba 0 40 "$P"
        python analyze.py placement $W/placement ;;
    data)
        python collect.py $W/val 200000 100 "$P"
        python collect.py $W/train 100000 1000 "$P"
        python collect.py $W/test 300000 200 "$P" ;;
    train)
        [ -e $W/nets/net_0.npz ] || python train_policy.py --data $W/train --val $W/val --out $W/nets --seed 0 --epochs 25 --passes 2
        [ -e $W/nets/net_1.npz ] || python train_policy.py --data $W/train --val $W/val --out $W/nets --seed 1 --epochs 12 --passes 1
        python pack_network.py $W/nets/net_0.npz $W/pruning_net.npz ;;
    evaluate)
        python day_levels.py $W/train $W/day_levels.npy
        python analyze.py demos $W/test $W/day_levels.npy $W/nets/net_0.npz $W/nets/net_1.npz
        python evaluate.py $W/eval 300000 200 "$P" $W/day_levels.npy $W/nets/net_0.npz $W/nets/net_1.npz
        python analyze.py policies $W/eval ;;
    time)
        python time_policies.py $W/nets/net_0.npz $W/time.json ;;
    edge)       # without the error that prunes the whole garden for plants at the upper or left edge
        FIX_EDGE=1 python seed_placement.py $W/placement_fixed 20 on ba 0 40 "$P"
        python analyze.py placement $W/placement_fixed
        FIX_EDGE=1 NUMBA_CACHE_DIR=$W/numba_fixed python evaluate.py $W/eval_fixed 300000 200 "$P" -
        python analyze.py policies $W/eval_fixed ;;
    *)
        echo "unknown stage $stage"; exit 1 ;;
    esac
done
