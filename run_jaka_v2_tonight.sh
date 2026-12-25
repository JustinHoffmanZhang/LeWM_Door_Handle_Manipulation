#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
jaka_root="$root/outputs/door_jaka_zu5_v2"
panda_root=""
episodes=1000 workers=16 epochs=18 smoke=0
while (($#)); do
    case "$1" in
        --data-root) jaka_root=$(realpath -m -- "${2:?missing data directory}"); shift 2 ;;
        --panda-root) panda_root=$(realpath -m -- "${2:?missing Panda directory}"); shift 2 ;;
        --episodes) episodes=${2:?missing episode count per robot}; shift 2 ;;
        --workers) workers=${2:?missing worker count}; shift 2 ;;
        --epochs) epochs=${2:?missing epoch count}; shift 2 ;;
        --smoke) smoke=1; shift ;;
        *) echo "Unknown argument $1" >&2; exit 2 ;;
    esac
done
if [[ -z "$panda_root" ]]; then
    panda_root="$root/outputs/door_panda_v2"
    if [[ "$jaka_root" != "$root/outputs/door_jaka_zu5_v2" ]]; then
        panda_root="${jaka_root}_panda"
    fi
fi
cd "$root"
export PYTHONPATH="" MUJOCO_GL="${MUJOCO_GL:-egl}" LP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
scenes=(door01 door07 door09 door10)
eval_episodes=3 device=cuda
# Collection quality flags exclude failed demonstrations. Keep perturbation
# trajectories for dynamics training even if recovery timed out.
schedule=(--explore-train-episodes 200 --explore-val-episodes 40 --explore-workers "$workers"
          --explore-ratio 0.20 --epoch-windows 200000 --batch-size 64 --compile --num-workers 8
          --max-eval-windows 50000 --max-force-filter 42)
eval_options=()
if ((smoke)); then
    episodes=3 epochs=1 eval_episodes=1 device=auto
    jaka_root+="_smoke"
    panda_root+="_smoke"
    scenes=(door01)
    schedule=(--no-explore-cache --epoch-windows 8 --batch-size 2 --num-workers 0 --max-eval-windows 4)
    eval_options=(--steps 8)
fi
run="$jaka_root/full/cross_wrist_rgbd"
robots=(JakaZu5 Panda)
roots=("$jaka_root" "$panda_root")
for i in "${!robots[@]}"; do
    .venv/bin/python -u door_v1.py --jaka-v2 --robot "${robots[i]}" --quality-filter \
        --data-root "${roots[i]}" --max-gb 256 --episodes "$episodes" --workers "$workers"
done
.venv/bin/python -u door_v1_train.py --data-root "$jaka_root" --extra-data-root "$panda_root" --max-gb 256 \
    --camera-mode wrist_rgbd --modality eef_only --sim2real --balance-robot --balance-yaw \
    --cross-embodiment-prob 0.10 --align-weight 0.5 --paired-actor-weight 0.35 --same-actor-weight 0.50 \
    --multi-lookahead-paired --xyz-jitter 0.004 --lr 2e-4 "${schedule[@]}" \
    --epochs "$epochs" --finetune-out "$run" --no-sync
for i in "${!robots[@]}"; do
    for scene in "${scenes[@]}"; do
        ./CEM_Control --checkpoint "$run/best.pt" --robot "${robots[i]}" --reference-root "${roots[i]}" \
            --scene "$scene" --episodes "$eval_episodes" --safety-abort "${eval_options[@]}" \
            --seed 3000 --planner actor --device "$device" --report "$run/${robots[i]}_$scene.json"
    done
done
