#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data_root="$root/outputs/door_jaka_v2"
episodes=4000 workers=16 epochs=12 smoke=0
while (($#)); do
    case "$1" in
        --data-root) data_root=$(realpath -m -- "${2:?missing data directory}"); shift 2 ;;
        --episodes) episodes=${2:?missing episode count}; shift 2 ;;
        --workers) workers=${2:?missing worker count}; shift 2 ;;
        --epochs) epochs=${2:?missing epoch count}; shift 2 ;;
        --smoke) smoke=1; shift ;;
        *) echo "Unknown argument $1" >&2; exit 2 ;;
    esac
done
cd "$root"
export PYTHONPATH="" MUJOCO_GL="${MUJOCO_GL:-egl}" LP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run="$data_root/full/jaka_v2_wrist_rgbd"
scenes=(door01 door07 door09 door10)
eval_episodes=3 device=cuda
schedule=(--explore-train-episodes 600 --explore-val-episodes 120 --explore-workers 16
          --explore-ratio 0.30 --epoch-windows 200000 --batch-size 64 --compile --num-workers 8
          --max-eval-windows 50000)
if ((smoke)); then
    episodes=6 epochs=1 eval_episodes=1 device=auto
    run+="_smoke"
    scenes=(door01)
    schedule=(--no-explore-cache --epoch-windows 8 --batch-size 2 --num-workers 0 --max-eval-windows 4)
fi
# Native float32 depth plus exploration can exceed the default 120 GB dataset cap.
storage=(--data-root "$data_root" --max-gb 256)
.venv/bin/python -u door_v1.py --jaka-v2 "${storage[@]}" --episodes "$episodes" --workers "$workers"
.venv/bin/python -u door_v1_train.py "${storage[@]}" --camera-mode wrist_rgbd --modality eef_only \
    --sim2real --success-only --paired-actor-weight 0.75 --same-actor-weight 0.25 \
    --multi-lookahead-paired --balance-yaw --xyz-jitter 0.04 --lr 2e-4 "${schedule[@]}" \
    --epochs "$epochs" --finetune-out "$run" --no-sync
for scene in "${scenes[@]}"; do
    ./CEM_Control --checkpoint "$run/best.pt" --scene "$scene" --episodes "$eval_episodes" \
        --seed 3000 --planner actor --device "$device" --report "$run/$scene.json"
done
