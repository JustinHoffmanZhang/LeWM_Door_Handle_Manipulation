#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
export PYTHONPATH="" MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS="${DOOR_CPU_THREADS:-2}" OMP_NUM_THREADS="${DOOR_CPU_THREADS:-2}"

if compgen -G 'outputs/door_jaka_v1/episodes/ep_*.h5' > /dev/null; then
    selected_mode=--jaka-preset
else
    selected_mode=--multi-handle
fi
mode=("$selected_mode")
for arg in "$@"; do
    case "$arg" in
        --jaka-preset|--multi-handle|--legacy)
            selected_mode=$arg
            mode=()
            break
            ;;
    esac
done

augment=()
if [[ $selected_mode != --jaka-preset ]]; then
    augment=(--mirror-augment)
fi

exec .venv/bin/python -u door_v1_train.py "${mode[@]}" --modality eef_only --camera-mode wrist_only \
    --success-only --sim2real "${augment[@]}" --pretrained outputs/door_handles_v2/full/5999d98061bdeb36-v3-s1000/best.pt "$@"
