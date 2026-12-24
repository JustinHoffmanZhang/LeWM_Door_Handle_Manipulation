#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="" MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS="${DOOR_CPU_THREADS:-2}" OMP_NUM_THREADS="${DOOR_CPU_THREADS:-2}"

if compgen -G "$root/outputs/door_jaka_v1/episodes/ep_*.h5" > /dev/null; then
    selected_mode=--jaka-preset
else
    selected_mode=--multi-handle
fi
mode=("$selected_mode")
rgbd=0
for arg in "$@"; do
    case "$arg" in
        --data-root|--data-root=*)
            if (( ${#mode[@]} )); then selected_mode=--jaka-preset; fi
            mode=()
            ;;
        --jaka-preset|--jaka|--jaka-v2|--multi-handle|--legacy)
            selected_mode=$arg
            mode=()
            ;;
        wrist_rgbd|--camera-mode=wrist_rgbd) rgbd=1 ;;
    esac
done

augment=()
if [[ $selected_mode == --multi-handle || $selected_mode == --legacy ]]; then
    augment=(--mirror-augment)
fi

camera=(--camera-mode wrist_only --pretrained "$root"/outputs/door_handles_v2/full/5999d98061bdeb36-v3-s1000/best.pt)
if [[ $selected_mode == --jaka-v2 || $rgbd == 1 ]]; then
    camera=(--camera-mode wrist_rgbd)
fi
exec "$root/.venv/bin/python" -u "$root"/door_v1_train.py "${mode[@]}" --modality eef_only "${camera[@]}" \
    --success-only --sim2real "${augment[@]}" "$@"
