#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="" MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS="${DOOR_CPU_THREADS:-1}" OMP_NUM_THREADS="${DOOR_CPU_THREADS:-1}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"

mode=(--jaka-preset)
for arg in "$@"; do
    case "$arg" in
        --jaka-preset|--jaka|--jaka-v2|--multi-handle|--legacy)
            mode=()
            ;;
        wrist_rgbd|--camera-mode=wrist_rgbd) rgbd=1 ;;
    esac
done

workers=$(nproc)
if (( workers > 16 )); then
    workers=16
fi
exec "$root/.venv/bin/python" -u "$root"/door_v1.py "${mode[@]}" --episodes 800 --workers "$workers" "$@"
