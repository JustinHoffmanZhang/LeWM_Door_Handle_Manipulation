#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
export PYTHONPATH="" MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS="${DOOR_CPU_THREADS:-2}" OMP_NUM_THREADS="${DOOR_CPU_THREADS:-2}"
exec .venv/bin/python -u door_v1_train.py "$@"
