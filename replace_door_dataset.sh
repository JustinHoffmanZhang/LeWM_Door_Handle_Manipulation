#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec ./create_dataset.sh --multi-handle --replace-old-data --episodes 1000
