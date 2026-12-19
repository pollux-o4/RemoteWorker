#!/usr/bin/env bash
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python=${REMOTEWORKER_EXPERIMENT_PYTHON:-$(python3 "$script_dir/configuration.py" "$@")}
exec "$python" "$script_dir/run.py" "$@"
