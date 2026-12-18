#!/usr/bin/env bash
set -euo pipefail
export DATA_ROOT="${DATA_ROOT:-$HOME/training_data/multisystem/dadras_halvorsen_15e_50m_5p_dadras_lt6p2}"
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_all.sh" "$@"
