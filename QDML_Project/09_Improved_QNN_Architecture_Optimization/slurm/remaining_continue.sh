#!/usr/bin/env bash
set -euo pipefail
exec python -B -m automation09.pipeline continue "${1:?phase required}" "${2:?run required}" --task "${3:?task required}"
