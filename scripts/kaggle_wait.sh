#!/usr/bin/env bash
# kaggle_wait.sh <owner/kernel-slug> <max-minutes>  - poll a Kaggle kernel until it finishes.
set -uo pipefail
K="$1"; MAX="${2:-340}"
for ((i = 0; i < MAX; i += 5)); do
  S="$(kaggle kernels status "$K" 2>&1)"
  echo "$(date -u +%H:%M) $S"
  case "${S,,}" in
    *complete*) echo "Kaggle run finished."; exit 0 ;;
    *error*|*cancel*) echo "::error::Kaggle run failed: $S"; exit 1 ;;
  esac
  sleep 300
done
echo "::warning::Still running after $MAX minutes (GitHub job limit). Check https://www.kaggle.com/code/$K"
exit 1
