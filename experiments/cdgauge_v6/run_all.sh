#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# == 0 )); then
  set -- run
fi
exec make "$@"
