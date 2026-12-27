#!/bin/sh
set -eu
cd "$(dirname "$0")"
for python in python3.12 python3 python3.11 python3.13; do
  if command -v "$python" >/dev/null 2>&1 && "$python" -c 'import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,13)))'; then
    exec "$python" -B app/bootstrap.py "$@"
  fi
done
printf '%s\n' 'Install Python 3.11–3.13 with venv support and try again.' >&2
exit 1
