#!/bin/sh
set -eu
cd "$(dirname "$0")"
for python in /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3.12 python3; do
  if command -v "$python" >/dev/null 2>&1 && "$python" -c 'import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,13)))'; then
    exec "$python" -B app/bootstrap.py "$@"
  fi
done
printf '%s\n' 'Install Python 3.12 from https://www.python.org/downloads/ and try again.' >&2
exit 1
