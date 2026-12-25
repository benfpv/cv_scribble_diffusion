#!/bin/sh
# Starts the app, or one of the commands that "./run.sh help" lists.
cd "$(dirname "$0")" || exit 1

check='import sys; sys.exit(not (3, 11) <= sys.version_info < (3, 15))'
for python in python3.14 python3.13 python3.12 python3.11 python3 python .venv/bin/python; do
    if "$python" -c "$check" >/dev/null 2>&1; then
        exec "$python" tools/bootstrap.py "$@"
    fi
done
echo "  [FAIL] No Python 3.11, 3.12, 3.13 or 3.14 was found."
echo "         Install one with your system's package manager or from"
echo "         https://www.python.org/downloads/, then run this again."
exit 1
