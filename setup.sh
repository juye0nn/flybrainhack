#!/usr/bin/env bash
# One-time setup on Mac / Linux:   bash setup.sh
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY -c 'import sys; assert sys.version_info >= (3, 9), "need Python 3.9+"'
[ -d .venv ] || $PY -m venv .venv
. .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
if [ ! -d starter-kit/packages ]; then
  git clone -q --depth 1 https://github.com/Neuraffica/flybrain starter-kit
fi
python -m homing.live --dry-run --script hmg > /dev/null && echo "SETUP OK: simulated dog went home (see logs/runs/)"
echo "Next:  source .venv/bin/activate   then   python run_dog.py"
