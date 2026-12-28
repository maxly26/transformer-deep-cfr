#!/bin/bash
set -e
cd "$(dirname "$0")/.."

if ! python3 -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"; then
  echo "This setup expects Python 3.12, which comes with Ubuntu 24.04. Found: $(python3 --version)"
  exit 1
fi

sudo apt-get update
sudo apt-get install -y python3.12-venv
python3 -m venv ~/cs230-env
~/cs230-env/bin/pip install --upgrade pip
~/cs230-env/bin/pip install -r aws/requirements.txt

export CUDA_VISIBLE_DEVICES=
~/cs230-env/bin/python -c "import tensorflow, keras, numpy, pyspiel; print('tensorflow', tensorflow.__version__, 'keras', keras.__version__, 'numpy', numpy.__version__)"
~/cs230-env/bin/python -m pytest -q tests/test_position_control.py tests/test_games.py
echo "Environment ready. This machine has $(nproc) CPU threads and $(free -g | awk '/Mem:/ {print $2}') GB of memory for Ubuntu."
