#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export POLARS_MAX_THREADS=5
export OMP_NUM_THREADS=7
export PYTHONHASHSEED=0

python symmetric.py
python symmetric.py --extra --iterations 330
python - <<'PY'
import json
from pathlib import Path
import numpy as np
import polars as pl
from version2 import read_data, train_modes
cfg = json.loads(Path('v2_config.json').read_text())
train, valid = read_data(False, True)
preds, _ = train_modes(train, valid, ['cross_compact'], cfg['iters'])
preds['symmetric'] = np.load('v2_symmetric.npy')
pl.DataFrame(preds).write_parquet('v2_validation.parquet')
PY
python run_v3.py train
python check_improvement.py
