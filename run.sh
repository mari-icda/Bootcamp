#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export POLARS_MAX_THREADS=5
export OMP_NUM_THREADS=7
export PYTHONHASHSEED=0

python build_inputs.py
python prepare.py
python extra.py
python version2.py predict
python subset.py
python context_features.py
python run_v3.py test
work=$(mktemp -d .packing.XXXXXX)
trap 'rm -r -- "$work"' EXIT
python inputs/pack_submission.py submission-v3.csv --candidates inputs/test.csv.gz --output "$work/submission-v3-top10.txt"
python verify.py submission-v3.csv "$work/submission-v3-top10.txt"
mv "$work/submission-v3-top10.txt" submission-v3-top10.txt
