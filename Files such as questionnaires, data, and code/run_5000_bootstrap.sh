#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python3 -m pip install -r requirements.txt
python3 run_model58_nominal.py --input formal_423_SYNTHETIC.csv --out output_5000_SYNTHETIC --bootstrap 5000 --seed 20261019
python3 verify_output_tables.py --input formal_423_SYNTHETIC.csv --out output_5000_SYNTHETIC
