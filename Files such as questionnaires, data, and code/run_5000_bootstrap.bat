@echo off
chcp 65001 >nul
set OPENBLAS_NUM_THREADS=1
python -m pip install -r requirements.txt
python run_model58_nominal.py --input formal_423_SYNTHETIC.csv --out output_5000_SYNTHETIC --bootstrap 5000 --seed 20261019
pause
