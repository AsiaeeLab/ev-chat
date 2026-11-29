#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${EV_DATA_DIR:-${DATA_CACHE:-./data}}"
RESULTS_DIR="${EV_RESULTS_DIR:-./results}"
FIGURES_DIR="${EV_FIGURES_DIR:-./figures}"
N_PERM="${N_PERM:-499}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export EV_DATA_DIR="${DATA_DIR}"
export DATA_CACHE="${DATA_DIR}"
export EV_RESULTS_DIR="${RESULTS_DIR}"
export EV_FIGURES_DIR="${FIGURES_DIR}"

echo "[1/7] Running core mathematical & safeguard unit tests..."
pytest -q tests/test_evchat_core.py

echo "[2/7] Checking data inputs in ${DATA_DIR}..."
python3 scripts/00_download_data.py --data-dir "${DATA_DIR}" --check-existing

echo "[3/7] Preprocessing cohorts and recipient reference..."
python3 scripts/01_preprocess.py --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}"

echo "[4/7] Running statistical analyses, portability calibration, and sensitivity controls (n_perm=${N_PERM})..."
python3 scripts/02_analyze.py --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}" --n-perm "${N_PERM}"

echo "[5/7] Verifying standalone frozen-reference single-sample EV scorer..."
python3 scripts/04_score_new_sample.py --input "${RESULTS_DIR}/example_single_ev_proteome.tsv" --calibration "${RESULTS_DIR}/frozen_reference_calibration.npz" --output "${RESULTS_DIR}/example_single_ev_scores.csv"

echo "[6/7] Generating figures and supplementary tables..."
python3 scripts/03_make_figures_tables.py --results-dir "${RESULTS_DIR}" --figures-dir "${FIGURES_DIR}"

echo "[7/7] Knitting six-part R Markdown report series..."
export EV_CODE_ROOT="."
NB_DIR="notebooks"
if [ ! -d "${NB_DIR}" ] && [ -d "reports" ]; then
  NB_DIR="reports"
fi
Rscript -e "for (f in sort(list.files('${NB_DIR}', pattern='^0[0-5]_.*\\\\.Rmd$', full.names=TRUE))) rmarkdown::render(f, quiet = TRUE, envir = new.env(parent = globalenv()))"

echo "Done. Results in ${RESULTS_DIR}, figures in ${FIGURES_DIR}, report index at ${NB_DIR}/00_index.html."
