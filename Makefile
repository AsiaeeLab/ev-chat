EV_DATA_DIR ?= ./data
EV_RESULTS_DIR ?= ./results
EV_FIGURES_DIR ?= ./figures
EV_NOTEBOOKS_DIR ?= $(shell [ -d notebooks ] && echo notebooks || echo reports)
N_PERM ?= 499

.PHONY: all check test download preprocess analyze score figures report clean

all: check test preprocess analyze score figures report

test:
	pytest -q tests/test_evchat_core.py

download:
	python3 scripts/00_download_data.py --data-dir "$(EV_DATA_DIR)"

check:
	python3 scripts/00_download_data.py --data-dir "$(EV_DATA_DIR)" --check-existing

preprocess:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	python3 scripts/01_preprocess.py --data-dir "$(EV_DATA_DIR)" --results-dir "$(EV_RESULTS_DIR)"

analyze:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	python3 scripts/02_analyze.py --data-dir "$(EV_DATA_DIR)" --results-dir "$(EV_RESULTS_DIR)" --n-perm $(N_PERM)

score:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	python3 scripts/04_score_new_sample.py --input "$(EV_RESULTS_DIR)/example_single_ev_proteome.tsv" --calibration "$(EV_RESULTS_DIR)/frozen_reference_calibration.npz" --output "$(EV_RESULTS_DIR)/example_single_ev_scores.csv"

figures:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	python3 scripts/03_make_figures_tables.py --results-dir "$(EV_RESULTS_DIR)" --figures-dir "$(EV_FIGURES_DIR)"

report:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	Rscript -e "Sys.setenv(DATA_CACHE='$(EV_DATA_DIR)', EV_RESULTS_DIR='$(EV_RESULTS_DIR)', EV_FIGURES_DIR='$(EV_FIGURES_DIR)', EV_CODE_ROOT='.'); for (f in sort(list.files('$(EV_NOTEBOOKS_DIR)', pattern='^0[0-5]_.*\\\\.Rmd$$', full.names=TRUE))) rmarkdown::render(f, quiet=TRUE, envir=new.env(parent=globalenv()))"

clean:
	rm -rf "$(EV_RESULTS_DIR)" "$(EV_FIGURES_DIR)"
