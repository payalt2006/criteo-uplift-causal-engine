.PHONY: setup data test lint format checks train models forest cuped dowhy causal policy baseline-check paired-comparisons figures plots all

setup:
	uv sync

data:
	uv run python scripts/01_prepare_data.py

test:
	uv run pytest -q

lint:
	uv run ruff check .

format:
	uv run ruff format .

checks:
	uv run python scripts/02_validity_checks.py

train:
	uv run python scripts/03_train_evaluate.py --outcome visit --folds 3
	uv run python scripts/03_train_evaluate.py --outcome conversion --folds 3

models: train

forest:
	uv run python scripts/04_causal_forest.py --outcome visit

cuped:
	uv run python scripts/05_cuped_study.py

dowhy:
	uv run python scripts/06_dowhy_refutation.py

causal: dowhy

policy:
	uv run python scripts/07_policy_simulation.py

baseline-check:
	uv run python scripts/09_control_only_baseline_check.py

paired-comparisons:
	uv run python scripts/10_paired_comparisons.py

figures:
	uv run python scripts/08_make_figures.py

plots: figures

all: data checks train forest cuped dowhy policy baseline-check paired-comparisons figures
