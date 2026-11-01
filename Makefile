.PHONY: setup data test lint format checks all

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

all: data checks
