.PHONY: setup data test lint format all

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

all: data
