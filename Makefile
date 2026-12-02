.PHONY: install lock run lint

install:
	uv sync --locked --python 3.12

lock:
	uv lock --python 3.12

run:
	uv run --locked connector-angle

lint:
	uv run ruff check src
	uv run mypy
