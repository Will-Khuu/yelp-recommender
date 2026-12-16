CONFIG ?= configs/philadelphia.toml
PY ?= ~/venvs/yelp-recsys/bin/python

.PHONY: install data test lint
install:
	$(PY) -m pip install -e '.[dev]'
data:
	$(PY) -m recsys ingest --config $(CONFIG)
test:
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .
