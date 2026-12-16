CONFIG ?= configs/philadelphia.toml
PY ?= ~/venvs/yelp-recsys/bin/python

SPLIT ?= val
MODELS ?= popular,recent_popular,als

.PHONY: install data test lint eval
install:
	$(PY) -m pip install -e '.[dev]'
data:
	$(PY) -m recsys ingest --config $(CONFIG)
test:
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

eval:
	$(PY) -m recsys evaluate --config $(CONFIG) --split $(SPLIT) --models $(MODELS)
