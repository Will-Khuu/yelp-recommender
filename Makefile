CONFIG ?= configs/philadelphia.toml
PY ?= ~/venvs/yelp-recsys/bin/python

SPLIT ?= val
MODELS ?= popular,recent_popular,als,two_tower

.PHONY: install data test lint eval retrieve rank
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

retrieve:
	$(PY) -m recsys retrieve --config $(CONFIG) --split $(SPLIT)

rank:
	$(PY) -m recsys rank --config $(CONFIG) --split $(SPLIT)
