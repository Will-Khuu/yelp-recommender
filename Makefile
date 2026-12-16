CONFIG ?= configs/philadelphia.toml
PY ?= ~/venvs/yelp-recsys/bin/python
export OMP_NUM_THREADS ?= 1

SPLIT ?= val
MODELS ?= popular,recent_popular,als,two_tower

.PHONY: install data test lint eval retrieve rank check-omp
install:
	$(PY) -m pip install -e '.[dev]'
	$(PY) scripts/unify_libomp.py
check-omp:
	$(PY) scripts/check_libomp.py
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
