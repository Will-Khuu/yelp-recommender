CONFIG ?= configs/philadelphia.toml
PY ?= ~/venvs/yelp-recsys/bin/python
export OMP_NUM_THREADS ?= 1

SPLIT ?= val
MODELS ?= popular,recent_popular,als,two_tower

.PHONY: install data test lint eval retrieve rank check-omp bundle serve docker-build docker-run bench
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

ARTIFACTS ?= artifacts/$(basename $(notdir $(CONFIG)))-$(SPLIT)
PORT ?= 8000
IMAGE ?= yelp-recsys:dev

bundle:
	$(PY) -m recsys bundle --config $(CONFIG) --out $(ARTIFACTS) --split $(SPLIT)

serve:
	RECSYS_BUNDLE=$(ARTIFACTS) $(PY) -m uvicorn --factory recsys.serving.app:app_from_env --port $(PORT)

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):8000 -v $(abspath $(ARTIFACTS)):/artifacts:ro $(IMAGE)

bench:
	$(PY) scripts/bench.py --config $(CONFIG) --url http://127.0.0.1:$(PORT)
