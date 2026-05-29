.PHONY: help install dev gen-data forecast rl simulate test lint format clean docker

PYTHON ?= python
ROWS ?= 100000
OUT ?= data/sessions.parquet

help:
	@echo "ChargeMind — common commands"
	@echo "  make install        - pip install -e ."
	@echo "  make dev            - pip install -e .[all]"
	@echo "  make gen-data       - generate ROWS=$(ROWS) synthetic sessions"
	@echo "  make forecast       - train TFT forecaster"
	@echo "  make rl             - train MAPPO pricing policy"
	@echo "  make simulate       - run simulator with random policy"
	@echo "  make test           - pytest"
	@echo "  make lint           - ruff + black --check + mypy"
	@echo "  make format         - black + ruff --fix"
	@echo "  make clean          - remove caches"

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

gen-data:
	mkdir -p data
	$(PYTHON) scripts/generate_synthetic_data.py --rows $(ROWS) --out $(OUT)

forecast:
	$(PYTHON) scripts/train_forecast.py --data $(OUT) --epochs 5

rl:
	$(PYTHON) scripts/train_mappo.py --episodes 50 --num-stations 16

simulate:
	$(PYTHON) scripts/run_simulation.py --policy random --episodes 5

test:
	pytest -q

lint:
	ruff check chargemind scripts tests
	black --check chargemind scripts tests
	mypy chargemind || true

format:
	black chargemind scripts tests
	ruff check --fix chargemind scripts tests

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +

docker:
	docker build -f docker/Dockerfile.train -t chargemind:train .
	docker build -f docker/Dockerfile.serve -t chargemind:serve .
