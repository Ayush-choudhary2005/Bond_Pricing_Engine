VENV_BIN := $(shell if [ -d .venv-tools/bin ]; then echo .venv-tools/bin; elif [ -d .venv/bin ]; then echo .venv/bin; else echo ""; fi)
PYTHON := $(if $(VENV_BIN),$(VENV_BIN)/python,python3)
PYTEST := $(if $(VENV_BIN),$(VENV_BIN)/pytest,pytest)
PIP_COMPILE := $(if $(VENV_BIN),$(VENV_BIN)/pip-compile,pip-compile)
RUFF := $(if $(VENV_BIN),$(VENV_BIN)/ruff,ruff)
MYPY := $(if $(VENV_BIN),$(VENV_BIN)/mypy,mypy)

IMAGE_NAME := yubi-bond-pricing:latest

.PHONY: build run run-local test test-fast bench lint lock

build:
	docker build -t $(IMAGE_NAME) .

run: build
	docker run --rm -v $(PWD)/results:/app/results $(IMAGE_NAME)

run-local:
	PYTHONPATH=src $(PYTHON) -m yubi_bond.demo

test:
	PYTHONPATH=src $(PYTEST) --cov=yubi_bond --cov-report=term-missing

test-fast:
	PYTHONPATH=src $(PYTEST) -m "not slow and not property"

bench:
	PYTHONPATH=src $(PYTHON) scripts/bench.py

lint:
	PYTHONPATH=src $(RUFF) check src tests
	PYTHONPATH=src $(MYPY) --strict src/yubi_bond

lock:
	$(PIP_COMPILE) --generate-hashes pyproject.toml -o requirements.lock
	$(PIP_COMPILE) --extra dev --generate-hashes pyproject.toml -o requirements-dev.lock
