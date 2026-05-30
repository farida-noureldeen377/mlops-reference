.DEFAULT_GOAL := help
.PHONY: help install lint format typecheck test train serve build clean

help:
	@echo "Available targets:"
	@echo "  install    Install package with dev extras (editable)"
	@echo "  lint       Run ruff check and format check"
	@echo "  format     Run ruff format and ruff check --fix"
	@echo "  typecheck  Run mypy on src"
	@echo "  test       Run pytest"
	@echo "  train      Train the model from configs/train.yaml"
	@echo "  serve      Start the serving app from configs/serving.yaml"
	@echo "  build      Build Docker image mlops-reference:0.1.0"
	@echo "  clean      Remove cache directories"

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests && ruff format --check src tests

format:
	ruff format src tests && ruff check --fix src tests

typecheck:
	mypy src

test:
	pytest

train:
	python -m src.training.train --config configs/train.yaml

serve:
	python -m src.serving --config configs/serving.yaml

build:
	docker build -f docker/Dockerfile -t mlops-reference:0.1.0 .

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache **/__pycache__
