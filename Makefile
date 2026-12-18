PYTHON = python
KATALOGI = src/ tests/

.PHONY: install data lint format test tune train export-model serve all clean pre-commit

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	@if [ -d .dvc ]; then dvc pull; else echo "Brak konfiguracji DVC; używam wbudowanego zbioru scikit-learn."; fi

lint:
	ruff check $(KATALOGI)

format:
	ruff format $(KATALOGI)
	ruff check --fix $(KATALOGI)
	ruff format $(KATALOGI)

test:
	pytest tests/ -v

tune: data
	$(PYTHON) -m src.tune

train: data
	$(PYTHON) -m src.train

export-model:
	$(PYTHON) -m src.export_model

serve:
	$(PYTHON) -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload

all: lint test train

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +

pre-commit:
	pre-commit install
