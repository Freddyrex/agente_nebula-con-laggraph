PY ?= .venv/bin/python

.PHONY: help install models run demo test eval figures report clean

help:
	@echo "install  - crea .venv e instala dependencias"
	@echo "models   - descarga los modelos de Ollama"
	@echo "run      - abre la CLI del agente"
	@echo "demo     - ejecuta la demo no interactiva"
	@echo "test     - ejecuta pytest"
	@echo "eval     - ejecuta E1-E3 y la depuracion"
	@echo "figures  - regenera figuras y tablas del informe"
	@echo "report   - compila report/main.tex"

install:
	uv venv
	uv pip install --python .venv/bin/python -r requirements.txt

models:
	ollama pull qwen3.5:0.8b
	ollama pull qwen2.5-coder:1.5b
	ollama pull embeddinggemma:latest

run:
	$(PY) -m src.app

demo:
	$(PY) -m src.demo

test:
	$(PY) -m pytest tests/ -q

eval:
	$(PY) eval/run_experiments.py

figures:
	$(PY) eval/make_figures.py

report:
	cd report && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
