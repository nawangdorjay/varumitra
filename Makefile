# VaruMitra — reproducible pipeline
# data -> clean -> train -> serve -> demo

PY ?= python
PORT ?= 8000

.PHONY: help install data clean qc train-forecast train-segmentation test serve demo

help:
	@echo "install             install Python dependencies"
	@echo "data                collect all raw open data"
	@echo "clean               validate and harmonise into data/clean"
	@echo "qc                  audit data/clean and refresh qc_report.csv"
	@echo "train-forecast      train the 72 h LSTM"
	@echo "train-segmentation  train the Sentinel-2 U-Net"
	@echo "test                run the test suite"
	@echo "serve               start the FastAPI service"
	@echo "demo                start the service and open the dashboard"

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m src.collect.download_discharge
	$(PY) -m src.collect.download_rainfall
	$(PY) -m src.collect.download_osm
	$(PY) -m src.collect.download_worldfloods
	$(PY) -m src.collect.download_census

clean:
	$(PY) -m src.clean.clean_data

qc:
	$(PY) -m src.clean.qc_report

train-forecast:
	$(PY) -m src.models.train_forecast

train-segmentation:
	$(PY) -m src.models.train_segmentation

test:
	$(PY) -m pytest -q

serve:
	$(PY) -m uvicorn src.serving.api:app --host 127.0.0.1 --port $(PORT)

demo: serve
