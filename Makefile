# VaruMitra build pipeline
# Reproducible, step-by-step: data -> clean -> train -> evaluate -> serve -> demo

PY      := python3
DISTRICT?= dhemaji

.DEFAULT_GOAL := help

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \\033[36m%-18s\\033[0m %s\\n", $$1, $$2}'

setup:            ## install package + dev tools
	$(PY) -m pip install -e ".[dev]"

data:             ## collect all raw data (hydro + Sentinel-2 + OSM)
	$(PY) -m varumitra.data.cli all --config configs/$(DISTRICT).yaml

data-hydro:       ## collect rainfall + river discharge
	$(PY) -m varumitra.data.cli hydro --config configs/$(DISTRICT).yaml

data-satellite:   ## collect Sentinel-2 windows
	$(PY) -m varumitra.data.cli satellite --config configs/$(DISTRICT).yaml

data-osm:         ## collect OSM road network
	$(PY) -m varumitra.data.cli osm --config configs/$(DISTRICT).yaml

clean-data:       ## run automated cleaning + QC report
	$(PY) -m varumitra.data.clean_and_format --config configs/$(DISTRICT).yaml

train:            ## train both models (forecast + segmentation)
	$(PY) -m varumitra.models.train_forecast --config configs/$(DISTRICT).yaml
	$(PY) -m varumitra.models.train_segmentation --config configs/$(DISTRICT).yaml

evaluate:         ## evaluate both models on held-out data
	$(PY) -m varumitra.models.evaluate --config configs/$(DISTRICT).yaml

test:             ## run unit tests
	$(PY) -m pytest

serve:            ## launch the district API
	$(PY) -m varumitra.serve.api --config configs/$(DISTRICT).yaml

demo:             ## record the dashboard demo video (Playwright)
	node scripts/record_demo.js

all: setup data clean-data train test ## full pipeline end-to-end

.PHONY: help setup data data-hydro data-satellite data-osm clean-data train evaluate test serve demo all
