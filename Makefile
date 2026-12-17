# Full pipeline: data -> training -> tests -> service
PY := .venv-ml/bin/python

.PHONY: setup train predict test serve docker-build docker-run paper web

setup:            ## Python 3.12 environment and dependencies
	python3.12 -m venv .venv-ml
	.venv-ml/bin/pip install -r requirements-ml.txt -r requirements-api.txt pytest httpx

train:            ## train and compare the 3 models, save the best one
	$(PY) train.py

predict:          ## a single prediction from the CLI
	$(PY) predict.py

test:             ## API tests
	$(PY) -m pytest -q tests

serve:            ## run the API locally: http://localhost:8000
	.venv-ml/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t avto-narx-api:latest .

docker-run:
	docker run --rm -p 8000:8000 avto-narx-api:latest

paper:            ## paper figures and PDF
	$(PY) paper/make_figures.py
	"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --no-pdf-header-footer \
		--print-to-pdf=paper/paper.pdf "file://$(CURDIR)/paper/paper.html"

web:              ## export the model for the static site (web/) and check it against the real model
	$(PY) export_web_model.py --check
