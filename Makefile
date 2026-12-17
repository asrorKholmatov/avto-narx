# To'liq pipeline: ma'lumot -> o'qitish -> test -> xizmat
PY := .venv-ml/bin/python

.PHONY: setup train predict test serve docker-build docker-run paper

setup:            ## Python 3.12 muhit va kutubxonalar
	python3.12 -m venv .venv-ml
	.venv-ml/bin/pip install -r requirements-ml.txt -r requirements-api.txt pytest httpx

train:            ## 3 ta modelni o'qitish, solishtirish, eng yaxshisini saqlash
	$(PY) train.py

predict:          ## CLI orqali bitta bashorat
	$(PY) predict.py

test:             ## API testlari
	$(PY) -m pytest -q tests

serve:            ## API ni lokal ishga tushirish: http://localhost:8000
	.venv-ml/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t avto-narx-api:latest .

docker-run:
	docker run --rm -p 8000:8000 avto-narx-api:latest

paper:            ## Paper uchun grafiklar va PDF
	$(PY) paper/make_figures.py
	"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --no-pdf-header-footer \
		--print-to-pdf=paper/paper.pdf "file://$(CURDIR)/paper/paper.html"
