# 🚗 Used Car Price Prediction for Uzbekistan (OLX.uz)

An end-to-end ML project that predicts used car prices (USD) from **62,784 car listings** collected from OLX.uz.
Full cycle: scraping → cleaning → EDA → feature engineering → comparison of 3 algorithms → best model → **FastAPI service (Docker)** → **research paper**.

🌐 **Live demo:** **https://avto-narx.netlify.app** — static web app on Netlify, the model runs entirely in the browser ([web/](web/)).

📄 **Paper:** [paper/paper.pdf](paper/paper.pdf) — data, methodology, results, error analysis and deployment in detail.

**Stack:** Python, pandas, scikit-learn, XGBoost, PyTorch, FastAPI, Docker, pytest, matplotlib

## Results (test set, 9,418 listings)

| Model | MAE, $ | RMSE, $ | R² | R² (log) | Median error | within ±10% | within ±20% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** ✅ | **2,104** | **6,296** | **0.922** | **0.934** | **13.1%** | **40.1%** | **67.9%** |
| PyTorch NN (embeddings + MLP) | 2,307 | 8,449 | 0.859 | 0.933 | 13.7% | 38.4% | 66.2% |
| HistGradientBoosting (scikit-learn) | 2,315 | 7,406 | 0.892 | 0.928 | 13.4% | 38.9% | 66.7% |

Final model (XGBoost, refit on train+validation): **test MAE $2,128, median error 13.0%, R² 0.905 (log: 0.935).**

![Model comparison](reports/model_comparison.png)
![Best model predictions](reports/best_model_predictions.png)

**Takeaways:**
- XGBoost wins on every metric: ~$200 lower MAE, and a much smaller error on expensive cars
  (RMSE $8,449 → $6,296). It is also the fastest to train (a few seconds on CPU).
- The PyTorch NN and HistGradientBoosting are almost tied: the NN is slightly better on average error, HGB is more stable on expensive cars.
- The model is selected by **validation MAE** — the test set is used only for the final report (no data leakage).
- CatBoost was also tried (test MAE $2,630, median error 14.4%), but it lagged behind and was replaced by XGBoost.

## Approach

**Data split:** train 70% / validation 15% / test 15% (`random_state=42`).

**Target:** `log1p(price_usd)` — the price distribution is heavily skewed and close to normal on the log scale.
All models are wrapped in `TransformedTargetRegressor`, so predictions are automatically converted back to dollars.

**Feature engineering** ([src/features.py](src/features.py), an sklearn transformer):
- `age` = 2026 − year, `log_mileage`, `mileage_per_year`
- `condition_score`: condition as an ordinal number (Needs repair=0 … New=4)
- `brand_model`: e.g. "Chevrolet Cobalt"; models seen fewer than 10 times are grouped into `<brand> Other`

**Models:**
1. **HistGradientBoostingRegressor** — high-cardinality columns (brand, brand_model) use `TargetEncoder` (5-fold cross-fitting),
   the other categories use native categorical splits; early stopping.
2. **XGBoost** ([src/models.py](src/models.py)) — native categorical splits (`enable_categorical`) plus extra
   TargetEncoder features for brand/brand_model; number of trees chosen by early stopping on an inner 10% split.
   An sklearn-compatible wrapper (works with `clone()`).
3. **PyTorch NN** ([src/nn_model.py](src/nn_model.py)) — an entity embedding for each categorical column + an MLP
   (256→128→64, BatchNorm, SiLU, Dropout), Huber loss, AdamW, ReduceLROnPlateau, early stopping.
   Written as an sklearn `BaseEstimator`, so it works with Pipeline and joblib like the other models.

Hyperparameters were chosen with a short search on the validation set.

## Project structure

```
├── olx.py                      # OLX.uz scraper (JSON API) -> data/raw/olx_raw.csv
├── scraper.py                  # early avtoelon.uz scraper (not used in the final dataset)
├── 01_data_cleaning.ipynb      # cleaning: duplicates, currency, rental listings, outliers, missing values
├── 02_eda.ipynb                # exploratory data analysis and charts
├── data/processed/olx_clean.csv  # cleaned dataset (raw data/raw/ is not in the repo: it is large and contains sellers' personal data)
├── src/
│   ├── features.py             # CarFeatureBuilder (sklearn transformer)
│   ├── models.py               # sklearn wrapper for XGBoost
│   └── nn_model.py             # sklearn wrapper for the PyTorch embedding MLP
├── train.py                    # trains and compares the 3 models, saves the best one
├── predict.py                  # CLI prediction
├── export_web_model.py         # exports the model to web/model.json for the static site
├── web/                        # static web app (Netlify): index.html + model.js (in-browser XGBoost)
├── api/
│   ├── main.py                 # FastAPI service
│   ├── schemas.py              # pydantic request/response schemas
│   └── static/index.html       # web form
├── tests/test_api.py           # API tests (pytest)
├── models/
│   ├── best_model.joblib       # best model (full pipeline)
│   ├── metrics.json            # metrics of all models
│   └── serving_meta.json       # for the API: categories, brand -> models, price-interval factors
├── paper/                      # paper.html, paper.pdf, figures (make_figures.py)
├── reports/                    # charts, training log, test predictions
├── Dockerfile, docker-compose.yml, requirements-api.txt
└── Makefile                    # make train / test / serve / docker-build / paper
```

## Getting started

```bash
python3.12 -m venv .venv-ml
.venv-ml/bin/pip install -r requirements-ml.txt -r requirements-api.txt pytest httpx
.venv-ml/bin/python train.py     # ~2 minutes on CPU   or: make train
```

Prediction:

```bash
.venv-ml/bin/python predict.py --brand Chevrolet --model Cobalt --year 2021 --mileage 60000 \
    --engine 1.5 --fuel Gas-Petrol --transmission Automatic --body Sedan --condition Good --region Tashkent
# Chevrolet Cobalt 2021, 60,000 km  ->  estimated price: $10,835
```

From Python:

```python
from predict import load_model, predict_price
model = load_model()
predict_price(model, {"brand": "Chevrolet", "model": "Cobalt", "year": 2021, "mileage_km": 60000,
                      "engine_l": 1.5, "fuel_type": "Gas-Petrol", "transmission": "Automatic",
                      "body_type": "Sedan", "color": "White", "condition": "Good",
                      "owners": 1, "region": "Tashkent"})
```

> Note (Intel Mac): the last PyTorch release for Intel Macs is 2.2.2 (Python ≤ 3.12, numpy < 2), so the modelling
> environment lives in a separate `.venv-ml`. XGBoost and PyTorch load different OpenMP runtimes: `xgboost` is always
> imported before `torch` (`src/__init__.py`) and the NN trains on a single CPU thread — otherwise the process
> segfaults or deadlocks. Newer versions work fine on Apple Silicon / Linux / Windows.

## API (FastAPI)

```bash
make serve        # or: .venv-ml/bin/uvicorn api.main:app --port 8000
```

- http://localhost:8000 — web form, http://localhost:8000/docs — Swagger
- `POST /predict`, `POST /predict/batch` (up to 1000), `GET /model/info`, `GET /options`, `GET /health`

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "brand":"Chevrolet","model":"Cobalt","year":2021,"mileage_km":60000,"engine_l":1.5,
  "fuel_type":"Gas-Petrol","transmission":"Automatic","body_type":"Sedan","color":"White",
  "condition":"Good","owners":1,"region":"Tashkent"}'
```
```json
{"price_usd":10835.0,
 "range_80":{"low":8166.0,"high":14193.0,"coverage":0.8},
 "range_50":{"low":9566.0,"high":12419.0,"coverage":0.5},
 "warnings":[]}
```

The price range uses the 10–90% (and 25–75%) quantiles of the actual/predicted ratio on the test set.
An unknown brand or model still gets a prediction, but a note is added to `warnings`.

**Docker** (inference only; no PyTorch needed, versions pinned to match the saved model):

```bash
docker compose up --build     # http://localhost:8000
```

**Static web app (Netlify, free):** Netlify cannot run Python, so the final pipeline is exported to JSON
(`make web`: feature rules, target-encoding tables and the 412 XGBoost trees, 10 MB / 1.2 MB gzipped) and
[web/model.js](web/model.js) re-implements it in JavaScript. On 3,002 listings the browser predictions match the
Python model to the dollar. [netlify.toml](netlify.toml) publishes the `web/` folder; no server and no cold starts.

**Cloud API (free):** the repo includes a [render.yaml](render.yaml) blueprint — on Render choose *New → Blueprint*, pick this
repository and it builds the Dockerfile on a free instance (the image reads `$PORT` and uses ~250 MB of RAM).

**Tests:** `make test` (9 tests: health, validation, monotonicity, batch, unknown brand).

## Limitations

- Prices are asking prices (not sale prices) — what sellers ask is noisy.
- Errors are larger for rare and very expensive cars (which is why RMSE > MAE).
- The data was collected at one point in time; the model needs retraining when market prices change.
- Outlier removal and missing-value imputation were done on the whole dataset before the train/test split, so the test metrics may be slightly optimistic (see section 7 of the paper).
