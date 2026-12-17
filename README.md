# 🚗 OLX.uz avtomobil narxini bashorat qilish

OLX.uz dagi **62 784 ta** avtomobil e'loni asosida mashina narxini (USD) bashorat qiluvchi ML loyiha.
To'liq sikl: scraping → tozalash → EDA → feature engineering → 3 ta algoritmni solishtirish → eng yaxshi model → **FastAPI xizmati (Docker)** → **ilmiy maqola (paper)**.

📄 **Paper:** [paper/paper.pdf](paper/paper.pdf) — ma'lumot, metodologiya, natijalar, xato tahlili va deployment batafsil tushuntirilgan.

**Stack:** Python, pandas, scikit-learn, XGBoost, PyTorch, FastAPI, Docker, pytest, matplotlib

## Natijalar (test to'plami, 9 418 ta e'lon)

| Model | MAE, $ | RMSE, $ | R² | R² (log) | Median xato | ±10% ichida | ±20% ichida |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** ✅ | **2 104** | **6 296** | **0.922** | **0.934** | **13.1%** | **40.1%** | **67.9%** |
| PyTorch NN (embeddings + MLP) | 2 307 | 8 449 | 0.859 | 0.933 | 13.7% | 38.4% | 66.2% |
| HistGradientBoosting (sklearn) | 2 315 | 7 406 | 0.892 | 0.928 | 13.4% | 38.9% | 66.7% |

Yakuniy model (XGBoost, train+validation da qayta o'qitilgan): **test MAE $2 128, median xato 13.0%, R² 0.905 (log: 0.935).**

![Modellarni solishtirish](reports/model_comparison.png)
![Eng yaxshi model bashoratlari](reports/best_model_predictions.png)

**Xulosa:**
- XGBoost barcha metrikalarda birinchi: MAE ~$200 kam, ayniqsa qimmat mashinalarda xato sezilarli kamaygan
  (RMSE $8 449 → $6 296). Bundan tashqari eng tez o'qitiladi (~7 s).
- PyTorch NN va HistGradientBoosting deyarli teng: NN o'rtacha xatoda biroz yaxshi, HGB qimmat mashinalarda barqarorroq.
- Model **validation MAE** bo'yicha tanlangan — test to'plami faqat yakuniy hisobot uchun ishlatilgan (data leakage yo'q).
- CatBoost ham sinab ko'rilgan (test MAE $2 630, median xato 14.4%), lekin u boshqalardan orqada qolgani uchun XGBoost bilan almashtirildi.

## Yondashuv

**Ma'lumot bo'linishi:** train 70% / validation 15% / test 15% (`random_state=42`).

**Target:** `log1p(price_usd)` — narx taqsimoti kuchli qiyshiq, log ko'rinishida normalga yaqin.
Hamma modellar `TransformedTargetRegressor` ichida, shuning uchun bashorat avtomatik ravishda dollarga qaytadi.

**Feature engineering** ([src/features.py](src/features.py), sklearn transformer):
- `age` = 2026 − yil, `log_mileage`, `mileage_per_year`
- `condition_score`: holat tartibli songa (Needs repair=0 … New=4)
- `brand_model`: "Chevrolet Cobalt"; 10 tadan kam uchraydigan modellar `<brand> Other` ga birlashtiriladi

**Modellar:**
1. **HistGradientBoostingRegressor** — ko'p qiymatli ustunlar (brand, brand_model) `TargetEncoder` (5-fold cross-fitting),
   qolgan kategoriyalar native kategorik split bilan; early stopping.
2. **XGBoost** ([src/models.py](src/models.py)) — native kategorik split (`enable_categorical`) + brand/brand_model uchun
   qo'shimcha TargetEncoder belgisi; daraxtlar soni ichki 10% da early stopping bilan. sklearn `clone()` bilan mos o'ram.
3. **PyTorch NN** ([src/nn_model.py](src/nn_model.py)) — har bir kategorik ustun uchun entity embedding + MLP
   (256→128→64, BatchNorm, SiLU, Dropout), Huber loss, AdamW, ReduceLROnPlateau, early stopping.
   sklearn `BaseEstimator` sifatida yozilgan, shuning uchun Pipeline va joblib bilan boshqa modellar kabi ishlaydi.

Giperparametrlar validation to'plamida qisqa qidiruv bilan tanlangan.

## Loyiha tuzilishi

```
├── scraper.py, olx.py          # OLX dan ma'lumot yig'ish
├── tozalash.ipynb              # tozalash: dublikatlar, valyuta, ijara e'lonlari, outlierlar, bo'sh kataklar
├── eda.ipynb                   # ma'lumot tahlili va grafiklar
├── data/processed/olx_clean.csv  # tozalangan ma'lumot (xom data/raw/ repoga kiritilmagan: hajmi katta va sotuvchilarning shaxsiy ma'lumoti bor)
├── src/
│   ├── features.py             # CarFeatureBuilder (sklearn transformer)
│   ├── models.py               # XGBoost sklearn o'rami
│   └── nn_model.py             # PyTorch embedding-MLP sklearn o'rami
├── train.py                    # 3 modelni o'qitish, solishtirish, eng yaxshisini saqlash
├── predict.py                  # CLI bashorat
├── api/
│   ├── main.py                 # FastAPI xizmati
│   ├── schemas.py              # pydantic so'rov/javob sxemalari
│   └── static/index.html       # web forma
├── tests/test_api.py           # API testlari (pytest)
├── models/
│   ├── best_model.joblib       # eng yaxshi model (to'liq pipeline)
│   ├── metrics.json            # barcha modellar metrikalari
│   └── serving_meta.json       # API uchun: kategoriyalar, brend->modellar, narx oralig'i koeffitsientlari
├── paper/                      # paper.html, paper.pdf, grafiklar (make_figures.py)
├── reports/                    # grafiklar, o'qitish logi, test bashoratlari
├── Dockerfile, docker-compose.yml, requirements-api.txt
└── Makefile                    # make train / test / serve / docker-build / paper
```

## Ishga tushirish

```bash
python3.12 -m venv .venv-ml
.venv-ml/bin/pip install -r requirements-ml.txt -r requirements-api.txt pytest httpx
.venv-ml/bin/python train.py     # ~2 daqiqa (CPU)   yoki: make train
```

Bashorat:

```bash
.venv-ml/bin/python predict.py --brand Chevrolet --model Cobalt --year 2021 --mileage 60000 \
    --engine 1.5 --fuel Gas-Petrol --transmission Automatic --body Sedan --condition Good --region Tashkent
# Chevrolet Cobalt 2021, 60,000 km  ->  taxminiy narx: $10,835
```

Python koddan:

```python
from predict import load_model, predict_price
model = load_model()
predict_price(model, {"brand": "Chevrolet", "model": "Cobalt", "year": 2021, "mileage_km": 60000,
                      "engine_l": 1.5, "fuel_type": "Gas-Petrol", "transmission": "Automatic",
                      "body_type": "Sedan", "color": "White", "condition": "Good",
                      "owners": 1, "region": "Tashkent"})
```

> Eslatma (Intel Mac): PyTorch'ning oxirgi versiyasi 2.2.2 (Python ≤ 3.12, numpy < 2), shuning uchun modellash muhiti
> alohida `.venv-ml` da. XGBoost va PyTorch turli OpenMP kutubxonalarini yuklaydi: `xgboost` doim `torch` dan oldin
> import qilinadi (`src/__init__.py`) va NN 1 ta CPU oqimida o'qitiladi — aks holda jarayon segfault/deadlock bo'ladi.
> Apple Silicon / Linux / Windows da yangi versiyalar ham ishlaydi.

## API (FastAPI)

```bash
make serve        # yoki: .venv-ml/bin/uvicorn api.main:app --port 8000
```

- http://localhost:8000 — web forma, http://localhost:8000/docs — Swagger
- `POST /predict`, `POST /predict/batch` (1000 tagacha), `GET /model/info`, `GET /options`, `GET /health`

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

Narx oralig'i — test to'plamidagi haqiqiy/bashorat nisbatining 10–90% (va 25–75%) kvantillari.
Noma'lum brend yoki model kelsa ham bashorat qaytadi, lekin `warnings` ga ogohlantirish yoziladi.

**Docker** (faqat inference; PyTorch kerak emas, versiyalar model bilan bir xil qotirilgan):

```bash
docker compose up --build     # http://localhost:8000
```

**Testlar:** `make test` (9 ta test: health, validatsiya, monotonlik, batch, noma'lum brend).

## Cheklovlar

- Narxlar e'lon narxi (sotuv narxi emas) — sotuvchi so'ragan narx shovqinli.
- Kam uchraydigan va juda qimmat mashinalarda xato kattaroq (RMSE > MAE sababi shu).
- Ma'lumot bir vaqtda yig'ilgan; bozor narxlari o'zgarsa modelni qayta o'qitish kerak.
- Outlierlarni olib tashlash va bo'sh qiymatlarni to'ldirish train/test bo'linishidan oldin butun to'plamda qilingan, shuning uchun test metrikalari biroz optimistik bo'lishi mumkin (paperning 7-bo'limiga qarang).
