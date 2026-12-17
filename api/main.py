"""OLX avtomobil narxi bashorati - FastAPI xizmati.

Ishga tushirish (loyiha papkasidan):
    .venv-ml/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000

Endpointlar:
    GET  /               - oddiy web forma
    GET  /health         - xizmat holati
    GET  /model/info     - model nomi va test metrikalari
    GET  /options        - ruxsat etilgan qiymatlar (brend -> modellar, yoqilg'i, kuzov ...)
    POST /predict        - bitta mashina narxi
    POST /predict/batch  - 1000 tagacha mashina
    GET  /docs           - Swagger hujjatlari
"""
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import src  # noqa: F401  # xgboost'ni boshqa kutubxonalardan oldin yuklaydi (src/__init__.py)
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from api.schemas import BatchRequest, BatchResponse, CarFeatures, Prediction, PriceRange
from src.features import RAW_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
STATIC_DIR = Path(__file__).resolve().parent / "static"

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    state["model"] = joblib.load(MODELS_DIR / "best_model.joblib")
    state["metrics"] = json.loads((MODELS_DIR / "metrics.json").read_text())
    state["meta"] = json.loads((MODELS_DIR / "serving_meta.json").read_text())
    state["known_brands"] = set(state["meta"]["categories"]["brand"])
    state["loaded_in_s"] = round(time.time() - t0, 2)
    yield
    state.clear()


app = FastAPI(
    title="OLX.uz avtomobil narxi API",
    description="62 784 ta OLX.uz e'loni asosida o'qitilgan XGBoost / PyTorch / sklearn modellardan eng yaxshisi.",
    version="1.0.0",
    lifespan=lifespan,
)


def _warnings(car: CarFeatures) -> list[str]:
    meta, out = state["meta"], []
    if car.brand not in state["known_brands"]:
        out.append(f"'{car.brand}' brendi o'quv ma'lumotida yo'q - bashorat ishonchsiz bo'lishi mumkin")
    elif car.model not in meta["brand_models"].get(car.brand, []):
        out.append(f"'{car.brand} {car.model}' modeli o'quv ma'lumotida yo'q - brend o'rtachasiga tayanadi")
    for col in ["fuel_type", "transmission", "body_type", "color", "region"]:
        if getattr(car, col) not in meta["categories"][col]:
            out.append(f"{col}='{getattr(car, col)}' noma'lum qiymat")
    return out


def _predict(cars: list[CarFeatures]) -> list[Prediction]:
    df = pd.DataFrame([c.model_dump() for c in cars])[RAW_COLUMNS]
    prices = state["model"].predict(df)
    r = state["meta"]["interval_ratio"]
    return [
        Prediction(
            price_usd=round(float(p), 0),
            range_80=PriceRange(low=round(p * r["p10"], 0), high=round(p * r["p90"], 0), coverage=0.8),
            range_50=PriceRange(low=round(p * r["p25"], 0), high=round(p * r["p75"], 0), coverage=0.5),
            warnings=_warnings(car),
        )
        for car, p in zip(cars, prices)
    ]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state, "load_seconds": state.get("loaded_in_s")}


@app.get("/model/info")
def model_info():
    m = state["metrics"]
    return {
        "model_name": m["best_model"],
        "selection_metric": m["selection_metric"],
        "test_metrics": m["final_model_test_metrics"],
        "compared_models": {k: v["test"] for k, v in m["results"].items()},
        "trained_rows": state["meta"]["trained_rows"],
        "versions": m["versions"],
    }


@app.get("/options")
def options():
    meta = state["meta"]
    return {"categories": meta["categories"], "brand_models": meta["brand_models"],
            "numeric_ranges": meta["numeric_ranges"]}


@app.post("/predict", response_model=Prediction)
def predict(car: CarFeatures):
    try:
        return _predict([car])[0]
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Bashorat xatosi: {e}") from e


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    try:
        return BatchResponse(predictions=_predict(req.cars), model_name=state["metrics"]["best_model"])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Bashorat xatosi: {e}") from e
