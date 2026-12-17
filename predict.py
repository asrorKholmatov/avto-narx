"""Saqlangan eng yaxshi model bilan mashina narxini bashorat qilish.

Misol:
  .venv-ml/bin/python predict.py
  .venv-ml/bin/python predict.py --brand Chevrolet --model Cobalt --year 2021 --mileage 60000 \
      --engine 1.5 --fuel Gas-Petrol --transmission Automatic --body Sedan --color White \
      --condition Good --owners 1 --region Tashkent
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def load_model():
    return joblib.load(MODEL_PATH)  # src/ moduli import qilinadigan joyda ishga tushiring


def predict_price(model, cars):
    """cars: dict yoki dict'lar ro'yxati (RAW_COLUMNS ustunlari bilan). USD narx qaytaradi."""
    df = pd.DataFrame([cars] if isinstance(cars, dict) else cars)
    return model.predict(df)


def main():
    p = argparse.ArgumentParser(description="OLX mashina narxi bashorati (USD)")
    p.add_argument("--brand", default="Chevrolet")
    p.add_argument("--model", default="Cobalt")
    p.add_argument("--year", type=int, default=2021)
    p.add_argument("--mileage", type=float, default=60000)
    p.add_argument("--engine", type=float, default=1.5)
    p.add_argument("--fuel", default="Gas-Petrol")
    p.add_argument("--transmission", default="Automatic")
    p.add_argument("--body", default="Sedan")
    p.add_argument("--color", default="White")
    p.add_argument("--condition", default="Good",
                   choices=["Needs repair", "Average", "Good", "Excellent", "New"])
    p.add_argument("--owners", type=int, default=1)
    p.add_argument("--region", default="Tashkent")
    a = p.parse_args()

    car = {"brand": a.brand, "model": a.model, "year": a.year, "mileage_km": a.mileage,
           "engine_l": a.engine, "fuel_type": a.fuel, "transmission": a.transmission,
           "body_type": a.body, "color": a.color, "condition": a.condition,
           "owners": a.owners, "region": a.region}
    meta = json.loads((ROOT / "models" / "metrics.json").read_text())
    price = predict_price(load_model(), car)[0]
    print(f"Model: {meta['best_model']}  (test median xato ~{meta['final_model_test_metrics']['MedAPE_%']:.0f}%)")
    print(f"{a.brand} {a.model} {a.year}, {a.mileage:,.0f} km  ->  taxminiy narx: ${price:,.0f}")


if __name__ == "__main__":
    main()
