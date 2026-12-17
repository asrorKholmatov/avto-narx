"""Predict a car price with the saved best model.

Example:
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
    return joblib.load(MODEL_PATH)  # run from a place where the src/ package is importable


def predict_price(model, cars):
    """cars: a dict or a list of dicts with the RAW_COLUMNS keys. Returns prices in USD."""
    df = pd.DataFrame([cars] if isinstance(cars, dict) else cars)
    return model.predict(df)


def main():
    p = argparse.ArgumentParser(description="OLX car price prediction (USD)")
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
    print(f"Model: {meta['best_model']}  (median test error ~{meta['final_model_test_metrics']['MedAPE_%']:.0f}%)")
    print(f"{a.brand} {a.model} {a.year}, {a.mileage:,.0f} km  ->  estimated price: ${price:,.0f}")


if __name__ == "__main__":
    main()
