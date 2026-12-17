"""API testlari: .venv-ml/bin/pytest -q"""
import pytest
from fastapi.testclient import TestClient

from api.main import app

CAR = {"brand": "Chevrolet", "model": "Cobalt", "year": 2021, "mileage_km": 60000, "engine_l": 1.5,
       "fuel_type": "Gas-Petrol", "transmission": "Automatic", "body_type": "Sedan", "color": "White",
       "condition": "Good", "owners": 1, "region": "Tashkent"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # lifespan (model yuklash) ishga tushadi
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["model_name"] in info["compared_models"]
    assert 0 < info["test_metrics"]["R2"] <= 1


def test_options(client):
    o = client.get("/options").json()
    assert "Chevrolet" in o["brand_models"] and "Cobalt" in o["brand_models"]["Chevrolet"]


def test_predict_plausible(client):
    d = client.post("/predict", json=CAR).json()
    assert 5_000 < d["price_usd"] < 20_000
    assert d["range_80"]["low"] < d["range_50"]["low"] <= d["price_usd"] <= d["range_50"]["high"] < d["range_80"]["high"]
    assert d["warnings"] == []


def test_newer_car_costs_more(client):
    old = client.post("/predict", json={**CAR, "year": 2012, "mileage_km": 200000}).json()["price_usd"]
    new = client.post("/predict", json=CAR).json()["price_usd"]
    assert new > old


def test_unknown_brand_warns(client):
    d = client.post("/predict", json={**CAR, "brand": "NoSuchBrand", "model": "X1"}).json()
    assert d["price_usd"] > 0 and d["warnings"]


def test_validation_error(client):
    assert client.post("/predict", json={**CAR, "year": 1800}).status_code == 422
    assert client.post("/predict", json={**CAR, "condition": "Broken"}).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"cars": [CAR, {**CAR, "model": "Gentra", "year": 2015}]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2


def test_index_page(client):
    assert "Avtomobil narxi" in client.get("/").text
