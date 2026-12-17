"""API so'rov va javob sxemalari (pydantic)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Condition = Literal["Needs repair", "Average", "Good", "Excellent", "New"]


class CarFeatures(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "brand": "Chevrolet", "model": "Cobalt", "year": 2021, "mileage_km": 60000, "engine_l": 1.5,
        "fuel_type": "Gas-Petrol", "transmission": "Automatic", "body_type": "Sedan", "color": "White",
        "condition": "Good", "owners": 1, "region": "Tashkent",
    }})

    brand: str = Field(..., min_length=1, max_length=60, description="Brend, masalan Chevrolet")
    model: str = Field(..., min_length=1, max_length=80, description="Model, masalan Cobalt")
    year: int = Field(..., ge=1960, le=2027, description="Ishlab chiqarilgan yil")
    mileage_km: float = Field(..., ge=0, le=1_000_000, description="Probeg, km")
    engine_l: float = Field(..., ge=0, le=8.0, description="Dvigatel hajmi, litr (elektromobil uchun 0)")
    fuel_type: str = Field("Gas-Petrol", max_length=40)
    transmission: str = Field("Manual", max_length=40)
    body_type: str = Field("Sedan", max_length=40)
    color: str = Field("White", max_length=40)
    condition: Condition = "Good"
    owners: int = Field(1, ge=1, le=4, description="Egalari soni (4 = 4 va undan ko'p)")
    region: str = Field("Tashkent", max_length=40)


class PriceRange(BaseModel):
    low: float
    high: float
    coverage: float = Field(..., description="Oraliqning test to'plamidagi qamrovi, masalan 0.8 = 80%")


class Prediction(BaseModel):
    price_usd: float
    range_80: PriceRange
    range_50: PriceRange
    warnings: list[str] = []


class BatchRequest(BaseModel):
    cars: list[CarFeatures] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    model_name: str
