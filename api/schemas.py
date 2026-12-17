"""API request and response schemas (pydantic)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Condition = Literal["Needs repair", "Average", "Good", "Excellent", "New"]


class CarFeatures(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "brand": "Chevrolet", "model": "Cobalt", "year": 2021, "mileage_km": 60000, "engine_l": 1.5,
        "fuel_type": "Gas-Petrol", "transmission": "Automatic", "body_type": "Sedan", "color": "White",
        "condition": "Good", "owners": 1, "region": "Tashkent",
    }})

    brand: str = Field(..., min_length=1, max_length=60, description="Brand, e.g. Chevrolet")
    model: str = Field(..., min_length=1, max_length=80, description="Model, e.g. Cobalt")
    year: int = Field(..., ge=1960, le=2027, description="Production year")
    mileage_km: float = Field(..., ge=0, le=1_000_000, description="Mileage, km")
    engine_l: float = Field(..., ge=0, le=8.0, description="Engine displacement, litres (0 for electric cars)")
    fuel_type: str = Field("Gas-Petrol", max_length=40)
    transmission: str = Field("Manual", max_length=40)
    body_type: str = Field("Sedan", max_length=40)
    color: str = Field("White", max_length=40)
    condition: Condition = "Good"
    owners: int = Field(1, ge=1, le=4, description="Number of owners (4 = 4 or more)")
    region: str = Field("Tashkent", max_length=40)


class PriceRange(BaseModel):
    low: float
    high: float
    coverage: float = Field(..., description="Coverage of the interval on the test set, e.g. 0.8 = 80%")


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
