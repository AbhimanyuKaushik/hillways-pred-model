
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


app = FastAPI(
    title="HillWays Smart Parking ML API",
    version="1.0.0"
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "parking_best_model.joblib"
)

FEATURE_COLUMNS = [
    "parking_id",
    "total_spaces",
    "vehicle_type",
    "day_of_week",
    "month",
    "season",
    "is_weekend",
    "is_holiday",
    "weather",
    "temperature_c",
    "local_event",
    "traffic_level",
    "parking_fee_per_hour",
    "security_rating",
    "cctv_available",
    "lighting_available",
    "hour",
    "day",
    "weekday_number",
    "year",
]


class ParkingInput(BaseModel):
    parking_id: str
    total_spaces: int = Field(gt=0, le=10000)
    vehicle_type: str
    day_of_week: str
    month: int = Field(ge=1, le=12)
    season: str
    is_weekend: int = Field(ge=0, le=1)
    is_holiday: int = Field(ge=0, le=1)
    weather: str
    temperature_c: float
    local_event: str
    traffic_level: str
    parking_fee_per_hour: float = Field(ge=0)
    security_rating: int = Field(ge=1, le=5)
    cctv_available: int = Field(ge=0, le=1)
    lighting_available: int = Field(ge=0, le=1)
    hour: int = Field(ge=0, le=23)
    day: int = Field(ge=1, le=31)
    weekday_number: int = Field(ge=0, le=6)
    year: int


@app.on_event("startup")
def load_parking_model():
    global model

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {
        "success": True,
        "message": "HillWays ML API is running"
    }


@app.post("/predict")
def predict(data: ParkingInput):

    try:
        input_row = data.model_dump()

        input_df = pd.DataFrame(
            [input_row],
            columns=FEATURE_COLUMNS
        )

        prediction = float(model.predict(input_df)[0])

        occupancy = float(
            np.clip(prediction, 0, 1)
        )

        occupied = round(
            data.total_spaces * occupancy
        )

        available = max(
            0,
            data.total_spaces - occupied
        )

        return {
            "success": True,
            "parking_id": data.parking_id,
            "predicted_occupancy": round(
                occupancy * 100, 2
            ),
            "occupied_spaces": occupied,
            "available_spaces": available,
            "total_spaces": data.total_spaces,
            "message": (
                "This is an ML estimate, "
                "not a live sensor count."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


app = FastAPI(
    title="HillWays Smart Parking ML API",
    version="1.0.0"
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "parking_best_model.joblib"
)

FEATURE_COLUMNS = [
    "parking_id",
    "total_spaces",
    "vehicle_type",
    "day_of_week",
    "month",
    "season",
    "is_weekend",
    "is_holiday",
    "weather",
    "temperature_c",
    "local_event",
    "traffic_level",
    "parking_fee_per_hour",
    "security_rating",
    "cctv_available",
    "lighting_available",
    "hour",
    "day",
    "weekday_number",
    "year",
]


class ParkingInput(BaseModel):
    parking_id: str
    total_spaces: int = Field(gt=0, le=10000)
    vehicle_type: str
    day_of_week: str
    month: int = Field(ge=1, le=12)
    season: str
    is_weekend: int = Field(ge=0, le=1)
    is_holiday: int = Field(ge=0, le=1)
    weather: str
    temperature_c: float
    local_event: str
    traffic_level: str
    parking_fee_per_hour: float = Field(ge=0)
    security_rating: int = Field(ge=1, le=5)
    cctv_available: int = Field(ge=0, le=1)
    lighting_available: int = Field(ge=0, le=1)
    hour: int = Field(ge=0, le=23)
    day: int = Field(ge=1, le=31)
    weekday_number: int = Field(ge=0, le=6)
    year: int


@app.on_event("startup")
def load_parking_model():
    global model

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {
        "success": True,
        "message": "HillWays ML API is running"
    }


@app.post("/predict")
def predict(data: ParkingInput):

    try:
        input_row = data.model_dump()

        input_df = pd.DataFrame(
            [input_row],
            columns=FEATURE_COLUMNS
        )

        prediction = float(model.predict(input_df)[0])

        occupancy = float(
            np.clip(prediction, 0, 1)
        )

        occupied = round(
            data.total_spaces * occupancy
        )

        available = max(
            0,
            data.total_spaces - occupied
        )

        return {
            "success": True,
            "parking_id": data.parking_id,
            "predicted_occupancy": round(
                occupancy * 100, 2
            ),
            "occupied_spaces": occupied,
            "available_spaces": available,
            "total_spaces": data.total_spaces,
            "message": (
                "This is an ML estimate, "
                "not a live sensor count."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
