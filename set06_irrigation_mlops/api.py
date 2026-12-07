"""FastAPI serving layer for the Set 06 irrigation regression model."""
from pathlib import Path
import argparse
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from features import RAW_FEATURES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "irrigation_model.joblib"

app = FastAPI(
    title="Precision Farming Irrigation API",
    description="Predicts the next 24-hour irrigation water requirement in cubic metres.",
    version="1.0.0",
)


class IrrigationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field_area: float = Field(gt=0, ge=0.5, le=5.0)
    soil_moisture: float = Field(ge=10, le=45)
    forecast_temperature: float = Field(ge=20, le=44)
    forecast_rainfall: float = Field(ge=0, le=35)
    wind_speed: float = Field(ge=0, le=30)
    crop_stage: int = Field(ge=1, le=5)
    irrigation_efficiency: float = Field(ge=45, le=95)
    sandy_soil: int = Field(ge=0, le=1)


def get_model():
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model not found. Run generate_data.py and train.py first.",
        )
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "healthy", "model_available": MODEL_PATH.exists()}


@app.post("/predict")
def predict(request: IrrigationRequest):
    model = get_model()
    row = pd.DataFrame([request.model_dump()], columns=RAW_FEATURES)
    prediction = float(model.predict(row)[0])
    return {
        "water_requirement_m3": round(max(0.0, prediction), 2),
        "unit": "cubic metres",
        "message": "Estimated irrigation water requirement for the next 24 hours",
    }


def run_self_tests():
    """Small valid/invalid-input smoke test used by GitHub Actions."""
    from fastapi.testclient import TestClient

    client = TestClient(app)
    valid = {
        "field_area": 2.5, "soil_moisture": 25,
        "forecast_temperature": 32, "forecast_rainfall": 5,
        "wind_speed": 12, "crop_stage": 3,
        "irrigation_efficiency": 80, "sandy_soil": 1,
    }
    health_response = client.get("/health")
    assert health_response.status_code == 200
    valid_response = client.post("/predict", json=valid)
    assert valid_response.status_code == 200, valid_response.text
    assert "water_requirement_m3" in valid_response.json()

    invalid = dict(valid)
    invalid["field_area"] = 0
    invalid_response = client.post("/predict", json=invalid)
    assert invalid_response.status_code == 422
    print("PASS: health, valid prediction and invalid-input rejection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_tests()
    else:
        import uvicorn
        uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False)
