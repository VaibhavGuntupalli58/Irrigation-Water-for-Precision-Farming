"""Reusable Set 06 feature engineering and feature-store export."""
from pathlib import Path
import argparse
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "field_area", "soil_moisture", "forecast_temperature",
    "forecast_rainfall", "wind_speed", "crop_stage",
    "irrigation_efficiency", "sandy_soil",
]
ENGINEERED_FEATURES = [
    "soil_moisture_deficit", "heat_wind_index", "effective_rainfall",
]
ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply identical deterministic transformations during training and inference."""
    missing = [c for c in RAW_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    result = frame.copy()
    result["soil_moisture_deficit"] = 45.0 - result["soil_moisture"]
    result["heat_wind_index"] = result["forecast_temperature"] * result["wind_speed"]
    result["effective_rainfall"] = result["forecast_rainfall"] * (
        1.0 + 0.20 * result["sandy_soil"]
    )
    return result


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible feature transformer."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_features(pd.DataFrame(X, columns=RAW_FEATURES))[ALL_FEATURES]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/irrigation_v1.csv")
    parser.add_argument("--output", default="feature_store/irrigation_v1_features.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    input_path = root / args.input
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path)
    engineered = add_features(data)
    engineered.to_csv(output_path, index=False)
    print(f"Saved reusable feature file: {output_path}")


if __name__ == "__main__":
    main()
