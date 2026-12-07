"""Batch prediction CLI: read input CSV and write record_id/prediction output."""
from pathlib import Path
import argparse
import joblib
import pandas as pd
from features import RAW_FEATURES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "irrigation_model.joblib"


def main():
    parser = argparse.ArgumentParser(
        description="Predict irrigation water requirement from a CSV file."
    )
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run generate_data.py and train.py first."
        )

    data = pd.read_csv(args.input)
    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")

    model = joblib.load(MODEL_PATH)
    predictions = model.predict(data[RAW_FEATURES])
    output = pd.DataFrame({
        "record_id": data["record_id"] if "record_id" in data else range(1, len(data) + 1),
        "prediction": predictions.clip(min=0),
    })
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Saved {len(output)} predictions to {output_path}")


if __name__ == "__main__":
    main()
