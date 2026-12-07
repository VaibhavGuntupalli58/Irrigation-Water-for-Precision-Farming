"""Generate Set 06 synthetic irrigation datasets and reproducible splits."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

FEATURES = [
    "field_area", "soil_moisture", "forecast_temperature",
    "forecast_rainfall", "wind_speed", "crop_stage",
    "irrigation_efficiency", "sandy_soil",
]
TARGET = "water_requirement_m3"

# Physical bounds from Set 06.
BOUNDS = {
    "field_area": (0.5, 5.0),
    "soil_moisture": (10, 45),
    "forecast_temperature": (20, 44),
    "forecast_rainfall": (0, 35),
    "wind_speed": (0, 30),
    "crop_stage": (1, 5),
    "irrigation_efficiency": (45, 95),
}
INTEGER_COLUMNS = {"crop_stage"}
BINARY_COLUMNS = {"sandy_soil"}


def generate_dataset(n_records: int, seed: int, version: str) -> pd.DataFrame:
    """Generate one dataset using the Set 06 distribution and response formula."""
    rng = np.random.default_rng(seed)
    normalized = {}

    for name, (low, high) in BOUNDS.items():
        if version == "V2":
            if name == "soil_moisture":
                z = rng.uniform(0.0, 0.75, n_records)
            elif name == "forecast_temperature":
                z = rng.uniform(0.25, 1.0, n_records)
            elif name == "forecast_rainfall":
                z = rng.uniform(0.0, 0.75, n_records)
            elif name == "wind_speed":
                z = rng.uniform(0.25, 1.0, n_records)
            else:
                z = rng.uniform(0.0, 1.0, n_records)
        else:
            z = rng.uniform(0.0, 1.0, n_records)

        if name in INTEGER_COLUMNS:
            physical = np.rint(low + z * (high - low))
            z = (physical - low) / (high - low)
        else:
            physical = low + z * (high - low)
        normalized[name] = z
        normalized[f"__{name}"] = physical

    normalized["sandy_soil"] = rng.binomial(1, 0.5, n_records)

    a = normalized["field_area"]
    b = normalized["soil_moisture"]
    c = normalized["forecast_temperature"]
    d = normalized["forecast_rainfall"]
    e = normalized["wind_speed"]
    f = normalized["crop_stage"]  # crop stage is represented on its 1–5 physical index scale
    g = normalized["irrigation_efficiency"]
    h = normalized["sandy_soil"]

    # Set 06 response formula, using normalized draws for a–g and binary h.
    mean_response = 10 + (0.5 + 4.5 * a) * (
        12 + 20 * (1 - b) + 18 * c + 10 * e + 15 * f + 12 * h - 20 * d
    ) / (0.45 + 0.5 * g)

    noise = rng.normal(0, 12, n_records)
    target = np.maximum(0, mean_response + noise)

    data = pd.DataFrame({
        "record_id": [f"{version}_{i:04d}" for i in range(1, n_records + 1)],
        **{name: normalized[f"__{name}"] for name in BOUNDS},
        "sandy_soil": normalized["sandy_soil"],
        TARGET: target,
    })
    return data


def save_splits(df: pd.DataFrame, prefix: str) -> None:
    """Create 60/20/20 train/validation/locked-test splits (seed 21)."""
    train, temp = train_test_split(df, test_size=0.40, random_state=21)
    validation, test = train_test_split(temp, test_size=0.50, random_state=21)
    for split_name, split_df in (
        ("train", train), ("validation", validation), ("test", test)
    ):
        split_df.sort_values("record_id").to_csv(
            PROCESSED_DIR / f"{prefix}_{split_name}.csv", index=False
        )


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    v1 = generate_dataset(800, 42, "V1")
    v2 = generate_dataset(400, 43, "V2")
    v1.to_csv(RAW_DIR / "irrigation_v1.csv", index=False)
    v2.to_csv(RAW_DIR / "irrigation_v2.csv", index=False)
    save_splits(v1, "v1")
    save_splits(v2, "v2")
    print("Created V1 (800) and V2 (400), with 60/20/20 splits.")
    print(f"Raw data: {RAW_DIR}")
    print(f"Splits:   {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
