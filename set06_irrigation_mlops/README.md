# Set 06 – Precision Farming Irrigation MLOps

Predict the water requirement (m³) for the next 24 hours.

## Six Python files

1. `generate_data.py` – creates V1 (800 rows, seed 42), V2 (400 rows, seed 43), and 60/20/20 splits (seed 21).
2. `features.py` – reusable feature engineering and feature-store export.
3. `train.py` – Ridge, Random Forest and tuned Extra Trees; validation comparison; RMSE, MAE, R²; MLflow tracking and model registration.
4. `workflow.py` – Prefect orchestration.
5. `api.py` – FastAPI `/health` and `/predict`, with input validation.
6. `predict.py` – batch CSV prediction using `--input` and `--output`.

## Setup (Python 3.10 or 3.11 recommended)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the complete pipeline

```bash
python workflow.py
```

Or run each stage:

```bash
python generate_data.py
python features.py --input data/raw/irrigation_v1.csv --output feature_store/irrigation_v1_features.csv
python features.py --input data/raw/irrigation_v2.csv --output feature_store/irrigation_v2_features.csv
python train.py
```

The final model is saved to `models/irrigation_model.joblib`; evaluation metrics are saved to `models/evaluation_report.json`. MLflow tracking data is stored locally in `mlruns/`.

## Start the API

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Test health:

```bash
curl http://127.0.0.1:8000/health
```

Example prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"field_area\":2.5,\"soil_moisture\":25,\"forecast_temperature\":32,\"forecast_rainfall\":5,\"wind_speed\":12,\"crop_stage\":3,\"irrigation_efficiency\":80,\"sandy_soil\":1}"
```

## Batch prediction

```bash
python predict.py --input data/raw/irrigation_v1.csv --output predictions.csv
```

Output columns: `record_id`, `prediction`.

## Important Set 06 rules

- Target: `water_requirement_m3`.
- V1: 800 records; V2: 400 changed-condition records.
- Split: 60% training, 20% validation, 20% locked test, random state 21.
- Regression baseline: Ridge Regression.
- Primary metric: RMSE; also report MAE and R².
- Model selection is based on validation RMSE. Locked test sets are evaluated only after selection.
- `record_id` is an identifier and is never used as a model feature.
- Features are engineered identically in training and inference.

**Exam note:** Keep the original question paper's Set 06 formula and ranges as the authority. This project implements its normalized-input risk/response formulation; verify the instructor's intended normalization convention for `crop_stage` before final submission.
