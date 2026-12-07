"""Prefect workflow: data generation, feature export and model training."""
from pathlib import Path
import subprocess
import sys
from prefect import flow, task

ROOT = Path(__file__).resolve().parent


@task(name="Generate-and-split-data")
def generate_data():
    subprocess.run([sys.executable, str(ROOT / "generate_data.py")], check=True)


@task(name="Build-feature-store")
def build_feature_store():
    subprocess.run([
        sys.executable, str(ROOT / "features.py"),
        "--input", "data/raw/irrigation_v1.csv",
        "--output", "feature_store/irrigation_v1_features.csv",
    ], cwd=ROOT, check=True)
    subprocess.run([
        sys.executable, str(ROOT / "features.py"),
        "--input", "data/raw/irrigation_v2.csv",
        "--output", "feature_store/irrigation_v2_features.csv",
    ], cwd=ROOT, check=True)


@task(name="Train-and-evaluate-models")
def train_models():
    subprocess.run([sys.executable, str(ROOT / "train.py")], cwd=ROOT, check=True)


@flow(name="Set-06-Irrigation-MLOps-Pipeline")
def irrigation_mlops_flow():
    generate_data()
    build_feature_store()
    train_models()


if __name__ == "__main__":
    irrigation_mlops_flow()
