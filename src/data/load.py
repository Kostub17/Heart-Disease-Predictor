"""Load the raw heart disease dataset (CDC BRFSS 2020, Kaggle cleaned version)."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_DATA_PATH = RAW_DATA_DIR / "heart_2020_cleaned.csv"

TARGET = "HeartDisease"

EXPECTED_COLUMNS = [
    "HeartDisease", "BMI", "Smoking", "AlcoholDrinking", "Stroke",
    "PhysicalHealth", "MentalHealth", "DiffWalking", "Sex", "AgeCategory",
    "Race", "Diabetic", "PhysicalActivity", "GenHealth", "SleepTime",
    "Asthma", "KidneyDisease", "SkinCancer",
]


def load_raw_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and verify it has the expected columns.

    Args:
        path: Location of the CSV. Defaults to data/raw/heart_2020_cleaned.csv.

    Returns:
        The raw DataFrame, unmodified.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download 'heart_2020_cleaned.csv' from "
            "Kaggle (Personal Key Indicators of Heart Disease) and place it in "
            f"{RAW_DATA_DIR}."
        )

    df = pd.read_csv(path)

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")

    return df


if __name__ == "__main__":
    data = load_raw_data()
    print(f"Loaded {len(data):,} rows x {data.shape[1]} columns")
    print(data[TARGET].value_counts(normalize=True).round(4))
