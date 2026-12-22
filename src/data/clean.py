"""Clean the raw heart disease data: encode types consistently and sanity-check values.

This step only fixes how values are represented. It does NOT scale, one-hot encode,
split, or rebalance the data. Those happen in preprocess.py, after the train/test
split, so no information from the test set leaks into training.
"""

import pandas as pd

from src.data.load import TARGET, load_raw_data

# Yes/No columns -> 1/0 (the target is included)
BINARY_COLUMNS = [
    "HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "DiffWalking",
    "PhysicalActivity", "Asthma", "KidneyDisease", "SkinCancer",
]

# Ordered categories -> integers that keep their order
AGE_ORDER = [
    "18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
    "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older",
]
GENHEALTH_ORDER = ["Poor", "Fair", "Good", "Very good", "Excellent"]
ORDINAL_COLUMNS = {
    "AgeCategory": AGE_ORDER,
    "GenHealth": GENHEALTH_ORDER,
}

# Unordered categories: kept as text, one-hot encoded later in preprocess.py.
# Sex and Race are also kept for subgroup (fairness) analysis.
CATEGORICAL_COLUMNS = ["Sex", "Race", "Diabetic"]

# Already-numeric columns, with the range of values that makes sense
NUMERIC_RANGES = {
    "BMI": (10, 100),
    "PhysicalHealth": (0, 30),  # days of poor physical health in past 30 days
    "MentalHealth": (0, 30),    # days of poor mental health in past 30 days
    "SleepTime": (1, 24),       # average hours of sleep per day
}
NUMERIC_COLUMNS = list(NUMERIC_RANGES)

# Feature groups for preprocess.py (everything except the target)
FEATURE_BINARY = [c for c in BINARY_COLUMNS if c != TARGET]
FEATURE_ORDINAL = list(ORDINAL_COLUMNS)
FEATURE_NUMERIC = NUMERIC_COLUMNS
FEATURE_CATEGORICAL = CATEGORICAL_COLUMNS


def _encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    for col in BINARY_COLUMNS:
        unexpected = set(df[col].unique()) - {"Yes", "No"}
        if unexpected:
            raise ValueError(f"Column '{col}' has unexpected values: {unexpected}")
        df[col] = (df[col] == "Yes").astype(int)
    return df


def _encode_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    for col, order in ORDINAL_COLUMNS.items():
        unexpected = set(df[col].unique()) - set(order)
        if unexpected:
            raise ValueError(f"Column '{col}' has unexpected values: {unexpected}")
        df[col] = df[col].map({level: i for i, level in enumerate(order)})
    return df


def _check_numeric_ranges(df: pd.DataFrame) -> None:
    for col, (low, high) in NUMERIC_RANGES.items():
        out_of_range = ~df[col].between(low, high)
        if out_of_range.any():
            raise ValueError(
                f"Column '{col}' has {out_of_range.sum()} values outside [{low}, {high}]"
            )


def clean_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Return a cleaned copy of the raw data.

    Args:
        df: Raw DataFrame from load_raw_data().
        drop_duplicates: Remove rows that are exact copies of another row.
            Duplicates could end up in both train and test sets and inflate scores.

    Returns:
        A new DataFrame with binary columns as 0/1, ordinal columns as ordered
        integers, unordered categories as text, and numeric columns checked.
    """
    df = df.copy()

    if df.isna().any().any():
        raise ValueError(f"Missing values found:\n{df.isna().sum()[df.isna().sum() > 0]}")

    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)

    df = _encode_binary(df)
    df = _encode_ordinal(df)
    _check_numeric_ranges(df)

    return df


if __name__ == "__main__":
    raw = load_raw_data()
    cleaned = clean_data(raw)
    print(f"Raw rows:     {len(raw):,}")
    print(f"Cleaned rows: {len(cleaned):,} ({len(raw) - len(cleaned):,} duplicates removed)")
    print(f"Heart disease rate: {cleaned[TARGET].mean():.4f}")
    print("\nColumn types after cleaning:")
    print(cleaned.dtypes.to_string())
    print("\nFirst 3 rows:")
    print(cleaned.head(3).to_string())
