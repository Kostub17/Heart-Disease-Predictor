"""Split the cleaned data and build the shared feature-transformation pipeline.

Order matters to avoid data leakage:
    1. Split into train/test FIRST, on the original (imbalanced) data.
    2. Fit the preprocessor (scaling means, one-hot categories) on TRAIN ONLY.
    3. Apply the fitted preprocessor to the test set.

The preprocessor is returned unfitted so it can be placed inside a scikit-learn
Pipeline together with a model. Then cross-validation re-fits it on each training
fold automatically, and the test set never influences it.

Class imbalance is NOT handled here. It is handled inside each model
(class_weight='balanced'), so the test set keeps the real-world ~9% positive rate.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.clean import (
    FEATURE_BINARY,
    FEATURE_CATEGORICAL,
    FEATURE_NUMERIC,
    FEATURE_ORDINAL,
    clean_data,
)
from src.config import load_config
from src.data.load import TARGET, load_raw_data

CONFIG = load_config()
RANDOM_STATE = CONFIG["seed"]
TEST_SIZE = CONFIG["data"]["test_size"]
DROP_DUPLICATES = CONFIG["data"]["drop_duplicates"]


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split of the cleaned data.

    Stratifying keeps the heart disease rate the same (~9%) in both sets.

    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_preprocessor() -> ColumnTransformer:
    """Create the (unfitted) transformer shared by every model.

    - Numeric + ordinal columns: standardized (mean 0, std 1). Needed for
      Logistic Regression and KNN; harmless for tree models.
    - Categorical columns: one-hot encoded. Categories not seen in training
      are ignored instead of causing an error.
    - Binary columns: already 0/1, passed through unchanged.
    """
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), FEATURE_NUMERIC + FEATURE_ORDINAL),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                FEATURE_CATEGORICAL,
            ),
            ("binary", "passthrough", FEATURE_BINARY),
        ],
        verbose_feature_names_out=False,
    )


def load_and_split(drop_duplicates: bool = DROP_DUPLICATES):
    """Convenience function: load -> clean -> split in one call.

    Returns:
        X_train, X_test, y_train, y_test
    """
    df = clean_data(load_raw_data(), drop_duplicates=drop_duplicates)
    return split_data(df)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()

    print(f"Train: {X_train.shape[0]:,} rows | positive rate {y_train.mean():.4f}")
    print(f"Test:  {X_test.shape[0]:,} rows | positive rate {y_test.mean():.4f}")

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)  # learn from train only
    X_test_t = preprocessor.transform(X_test)        # apply to test

    feature_names = preprocessor.get_feature_names_out()
    print(f"\nFeatures after transform: {len(feature_names)}")
    print(list(feature_names))
    print(f"\nTransformed train shape: {X_train_t.shape}")
    print(f"Transformed test shape:  {X_test_t.shape}")

    scaled = pd.DataFrame(X_train_t, columns=feature_names)[FEATURE_NUMERIC + FEATURE_ORDINAL]
    print("\nScaled columns on train (mean ~0, std ~1):")
    print(scaled.agg(["mean", "std"]).round(3).to_string())
