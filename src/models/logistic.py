"""Logistic Regression: a simple, interpretable baseline.

Each model file in src/models/ provides the same two things:
    build_pipeline(random_state) -> an unfitted Pipeline (preprocessor + model)
    PARAM_DISTRIBUTIONS          -> hyperparameter ranges for RandomizedSearchCV

Parameter names are prefixed with "model__" because the model is the step named
"model" inside the Pipeline; that is how scikit-learn routes them to it.
"""

from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.preprocess import build_preprocessor


def build_pipeline(random_state: int) -> Pipeline:
    """Preprocessor + Logistic Regression.

    class_weight="balanced" makes mistakes on the rare positive class (~9%)
    count ~10x more during training, instead of resampling the data.
    """
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=random_state,
    )
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])


# C = inverse regularization strength. Small C -> simpler model (stronger penalty
# on large coefficients); large C -> fits the training data more closely.
# Sampled on a log scale so 0.001-0.01 is explored as much as 10-100.
PARAM_DISTRIBUTIONS = {
    "model__C": loguniform(1e-3, 1e2),
}
