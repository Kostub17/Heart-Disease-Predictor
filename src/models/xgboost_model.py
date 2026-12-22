"""XGBoost: gradient-boosted decision trees.

Where Random Forest trains trees independently and averages them, boosting trains
trees one after another, each new tree focusing on the mistakes of the trees before
it. It is usually the strongest model on tabular data like this.

This file is named xgboost_model.py (not xgboost.py) so it does not hide the real
`xgboost` package when Python resolves `import xgboost`.
"""

from scipy.stats import loguniform, randint, uniform
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.data.preprocess import build_preprocessor


class BalancedXGBClassifier(XGBClassifier):
    """XGBClassifier that weights classes like class_weight="balanced".

    XGBoost has no class_weight option. Its scale_pos_weight needs a fixed number
    when the model is created, but the pipeline is created before seeing any data,
    and the positive/negative ratio depends on the training data (and on each CV
    fold). So weights are computed here, at fit time, from the labels the model is
    actually trained on: each class gets weight n_samples / (2 * n_in_class), the
    same formula LR and RF use. That makes each positive count ~10x a negative.
    """

    def fit(self, X, y, sample_weight=None, **kwargs):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)


def build_pipeline(random_state: int) -> Pipeline:
    """Preprocessor + class-balanced XGBoost.

    n_jobs=1: XGBoost would otherwise use every CPU core for each model, while
    RandomizedSearchCV already runs one model per core. Both at once would put
    ~14x14 threads on 14 cores and slow everything down.
    """
    model = BalancedXGBClassifier(
        tree_method="hist",
        n_jobs=1,
        random_state=random_state,
    )
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])


PARAM_DISTRIBUTIONS = {
    # Number of boosting rounds (trees added one after another).
    "model__n_estimators": randint(100, 801),
    # How much each new tree corrects the previous ones. Smaller -> needs more
    # trees but generalizes better. Tuned together with n_estimators.
    "model__learning_rate": loguniform(0.01, 0.3),
    # Depth of each tree. Boosting uses shallow trees (3-8), unlike Random Forest.
    "model__max_depth": randint(3, 9),
    # Minimum "amount of data" needed in a leaf. Larger -> more conservative.
    "model__min_child_weight": randint(1, 21),
    # Fraction of rows each tree sees (0.6-1.0). Adds randomness, reduces overfitting.
    "model__subsample": uniform(0.6, 0.4),
    # Fraction of features each tree sees (0.5-1.0).
    "model__colsample_bytree": uniform(0.5, 0.5),
    # L2 penalty on leaf values (like C in Logistic Regression, but larger = simpler).
    "model__reg_lambda": loguniform(0.1, 10),
}
