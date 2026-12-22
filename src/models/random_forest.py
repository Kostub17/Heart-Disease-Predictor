"""Random Forest: many decision trees, each trained on a random sample of rows and
features, whose predictions are averaged.

Unlike Logistic Regression, trees can capture non-linear effects (e.g. the U-shaped
link between sleep and heart disease) and interactions (e.g. age x diabetes)
without hand-made features. Scaling does not affect trees; the shared preprocessor
is still used so every model sees identical inputs.
"""

from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data.preprocess import build_preprocessor


def build_pipeline(random_state: int) -> Pipeline:
    """Preprocessor + Random Forest.

    class_weight="balanced_subsample" re-computes the class weights on each tree's
    own bootstrap sample (the forest version of class_weight="balanced").
    """
    model = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=random_state,
    )
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])


PARAM_DISTRIBUTIONS = {
    # Number of trees. More trees -> more stable averages, slower; rarely overfits.
    "model__n_estimators": randint(100, 401),
    # Maximum depth of each tree. Deeper -> more complex patterns, more overfitting.
    "model__max_depth": [8, 12, 16, 20, None],
    # Minimum people in each final leaf. Larger leaves give smoother, better-ranked
    # probabilities and much smaller trees (less memory); 1 would memorize rows.
    "model__min_samples_leaf": randint(5, 101),
    # Fraction of features each split may consider. Lower -> more varied trees.
    "model__max_features": ["sqrt", 0.3, 0.5],
}
