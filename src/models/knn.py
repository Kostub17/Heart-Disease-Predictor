"""K-Nearest Neighbors: classifies a person by looking at the most similar people
in the training data.

Two things make KNN different from the other models:

1. No class_weight option. KNN's predicted probability is simply the fraction of
   the k nearest neighbors who have heart disease. Our tuning metric (PR-AUC)
   only cares about how well those probabilities RANK people, not about a 0.5
   cutoff, so imbalance is handled later by choosing a decision threshold.

2. Work happens at prediction time. KNN does no real "training"; to predict, it
   measures the distance from each new person to every training row. Measured on
   this data: ~6s (Euclidean) to ~17s (Manhattan) to predict one full-size CV fold,
   so tuning on the full training set takes a few minutes in parallel.
"""

from scipy.stats import randint
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.data.preprocess import build_preprocessor


def build_pipeline(random_state: int) -> Pipeline:
    """Preprocessor + KNN.

    random_state is accepted for a consistent interface with the other models;
    KNN itself has no randomness.
    """
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", KNeighborsClassifier()),
    ])


PARAM_DISTRIBUTIONS = {
    # Number of neighbors. Small k -> noisy, only k+1 possible probability values
    # (k=5 gives just 0, 0.2, ..., 1.0), which hurts PR-AUC. Larger k -> smoother.
    "model__n_neighbors": randint(5, 201),
    # "uniform": every neighbor's vote counts equally.
    # "distance": closer neighbors count more.
    "model__weights": ["uniform", "distance"],
    # Distance measure: 1 = Manhattan (sum of absolute differences),
    #                   2 = Euclidean (straight-line distance).
    "model__p": [1, 2],
}
