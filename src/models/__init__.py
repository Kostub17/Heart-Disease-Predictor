"""Model registry: maps the names used in config.yaml to model modules.

To add a model, create src/models/<name>.py with build_pipeline() and
PARAM_DISTRIBUTIONS, then add it to MODEL_REGISTRY below.
"""

from types import ModuleType

from src.models import knn, logistic, random_forest, xgboost_model

MODEL_REGISTRY: dict[str, ModuleType] = {
    "logistic": logistic,
    "knn": knn,
    "random_forest": random_forest,
    "xgboost": xgboost_model,
}


def get_model(name: str) -> ModuleType:
    """Return the module for a model name from config.yaml.

    Raises:
        ValueError: If the name is not registered.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available models: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name]
