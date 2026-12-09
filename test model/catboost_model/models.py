"""Configure CatBoost."""
from .features import CAT_COLS, make_model


THREADS = 4
NAME = "CatBoost"


def build_models():
    from catboost import CatBoostRegressor

    configs = [(6, 900, 0.08), (8, 1000, 0.07), (10, 1100, 0.05)]
    models = []
    for depth, trees, rate in configs:
        estimator = CatBoostRegressor(
            depth=depth, iterations=trees, learning_rate=rate,
            cat_features=tuple(CAT_COLS), thread_count=THREADS, random_seed=0,
            verbose=False, allow_writing_files=False,
        )
        models.append(make_model(estimator))
    return models
