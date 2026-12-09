"""Configure XGBoost."""
from .features import make_model


THREADS = 4
NAME = "XGBoost"


def build_models():
    from xgboost import XGBRegressor

    return [make_model(XGBRegressor(
        max_depth=depth, n_estimators=trees, learning_rate=rate,
        tree_method="hist", n_jobs=THREADS, random_state=0,
    )) for depth, trees, rate in [(5, 650, 0.08), (7, 650, 0.08), (9, 900, 0.05)]]
