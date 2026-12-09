"""Configure Extra Trees."""
from .features import make_model


THREADS = 4
NAME = "Extra Trees"


def build_models():
    from sklearn.ensemble import ExtraTreesRegressor

    return [make_model(ExtraTreesRegressor(
        n_estimators=180, min_samples_leaf=leaf, max_features=0.65,
        n_jobs=THREADS, random_state=0,
    )) for leaf in (1, 2, 4)]
