"""Configure LightGBM."""
from .features import make_model


THREADS = 4
NAME = "LightGBM"


def build_models():
    from lightgbm import LGBMRegressor

    return [make_model(LGBMRegressor(
        num_leaves=leaves, min_child_samples=minimum, n_estimators=trees,
        learning_rate=rate, verbosity=-1, n_jobs=THREADS, random_state=0,
    )) for leaves, minimum, trees, rate in [(31, 20, 700, 0.07), (63, 15, 850, 0.06), (127, 10, 1000, 0.05)]]
