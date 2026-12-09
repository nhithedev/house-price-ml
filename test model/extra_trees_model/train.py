"""Chọn cấu hình theo MAE validation rồi lưu pipeline đã huấn luyện."""
import json
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from data import FOLDER, read_split
from extra_trees_model.evaluate import metrics
from extra_trees_model.features import RAW_COLS, TARGET
from extra_trees_model.models import NAME, THREADS, build_models


def train(folder=FOLDER):
    train_data, val = read_split("train"), read_split("val")
    x_train, y_train = train_data[RAW_COLS], train_data[TARGET]
    x_val, y_val = val[RAW_COLS], val[TARGET]
    models = build_models()
    grid = []
    best_model, best_scores, best_params = None, None, None
    with threadpool_limits(limits=THREADS):
        for model in models:
            started = perf_counter()
            model.fit(x_train, y_train)
            estimator = model.regressor_.named_steps["est"]
            params = {
                key: value for key, value in estimator.get_params().items()
                if value is not None and not (isinstance(value, float) and not np.isfinite(value))
            }
            scores = metrics(y_val, model.predict(x_val))
            grid.append({"params": params, "seconds": round(perf_counter() - started, 2), **scores})
            print(f"{NAME} {len(grid)}/{len(models)} | val MAE {scores['mae']:.3f}", flush=True)
            if best_scores is None or scores["mae"] < best_scores["mae"]:
                best_model, best_scores, best_params = model, scores, params

        model_file = folder / "model.joblib"
        joblib.dump(best_model, model_file, compress=3)
        sample = x_val.iloc[:8]
        np.testing.assert_allclose(joblib.load(model_file).predict(sample), best_model.predict(sample))

    result = {"name": NAME, "model_file": model_file.name, "params": best_params,
              "grid": grid, "val": best_scores}
    (folder / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    train()
