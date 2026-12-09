"""Chấm pipeline đã lưu trên test và phân tích sai số."""
import json

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from data import FOLDER, read_split
from extra_trees_model.evaluate import bootstrap_ci, breakdown, by_group, metrics
from extra_trees_model.features import RAW_COLS, TARGET
from extra_trees_model.models import NAME, THREADS


def evaluate(folder=FOLDER):
    test = read_split("test")
    actual = test[TARGET]
    with threadpool_limits(limits=THREADS):
        pred = joblib.load(folder / "model.joblib").predict(test[RAW_COLS])

    scores = metrics(actual, pred)
    scores["ci95"] = bootstrap_ci(actual, pred)
    area = test["dien_tich"]
    errors = test.assign(du_doan=pred, sai_so=pred - actual).reindex(
        columns=["tinh", "quan_huyen", "dien_tich", TARGET, "du_doan", "sai_so"]
    )
    worst = errors.loc[errors["sai_so"].abs().nlargest(8).index].round(1)
    result = {
        "name": NAME,
        "test": scores,
        "test_total_billion": metrics(actual * area / 1000, pred * area / 1000),
        "test_by_group": by_group(test, pred).to_dict("index"),
        "breakdown": {
            TARGET: breakdown(test, pred, TARGET, [0, 60, 100, 150, 200, 1000],
                              ["<60", "60-100", "100-150", "150-200", ">=200"]),
            "dien_tich": breakdown(test, pred, "dien_tich", [0, 30, 50, 80, 1000],
                                   ["<30", "30-50", "50-80", ">=80"]),
        },
        "bias_mean_error": float(np.mean(pred - actual)),
        "worst": worst.to_dict("records"),
    }
    (folder / "test_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"{NAME} | test MAE {scores['mae']:.3f}", flush=True)


if __name__ == "__main__":
    evaluate()
