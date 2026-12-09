"""Huấn luyện lại 5 mô hình cuối trên TRAIN của bộ chia strict, chấm train / val / test và lưu cho web demo.

    python -m src.train                       # cả 5 mô hình
    python -m src.train --only xgboost ridge

Tham số: src/models.py (đã dò ở src/tune_v2.py, chọn bằng val). Test chỉ được CHẤM, không dùng để chọn gì.
Điểm CV (5 fold, StratifiedGroupKFold trên train+val) và sai số out-of-fold đọc từ results/tuned/*.json
(chạy bằng src/tune_v2.py; trung vị từ results/strict/median.json).

Ghi: server/models/<tên>.joblib và server/models/metrics.json (train / val / test / CV / tham số / khoảng dự đoán 80%).
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluate import by_group, metrics
from src.features import TARGET
from src.features_v2 import RAW_COLS_V2, make_model_v2
from src.models import DEFAULT_MODEL, LABELS, ORDER, PARAMS, get_estimator
from src.split_strict import load_splits

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "server" / "models"
M_SMOOTH = 1.0                      # làm mịn target encoding (chọn bằng CV)
ALPHA = 0.2                         # khoảng dự đoán 80%: phân vị 10% và 90% của log(giá thật / giá dự đoán)


def load_cv(name):
    p = ROOT / "results" / ("strict" if name == "median" else "tuned") / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def interval_quantiles(name, pool, val, model):
    """Phân vị của log(thực tế / dự đoán) trên sai số out-of-fold (train+val); không có thì dùng val."""
    r = load_cv(name)
    if r and "oof_pred" in r:
        y, p = pool[TARGET].to_numpy(), np.asarray(r["oof_pred"])
    else:
        y, p = val[TARGET].to_numpy(), model.predict(val[RAW_COLS_V2])
    return [float(q) for q in np.quantile(np.log(y / p), [ALPHA / 2, 1 - ALPHA / 2])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    train, val, test = load_splits()
    pool = pd.concat([train, val], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "metrics.json"
    res = json.loads(path.read_text(encoding="utf-8")).get("models", {}) if path.exists() and a.only else {}
    for name in ORDER:
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        model = make_model_v2(get_estimator(name, a.threads), use_te=True, use_der=True, m=M_SMOOTH)
        model.fit(train[RAW_COLS_V2], train[TARGET])
        P = {s: model.predict(d[RAW_COLS_V2]) for s, d in (("train", train), ("val", val), ("test", test))}
        lo_q, hi_q = interval_quantiles(name, pool, val, model)
        inside = (test[TARGET].to_numpy() >= P["test"] * np.exp(lo_q)) & (test[TARGET].to_numpy() <= P["test"] * np.exp(hi_q))
        cv = load_cv(name)
        res[name] = {"name": LABELS[name], "params": PARAMS.get(name, {}),
                     "train": metrics(train[TARGET], P["train"]), "val": metrics(val[TARGET], P["val"]),
                     "test": metrics(test[TARGET], P["test"]),
                     "cv": {k: cv["cv"][k] for k in ("mae_mean", "mae_std")} if cv else None,
                     "test_by_group": by_group(test, P["test"]).to_dict("index"),
                     "interval80": {"log_ratio_lo": lo_q, "log_ratio_hi": hi_q, "coverage_test": float(inside.mean())},
                     "seconds": round(time.time() - t0, 1)}
        joblib.dump(model, OUT / f"{name}.joblib")
        t = res[name]
        print(f"{name:9s} MAE train {t['train']['mae']:.2f} | val {t['val']['mae']:.2f} | test {t['test']['mae']:.2f} "
              f"| CV {t['cv']['mae_mean'] if t['cv'] else float('nan'):.2f} | PI80 phủ test {t['interval80']['coverage_test']:.3f} ({t['seconds']}s)", flush=True)
    res = {k: res[k] for k in ORDER if k in res}
    path.write_text(json.dumps({"default": DEFAULT_MODEL, "models": res}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
