"""Đánh giá chặt chẽ 8 mô hình với cấu hình đã chọn trước đó (không dò lại tham số):

  1. holdout: huấn luyện trên train của data/splits_strict, chấm validation và test.
  2. cv:      5-fold StratifiedGroupKFold trên train+val gộp (nhóm theo địa chỉ + diện tích), báo cáo MAE từng fold.

    python -m src.robust_eval --model lightgbm            # một mô hình
    python -m src.robust_eval --model all --threads 3     # lần lượt tất cả

Đầu ra: results/strict/<model>.json (kèm dự đoán test, dự đoán out-of-fold để vẽ biểu đồ/so sánh ghép cặp).
Tham số lấy từ cấu hình tốt nhất đã chọn trên validation của lần chia cũ (xem docs/test model); chưa dò lại -> xem TIEN_DO.md mục A3.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluate import metrics                      # noqa: E402
from src.features import RAW_COLS, TARGET, make_model  # noqa: E402
from src.split_strict import GROUP_KEY, SEED, load_splits  # noqa: E402

OUT = ROOT / "results" / "strict"
N_CV = 5


def _catboost_features():
    spec = importlib.util.spec_from_file_location("cb_features", ROOT / "test model" / "catboost_model" / "features.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def build(name, threads):
    if name == "median":
        from sklearn.dummy import DummyRegressor
        return make_model(DummyRegressor(strategy="median"), kind="linear")
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return make_model(Ridge(alpha=0.3), kind="linear")
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return make_model(RandomForestRegressor(n_estimators=300, min_samples_leaf=1, max_features=0.6, n_jobs=threads, random_state=0))
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return make_model(HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1, max_leaf_nodes=63, l2_regularization=1.0,
                                                        early_stopping=False, random_state=0))
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor
        return make_model(ExtraTreesRegressor(n_estimators=180, min_samples_leaf=1, max_features=0.65, n_jobs=threads, random_state=0))
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return make_model(LGBMRegressor(num_leaves=127, min_child_samples=10, n_estimators=1000, learning_rate=0.05,
                                        verbosity=-1, n_jobs=threads, random_state=0))
    if name == "xgboost":
        from xgboost import XGBRegressor
        return make_model(XGBRegressor(max_depth=9, n_estimators=900, learning_rate=0.05, tree_method="hist", n_jobs=threads, random_state=0))
    if name == "catboost":
        from catboost import CatBoostRegressor
        cb = _catboost_features()
        est = CatBoostRegressor(depth=10, iterations=1100, learning_rate=0.05, cat_features=tuple(cb.CAT_COLS), thread_count=threads,
                                random_seed=0, verbose=False, allow_writing_files=False)
        return cb.make_model(est)
    raise ValueError(name)


ALL = ["median", "ridge", "rf", "hgb", "extra_trees", "lightgbm", "catboost", "xgboost"]


def run(name, threads):
    train, val, test = load_splits()
    t0 = perf_counter()
    res = {"model": name, "split": "data/splits_strict", "n_train": len(train)}
    m = build(name, threads).fit(train[RAW_COLS], train[TARGET])
    res["val"] = metrics(val[TARGET], m.predict(val[RAW_COLS]))
    p_test = m.predict(test[RAW_COLS])
    res["test"] = metrics(test[TARGET], p_test)
    res["test_pred"] = [round(float(x), 3) for x in p_test]
    print(f"{name} holdout val MAE {res['val']['mae']:.3f} | test MAE {res['test']['mae']:.3f}  ({perf_counter() - t0:.0f}s)", flush=True)

    pool = pd.concat([train, val], ignore_index=True)
    strat = pool["tinh"].where(pool["tinh"].map(pool["tinh"].value_counts()) >= 100, "Khác")
    groups = pool.groupby(GROUP_KEY, dropna=False).ngroup()
    oof = np.full(len(pool), np.nan); folds = []
    for k, (a, b) in enumerate(StratifiedGroupKFold(n_splits=N_CV, shuffle=True, random_state=SEED).split(pool, strat, groups)):
        mk = build(name, threads).fit(pool.iloc[a][RAW_COLS], pool.iloc[a][TARGET])
        oof[b] = mk.predict(pool.iloc[b][RAW_COLS])
        folds.append(metrics(pool.iloc[b][TARGET], oof[b])); print(f"  fold {k + 1}/{N_CV} MAE {folds[-1]['mae']:.3f}", flush=True)
    maes = [f["mae"] for f in folds]
    res["cv"] = {"folds": folds, "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes, ddof=1)),
                 "r2_mean": float(np.mean([f["r2"] for f in folds])), "oof": metrics(pool[TARGET], oof)}
    res["oof_pred"] = [round(float(x), 3) for x in oof]
    res["seconds"] = round(perf_counter() - t0)
    print(f"{name} CV MAE {res['cv']['mae_mean']:.3f} ± {res['cv']['mae_std']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=["all", *ALL])
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    for n in (ALL if a.model == "all" else [a.model]):
        run(n, a.threads)
