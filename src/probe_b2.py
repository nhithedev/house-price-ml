"""Thử đặc trưng v2 (B2) với cùng giao thức như src/robust_eval.py (chia chặt + CV 5 fold cùng fold).

    python -m src.probe_b2 --model lightgbm --variant te --m 5
variant: te (chỉ target encoding) | der (chỉ đặc trưng phái sinh) | both. Đầu ra: results/strict_b2/<model>_<variant>_m<m>.json
"""
import argparse, json, sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluate import metrics                               # noqa: E402
from src.features import CAT_COLS, NUM_COLS, TARGET            # noqa: E402
from src.features_v2 import DER_COLS, RAW_COLS_V2, make_model_v2, prepare_v2  # noqa: E402
from src.split_strict import GROUP_KEY, SEED, load_splits      # noqa: E402

OUT = ROOT / "results" / "strict_b2"


def estimator(name, threads):
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(num_leaves=127, min_child_samples=10, n_estimators=1000, learning_rate=0.05, verbosity=-1, n_jobs=threads, random_state=0)
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=180, min_samples_leaf=1, max_features=0.65, n_jobs=threads, random_state=0)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(max_depth=9, n_estimators=900, learning_rate=0.05, tree_method="hist", n_jobs=threads, random_state=0)
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1, max_leaf_nodes=63, l2_regularization=1.0, early_stopping=False, random_state=0)
    if name == "catboost_te":      # CatBoost dùng đúng pipeline TE + one-hot như các mô hình khác (không khai báo cat_features)
        from catboost import CatBoostRegressor
        return CatBoostRegressor(depth=10, iterations=1100, learning_rate=0.05, thread_count=threads, random_seed=0, verbose=False, allow_writing_files=False)
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(depth=10, iterations=1100, learning_rate=0.05, cat_features=CB_CATS, thread_count=threads,
                                 random_seed=0, verbose=False, allow_writing_files=False)
    raise ValueError(name)


CB_CATS = tuple(CAT_COLS) + ("street_key", "project_key")


def _cb_prepare(df):
    f = prepare_v2(df)
    out = f[list(CAT_COLS) + ["street_key", "project_key"] + list(NUM_COLS) + list(DER_COLS)].copy()
    cats = list(CB_CATS)
    out[cats] = out[cats].astype(object).where(out[cats].notna(), "Không rõ")
    return out


def make_catboost_v2(est):
    """CatBoost tự mã hoá có thứ tự: thêm khoá đường + dự án làm biến phân loại, cộng đặc trưng phái sinh."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    return TransformedTargetRegressor(regressor=Pipeline([("prepare", FunctionTransformer(_cb_prepare)), ("est", est)]),
                                      func=np.log1p, inverse_func=np.expm1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lightgbm"); ap.add_argument("--variant", default="te", choices=["te", "der", "both"])
    ap.add_argument("--m", type=float, default=5.0); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    kw = dict(use_te=a.variant in ("te", "both"), use_der=a.variant in ("der", "both"), m=a.m)
    mk = (lambda: make_catboost_v2(estimator(a.model, a.threads))) if a.model == 'catboost' else (lambda: make_model_v2(estimator(a.model, a.threads), **kw))
    train, val, test = load_splits(); t0 = perf_counter()
    res = {"model": a.model, "variant": a.variant, "m": a.m}
    mdl = mk().fit(train[RAW_COLS_V2], train[TARGET])
    res["val"] = metrics(val[TARGET], mdl.predict(val[RAW_COLS_V2]))
    p = mdl.predict(test[RAW_COLS_V2]); res["test"] = metrics(test[TARGET], p); res["test_pred"] = [round(float(x), 3) for x in p]
    pool = pd.concat([train, val], ignore_index=True)
    strat = pool["tinh"].where(pool["tinh"].map(pool["tinh"].value_counts()) >= 100, "Khác")
    groups = pool.groupby(GROUP_KEY, dropna=False).ngroup()
    oof = np.full(len(pool), np.nan); folds = []
    for k, (i, j) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(pool, strat, groups)):
        oof[j] = mk().fit(pool.iloc[i][RAW_COLS_V2], pool.iloc[i][TARGET]).predict(pool.iloc[j][RAW_COLS_V2])
        folds.append(metrics(pool.iloc[j][TARGET], oof[j]))
    maes = [f["mae"] for f in folds]
    res["cv"] = {"folds": folds, "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes, ddof=1)), "oof": metrics(pool[TARGET], oof)}
    res["oof_pred"] = [round(float(x), 3) for x in oof]; res["seconds"] = round(perf_counter() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.model}_{a.variant}_m{a.m:g}.json").write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"{a.model} {a.variant} m={a.m:g}: val {res['val']['mae']:.3f} | test {res['test']['mae']:.3f} | CV {res['cv']['mae_mean']:.3f} ± {res['cv']['mae_std']:.3f} ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
