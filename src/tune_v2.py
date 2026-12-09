"""A3: dò tham số công bằng trên đặc trưng v2, rồi đánh giá lại (holdout + CV 5 fold) với cấu hình thắng.

    python -m src.tune_v2 --model lightgbm --trials 10 --threads 3

Quy tắc (giống nhau cho mọi mô hình):
  * tìm kiếm ngẫu nhiên trên lưới RỘNG, cùng hạt giống; trial 0 luôn là cấu hình cũ -> kết quả không bao giờ tệ hơn trước;
  * chọn theo MAE trên VALIDATION của data/splits_strict (không đụng test);
  * sau khi chọn: huấn luyện lại trên train, chấm val + test, rồi CV 5 fold trên train+val (cùng fold với robust_eval).
Đầu ra: results/tuned/<model>.json (tham số thắng, tất cả trial, điểm, dự đoán test / out-of-fold).
"""
import argparse, json, random, sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluate import metrics                           # noqa: E402
from src.features import TARGET                            # noqa: E402
from src.features_v2 import RAW_COLS_V2, make_model_v2     # noqa: E402
from src.split_strict import GROUP_KEY, SEED, load_splits  # noqa: E402

OUT = ROOT / "results" / "tuned"
M_SMOOTH = 1.0

BASE = {   # cấu hình cũ (trial 0)
    "lightgbm": dict(num_leaves=127, min_child_samples=10, n_estimators=1000, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0, reg_lambda=0.0),
    "xgboost": dict(max_depth=9, n_estimators=900, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0, min_child_weight=1, reg_lambda=1.0),
    "ridge": dict(alpha=10.0),
    "rf": dict(n_estimators=300, min_samples_leaf=1, max_features=0.6),      # trial 0 = cấu hình của lượt baseline đầu tiên (chọn trên bộ chia cũ)
}
SPACE = {   # lưới rộng; cấu hình cũ nằm GIỮA, không ở biên
    "lightgbm": dict(num_leaves=[31, 63, 127, 255, 511], min_child_samples=[5, 10, 20, 40], learning_rate=[0.02, 0.03, 0.05],
                     subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.5, 0.7, 1.0], reg_lambda=[0.0, 1.0, 5.0, 20.0]),
    "xgboost": dict(max_depth=[6, 8, 10, 12], n_estimators=[600, 900, 1400], learning_rate=[0.03, 0.05], subsample=[0.7, 0.85, 1.0],
                    colsample_bytree=[0.5, 0.7, 1.0], min_child_weight=[1, 3, 5], reg_lambda=[1.0, 5.0]),
    "ridge": dict(alpha=[0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]),
    "rf": dict(n_estimators=[300], min_samples_leaf=[1, 2, 3, 5], max_features=[0.4, 0.6, 0.8, 1.0]),
}


def estimator(name, p, threads):
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**p, subsample_freq=1, verbosity=-1, n_jobs=threads, random_state=0)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**p, tree_method="hist", n_jobs=threads, random_state=0)
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**p, n_jobs=threads, random_state=0)
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(**p))
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(BASE)); ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    mk = lambda p: make_model_v2(estimator(a.model, p, a.threads), use_te=True, use_der=True, m=M_SMOOTH)
    train, val, test = load_splits(); t0 = perf_counter()
    rng = random.Random(0)
    trials = [dict(BASE[a.model])]
    seen = {json.dumps(trials[0], sort_keys=True)}
    while len(trials) < a.trials:
        p = {k: rng.choice(v) for k, v in SPACE[a.model].items()}
        if json.dumps(p, sort_keys=True) not in seen:
            seen.add(json.dumps(p, sort_keys=True)); trials.append(p)
    log = []
    for i, p in enumerate(trials):
        s = perf_counter()
        sc = metrics(val[TARGET], mk(p).fit(train[RAW_COLS_V2], train[TARGET]).predict(val[RAW_COLS_V2]))
        log.append({"params": p, "val_mae": sc["mae"], "seconds": round(perf_counter() - s)})
        print(f"{a.model} trial {i + 1}/{len(trials)} val MAE {sc['mae']:.3f} ({log[-1]['seconds']}s) {p}", flush=True)
    best = min(range(len(log)), key=lambda i: log[i]["val_mae"]); bp = log[best]["params"]
    # vị trí của giá trị thắng trong lưới (để báo cáo "có nằm ở biên không")
    edge = {k: (bp[k] in (min(v), max(v))) for k, v in SPACE[a.model].items() if len(v) > 1}
    mdl = mk(bp).fit(train[RAW_COLS_V2], train[TARGET])
    res = {"model": a.model, "params": bp, "best_trial": best, "trials": log, "at_edge": edge, "m": M_SMOOTH,
           "val": metrics(val[TARGET], mdl.predict(val[RAW_COLS_V2]))}
    p_test = mdl.predict(test[RAW_COLS_V2]); res["test"] = metrics(test[TARGET], p_test); res["test_pred"] = [round(float(x), 3) for x in p_test]
    print(f"{a.model} BEST trial {best}: val {res['val']['mae']:.3f} test {res['test']['mae']:.3f} {bp}", flush=True)
    pool = pd.concat([train, val], ignore_index=True)
    strat = pool["tinh"].where(pool["tinh"].map(pool["tinh"].value_counts()) >= 100, "Khác")
    groups = pool.groupby(GROUP_KEY, dropna=False).ngroup()
    oof = np.full(len(pool), np.nan); folds = []
    for i, j in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(pool, strat, groups):
        oof[j] = mk(bp).fit(pool.iloc[i][RAW_COLS_V2], pool.iloc[i][TARGET]).predict(pool.iloc[j][RAW_COLS_V2])
        folds.append(metrics(pool.iloc[j][TARGET], oof[j]))
    maes = [f["mae"] for f in folds]
    res["cv"] = {"folds": folds, "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes, ddof=1)), "oof": metrics(pool[TARGET], oof)}
    res["oof_pred"] = [round(float(x), 3) for x in oof]; res["seconds"] = round(perf_counter() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.model}.json").write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"{a.model} DONE: CV {res['cv']['mae_mean']:.3f} ± {res['cv']['mae_std']:.3f} test {res['test']['mae']:.3f} ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
