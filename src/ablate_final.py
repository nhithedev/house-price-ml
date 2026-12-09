"""Thí nghiệm kiểm chứng trên CHÍNH các mô hình có trong báo cáo (cùng tham số đã dò ở results/tuned/<model>.json):

    python -m src.ablate_final --model xgboost --variant none|te|both --m 1

variant: none = đặc trưng gốc (không TE, không phái sinh) | te = chỉ target encoding | both = TE + phái sinh (bản cuối).
Cùng giao thức A1 (chia chặt + CV 5 fold cùng fold). Đầu ra: results/ablate/<model>_<variant>_m<m>.json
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
from src.features import TARGET                                # noqa: E402
from src.features_v2 import RAW_COLS_V2, make_model_v2         # noqa: E402
from src.split_strict import GROUP_KEY, SEED, load_splits      # noqa: E402
from src.tune_v2 import estimator                              # noqa: E402

OUT = ROOT / "results" / "ablate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--variant", required=True, choices=["none", "te", "both"])
    ap.add_argument("--m", type=float, default=1.0); ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    params = json.loads((ROOT / "results" / "tuned" / f"{a.model}.json").read_text(encoding="utf-8"))["params"]
    mk = lambda: make_model_v2(estimator(a.model, params, a.threads), use_te=a.variant in ("te", "both"), use_der=a.variant == "both", m=a.m)
    train, val, test = load_splits(); t0 = perf_counter()
    mdl = mk().fit(train[RAW_COLS_V2], train[TARGET])
    res = {"model": a.model, "variant": a.variant, "m": a.m, "params": params, "val": metrics(val[TARGET], mdl.predict(val[RAW_COLS_V2]))}
    p = mdl.predict(test[RAW_COLS_V2]); res["test"] = metrics(test[TARGET], p); res["test_pred"] = [round(float(x), 3) for x in p]
    pool = pd.concat([train, val], ignore_index=True)
    strat = pool["tinh"].where(pool["tinh"].map(pool["tinh"].value_counts()) >= 100, "Khác")
    groups = pool.groupby(GROUP_KEY, dropna=False).ngroup(); folds = []
    for i, j in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(pool, strat, groups):
        pr = mk().fit(pool.iloc[i][RAW_COLS_V2], pool.iloc[i][TARGET]).predict(pool.iloc[j][RAW_COLS_V2]); folds.append(metrics(pool.iloc[j][TARGET], pr))
    maes = [f["mae"] for f in folds]
    res["cv"] = {"folds": folds, "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes, ddof=1))}; res["seconds"] = round(perf_counter() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.model}_{a.variant}_m{a.m:g}.json").write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"{a.model} {a.variant} m={a.m:g}: val {res['val']['mae']:.3f} | test {res['test']['mae']:.3f} | CV {res['cv']['mae_mean']:.3f} ± {res['cv']['mae_std']:.3f} ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
