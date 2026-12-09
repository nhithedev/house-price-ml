"""Phân tích cuối cho báo cáo: so sánh 5 mô hình, kiểm định cặp, khoảng dự đoán, SHAP, phụ thuộc từng phần.

    python -m src.final_analysis        # chạy SAU src.train (cần server/models/*.joblib và results/tuned/*.json)

Ghi results/final/{summary.json, test_predictions.csv, oof_predictions.csv, test_intervals_80.csv}.
Mô hình dùng cho khoảng dự đoán và phụ thuộc từng phần: DEFAULT_MODEL (XGBoost, MAE CV thấp nhất trong các ứng viên đã thử).
"""
import itertools
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.explain import group_contrib                          # noqa: E402
from src.features import TARGET                                # noqa: E402
from src.features_v2 import RAW_COLS_V2                        # noqa: E402
from src.models import DEFAULT_MODEL, LABELS, ORDER            # noqa: E402
from src.split_strict import load_splits                       # noqa: E402

OUT = ROOT / "results" / "final"
REGIONS = ["Hà Nội", "Hồ Chí Minh"]
PRICE_BINS = {"<60": (0, 60), "60-100": (60, 100), "100-150": (100, 150), "150-200": (150, 200), ">=200": (200, 1e9)}


def mt(y, p):
    e = p - y
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "mape": float(np.mean(np.abs(e) / y) * 100), "within10": float(np.mean(np.abs(e) / y <= .1) * 100), "within20": float(np.mean(np.abs(e) / y <= .2) * 100)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = load_splits()
    pool = pd.concat([train, val], ignore_index=True)
    y, yp = test[TARGET].to_numpy(), pool[TARGET].to_numpy()
    tr = json.loads((ROOT / "server" / "models" / "metrics.json").read_text(encoding="utf-8"))["models"]
    R = {m: json.loads((ROOT / "results" / ("strict" if m == "median" else "tuned") / f"{m}.json").read_text(encoding="utf-8")) for m in ORDER}
    P = {m: np.array(R[m]["test_pred"]) for m in ORDER}
    O = {m: np.array(R[m]["oof_pred"]) for m in ORDER}

    summary = {"default_model": DEFAULT_MODEL, "n_train": len(train), "n_val": len(val), "n_test": len(test),
               "models": {m: {"label": LABELS[m], "params": tr[m]["params"], "train": tr[m]["train"], "val": tr[m]["val"], "test": mt(y, P[m]),
                              "cv_mae_mean": R[m]["cv"]["mae_mean"], "cv_mae_std": R[m]["cv"]["mae_std"],
                              "test_by_group": tr[m]["test_by_group"]} for m in ORDER}}
    # kiểm định cặp: bootstrap 2000 lần trên các dòng test; chênh lệch = MAE(a) - MAE(b), > 0 nghĩa là b tốt hơn
    idx = np.random.default_rng(0).integers(0, len(y), (2000, len(y)))
    ae = {m: np.abs(P[m] - y) for m in ORDER}
    pair = {}
    for a, b in itertools.combinations(ORDER, 2):
        d = ae[a] - ae[b]
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        pair[f"{a}|{b}"] = [float(d.mean()), float(lo), float(hi)]
    summary["paired_bootstrap_mae_diff"] = pair
    pd.DataFrame({LABELS[m]: P[m] for m in ORDER}).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({**{LABELS[m]: O[m] for m in ORDER}, "gia_m2": yp}).to_csv(OUT / "oof_predictions.csv", index=False, encoding="utf-8-sig")

    # ---- khoảng dự đoán (conformal theo tỷ lệ): hiệu chuẩn bằng sai số out-of-fold của chính mô hình mặc định ----
    pm, om = P[DEFAULT_MODEL], O[DEFAULT_MODEL]
    score = np.log(yp / om)
    grp = test["tinh"].where(test["tinh"].isin(REGIONS), "Tỉnh/thành khác").to_numpy()
    conf = {}
    for alpha in (0.2, 0.1):
        lo_q, hi_q = np.quantile(score, [alpha / 2, 1 - alpha / 2])
        lo, hi = pm * np.exp(lo_q), pm * np.exp(hi_q)
        inside = (y >= lo) & (y <= hi)
        conf[f"{int((1 - alpha) * 100)}"] = {
            "target": 1 - alpha, "coverage_test": float(inside.mean()), "mean_width": float((hi - lo).mean()),
            "median_rel_width": float(np.median((hi - lo) / pm)), "log_ratio_quantiles": [float(lo_q), float(hi_q)],
            "coverage_by_region": {g: float(inside[grp == g].mean()) for g in np.unique(grp)},
            "coverage_by_price": {k: float(inside[(y >= a) & (y < b)].mean()) for k, (a, b) in PRICE_BINS.items()}}
        if alpha == 0.2:
            pd.DataFrame({"gia_m2": y, "du_doan": pm, "can_duoi": lo, "can_tren": hi, "tinh": test["tinh"], "dien_tich": test["dien_tich"]}).to_csv(
                OUT / "test_intervals_80.csv", index=False, encoding="utf-8-sig")
    summary["conformal"] = {"model": DEFAULT_MODEL, **conf}

    # ---- SHAP theo nhóm đặc trưng (TreeSHAP gốc) cho cả hai mô hình mạnh + phụ thuộc từng phần của mô hình mặc định ----
    explain = {"unit": "mean|SHAP| trên log1p(giá/m²) ≈ % thay đổi giá/m² do nhóm đặc trưng", "shap_mean_abs_log": {}}
    models = {m: joblib.load(ROOT / "server" / "models" / f"{m}.joblib") for m in ("lightgbm", "xgboost")}
    for m, mdl in models.items():
        G = group_contrib(mdl, test).drop(columns="_base")
        explain["shap_mean_abs_log"][m] = dict(sorted(G.abs().mean().to_dict().items(), key=lambda kv: -kv[1]))
    base_df = test.sample(2000, random_state=0)
    pdp = {}
    for col, grid in {"dien_tich": [20, 30, 40, 50, 60, 80, 100, 150, 200, 300], "so_tang": [1, 2, 3, 4, 5, 6]}.items():
        pts = []
        for v in grid:
            d = base_df.copy()
            d[col] = float(v)
            p = models["xgboost"].predict(d[RAW_COLS_V2])
            pts.append({"x": v, "gia_m2": float(p.mean()), "gia_ca_can_ty": float((p * d["dien_tich"] / 1000).mean())})
        pdp[col] = pts
    explain["pdp"] = pdp
    summary["explain"] = explain
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("conformal", {k: (round(v["coverage_test"], 3), round(v["median_rel_width"], 2)) for k, v in conf.items()})
    print("shap xgboost", {k: round(v, 3) for k, v in list(explain["shap_mean_abs_log"]["xgboost"].items())[:6]})


if __name__ == "__main__":
    main()
