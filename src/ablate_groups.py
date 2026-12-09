"""Bổ sung dần từng nhóm đặc trưng cho XGBoost (tham số cuối) để đo đóng góp của từng nhóm.

    python -m src.ablate_groups

Mỗi bước giữ các nhóm đã có và đặt các cột còn lại thành thiếu (NaN) cả ở train, val và test.
Ghi results/ablate/groups_xgboost.json (MAE val, test).
"""
import json
from pathlib import Path

import numpy as np

from src.evaluate import metrics
from src.features import TARGET
from src.features_v2 import RAW_COLS_V2, make_model_v2
from src.models import get_estimator
from src.split_strict import load_splits

ROOT = Path(__file__).resolve().parent.parent
STEPS = [
    ("Tỉnh/thành", ["tinh"]),
    ("+ Quận/huyện, phường/xã", ["quan_huyen", "phuong_xa"]),
    ("+ Tên đường, dự án", ["duong", "la_du_an"]),
    ("+ Diện tích", ["dien_tich"]),
    ("+ Đặc điểm nhà", ["so_tang", "so_phong_ngu", "so_phong_tam", "mat_tien", "duong_vao", "phap_ly", "noi_que", "huong_nha"]),
]
STEPS[-1][1][STEPS[-1][1].index("noi_que")] = "noi_that"


def masked(df, keep):
    d = df[RAW_COLS_V2].copy()
    for c in RAW_COLS_V2:
        if c != "dia_chi" and c not in keep:
            d[c] = np.nan
    d["dia_chi"] = df["dia_chi"].astype(str) + "|" + df["dien_tich"].astype(str)   # chỉ để chia nhóm khi mã hoá out-of-fold, không phải đặc trưng
    return d


def main():
    train, val, test = load_splits()
    keep, out = [], []
    for name, cols in STEPS:
        keep += cols
        m = make_model_v2(get_estimator("xgboost", 8), use_te=True, use_der=True, m=1.0)
        m.fit(masked(train, keep), train[TARGET])
        r = {"step": name, "val": metrics(val[TARGET], m.predict(masked(val, keep))), "test": metrics(test[TARGET], m.predict(masked(test, keep)))}
        out.append(r)
        print(f"{name:28s} val MAE {r['val']['mae']:.2f} | test MAE {r['test']['mae']:.2f}", flush=True)
    (ROOT / "results" / "ablate" / "groups_xgboost.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
