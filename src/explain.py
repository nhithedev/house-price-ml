"""Giải thích dự đoán bằng TreeSHAP gốc của LightGBM / XGBoost (không cần thư viện shap).

    contrib, names = shap_values(model, df)        # (n, số đặc trưng) trên thang log1p(giá/m²)
    G = group_contrib(model, df)                   # DataFrame (n, nhóm) + cột "_base"

Cộng SHAP theo nhóm đặc trưng nghiệp vụ (vị trí, tên đường, tên dự án, diện tích...). Một đặc trưng one-hot hay chỉ báo
thiếu được gộp về nhóm của biến gốc. Dùng chung cho src/final_analysis.py (biểu đồ) và server/app.py (giải thích từng dự đoán).
"""
import numpy as np
import pandas as pd

from src.features import CAT_COLS, NUM_COLS
from src.features_v2 import DER_COLS, RAW_COLS_V2, TE_OUT

CAT_GROUPS = {"Tỉnh/thành": "tinh", "Quận/huyện": "quan_key", "Phường/xã": "phuong_key", "Pháp lý": "phap_ly",
              "Nội thất": "noi_that", "Hướng nhà": "huong_nha"}
NUM_GROUPS = {"log_dien_tich": "Diện tích", "mat_tien": "Mặt tiền", "duong_vao": "Đường vào", "so_tang": "Số tầng",
              "so_phong_ngu": "Số phòng ngủ", "so_phong_tam": "Số phòng tắm", "la_du_an": "Thuộc dự án",
              **{c: "Đặc trưng phái sinh" for c in DER_COLS},
              "te_quan": "Vị trí (mã hoá quận/phường)", "te_phuong": "Vị trí (mã hoá quận/phường)",
              "te_duong": "Tên đường (mã hoá)", "log_n_duong": "Tên đường (mã hoá)",
              "te_duan": "Dự án (loại tin + mã hoá)", "log_n_duan": "Dự án (loại tin + mã hoá)"}


def feature_names(reg):
    """Tên cột sau bước tiền xử lý của pipeline hồi quy (model.regressor_)."""
    pre = reg.named_steps["pre"]
    return (list(pre.named_transformers_["cat"].get_feature_names_out(CAT_COLS))
            + list(pre.named_transformers_["num"].named_steps["impute"].get_feature_names_out(NUM_COLS))
            + list(pre.named_transformers_["der"].get_feature_names_out(DER_COLS)) + TE_OUT)


def group_of(name):
    for g, p in CAT_GROUPS.items():
        if name.startswith(p + "_") and not (p == "tinh" and name.startswith("tinh_te")):
            return g
    base = name.replace("missingindicator_", "")
    return NUM_GROUPS.get(base, base)


def shap_values(model, df):
    """(SHAP theo đặc trưng, tên đặc trưng, giá trị nền) của LightGBM hoặc XGBoost đã bọc pipeline v2."""
    reg = model.regressor_
    X = reg.named_steps["pre"].transform(reg.named_steps["prepare"].transform(df[RAW_COLS_V2]))
    names = feature_names(reg)
    assert len(names) == X.shape[1], (len(names), X.shape)
    est = reg.named_steps["est"]
    kind = type(est).__name__
    if kind == "LGBMRegressor":
        c = est.predict(X, pred_contrib=True)
    elif kind == "XGBRegressor":
        import xgboost as xgb
        c = est.get_booster().predict(xgb.DMatrix(np.asarray(X)), pred_contribs=True)
    else:
        raise ValueError(f"Chỉ giải thích được LightGBM / XGBoost, không phải {kind}")
    return c[:, :-1], names, c[:, -1]


def group_contrib(model, df):
    c, names, base = shap_values(model, df)
    groups = np.array([group_of(n) for n in names])
    out = pd.DataFrame({g: c[:, groups == g].sum(axis=1) for g in dict.fromkeys(groups)})
    out["_base"] = base
    return out
