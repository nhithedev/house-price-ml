"""Đặc trưng v2 (B2): thêm tên đường, tên dự án (target encoding phân cấp, chống rò rỉ) và đặc trưng phái sinh.

So với src/features.py (v1):
  * RAW_COLS_V2 = RAW_COLS + ["dia_chi", "duong"]  (cần tên đường / dự án).
  * Target encoding phân cấp, làm mịn:  tỉnh -> quận -> phường -> đường  và  phường -> dự án.
        enc_k = (n_k * trung_bình_k + m * enc_{k-1}) / (n_k + m),   nơi n_k = số dòng train có cùng khoá ở cấp k
    Khoá chưa từng thấy (n = 0) tự rơi về cấp cha. Mã hoá học trên log1p(giá/m²) (cùng thang mục tiêu của pipeline).
  * CHỐNG RÒ RỈ: khi fit, mã hoá cho dòng train được tính "out-of-fold" bằng GroupKFold theo (địa chỉ, diện tích)
    -> một tin không bao giờ được mã hoá bằng chính giá của nó hay của tin cùng nhóm. Val/test dùng bảng mã hoá fit trên toàn bộ train.
  * Đặc trưng phái sinh: chiều sâu ước tính, diện tích mỗi tầng, phòng ngủ mỗi tầng, phòng tắm/phòng ngủ, mặt tiền/đường vào.

    model = make_model_v2(estimator, use_te=True, use_der=True)
    model.fit(train[RAW_COLS_V2], train[TARGET]); model.predict(df[RAW_COLS_V2])    # triệu/m²
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.features import CAT_COLS, NUM_COLS, RARE_MIN, RAW_COLS, prepare

RAW_COLS_V2 = RAW_COLS + ["dia_chi", "duong"]
DER_COLS = ["do_sau", "dt_moi_tang", "ngu_moi_tang", "tam_tren_ngu", "mattien_tren_duong"]
TE_KEYS = ["tinh_te", "quan_key_te", "phuong_key_te", "street_key", "project_key", "grp"]
TE_OUT = ["te_quan", "te_phuong", "te_duong", "te_duan", "log_n_duong", "log_n_duan"]


def _street(s):
    """Phần cuối của 'duong' (bỏ số nhà / hẻm phía trước), bỏ tiền tố 'Đường/Phố'; None nếu là dự án hoặc trống."""
    if pd.isna(s):
        return np.nan
    last = str(s).split(",")[-1].strip().lower()
    if last.startswith("dự án") or not last:
        return np.nan
    last = re.sub(r"^(đường|phố|đại lộ)\s+", "", last)
    return re.sub(r"\s+", " ", last).strip() or np.nan


def _project(s):
    if pd.isna(s):
        return np.nan
    first = str(s).split(",")[0].strip()
    return re.sub(r"\s+", " ", first.lower()) if first.lower().startswith("dự án") else np.nan


def prepare_v2(df: pd.DataFrame) -> pd.DataFrame:
    base = prepare(df.reindex(columns=RAW_COLS))
    d = df.reindex(columns=RAW_COLS_V2)
    num = {c: pd.to_numeric(d[c], errors="coerce").astype(float) for c in
           ["dien_tich", "mat_tien", "duong_vao", "so_tang", "so_phong_ngu", "so_phong_tam"]}
    out = base.copy()
    out["do_sau"] = num["dien_tich"] / num["mat_tien"]
    out["dt_moi_tang"] = num["dien_tich"] / num["so_tang"]
    out["ngu_moi_tang"] = num["so_phong_ngu"] / num["so_tang"]
    out["tam_tren_ngu"] = num["so_phong_tam"] / num["so_phong_ngu"]
    out["mattien_tren_duong"] = num["mat_tien"] / num["duong_vao"]
    out = out.replace([np.inf, -np.inf], np.nan)
    # khoá cho target encoding (giữ NaN khi thiếu; KHÔNG điền "Không rõ")
    qk = d["tinh"].astype(str) + "|" + d["quan_huyen"].astype(str)
    qk[d["quan_huyen"].isna()] = np.nan
    pk = qk + "|" + d["phuong_xa"].astype(str)
    pk[d["phuong_xa"].isna() | qk.isna()] = np.nan
    street = d["duong"].map(_street)
    out["tinh_te"] = d["tinh"]
    out["quan_key_te"], out["phuong_key_te"] = qk, pk
    out["street_key"] = pk + "|" + street
    out.loc[pk.isna() | street.isna(), "street_key"] = np.nan
    proj = d["duong"].map(_project)
    out["project_key"] = d["tinh"].astype(str) + "|" + proj
    out.loc[proj.isna(), "project_key"] = np.nan
    out["grp"] = d["dia_chi"].astype(str) + "|" + d["dien_tich"].astype(str).fillna("thiếu")
    return out


class HierTE(BaseEstimator, TransformerMixin):
    """Target encoding phân cấp có làm mịn, tính out-of-fold theo nhóm khi fit. Đầu vào: cột TE_KEYS (đúng thứ tự)."""

    def __init__(self, m=5.0, n_splits=5):
        self.m, self.n_splits = m, n_splits

    @staticmethod
    def _maps(X, y):
        yy = pd.Series(np.asarray(y, float), index=X.index)
        return {k: yy.groupby(X[k]).agg(["mean", "count"]) for k in TE_KEYS[:5]}, float(yy.mean())

    def _apply(self, maps, prior, X):
        def enc(key, parent):
            st = maps[key].reindex(X[key])
            n = st["count"].fillna(0).to_numpy()
            mean = st["mean"].fillna(0).to_numpy()
            return (n * mean + self.m * parent) / (n + self.m), n
        e_t, _ = enc("tinh_te", prior)
        e_q, _ = enc("quan_key_te", e_t)
        e_p, _ = enc("phuong_key_te", e_q)
        e_s, n_s = enc("street_key", e_p)
        e_d, n_d = enc("project_key", e_p)
        return np.column_stack([e_q, e_p, e_s, e_d, np.log1p(n_s), np.log1p(n_d)])

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        self.maps_, self.prior_ = self._maps(X, y)
        return self

    def fit_transform(self, X, y=None):
        X = X.reset_index(drop=True)
        y = np.asarray(y, float)
        self.maps_, self.prior_ = self._maps(X, y)
        out = np.zeros((len(X), len(TE_OUT)))
        codes = pd.factorize(X["grp"])[0]
        for a, b in GroupKFold(n_splits=self.n_splits).split(X, y, codes):
            maps, prior = self._maps(X.iloc[a], y[a])
            out[b] = self._apply(maps, prior, X.iloc[b])
        return out

    def transform(self, X):
        return self._apply(self.maps_, self.prior_, X.reset_index(drop=True))


def build_preprocessor_v2(use_te=True, use_der=True, m=5.0):
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_MIN, sparse_output=False)
    parts = [("cat", cat, CAT_COLS),
             ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))]), NUM_COLS)]
    if use_der:
        parts.append(("der", SimpleImputer(strategy="median"), DER_COLS))
    if use_te:
        parts.append(("te", HierTE(m=m), TE_KEYS))
    return ColumnTransformer(parts)


def make_model_v2(estimator, use_te=True, use_der=True, m=5.0):
    """Pipeline đầy đủ; học trên log1p(giá/m²), dự đoán trả về triệu/m²."""
    steps = [("prepare", FunctionTransformer(prepare_v2)), ("pre", build_preprocessor_v2(use_te, use_der, m)), ("est", estimator)]
    return TransformedTargetRegressor(regressor=Pipeline(steps), func=np.log1p, inverse_func=np.expm1)
