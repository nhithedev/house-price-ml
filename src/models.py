"""5 mô hình của báo cáo cuối + tham số đã chọn (dò trên VALIDATION của bộ chia strict, xem src/tune_v2.py).

    Trung vị (mốc) -> Ridge (đơn giản) -> Random Forest (tầng giữa) -> LightGBM, XGBoost (mạnh)

Tham số lấy từ results/tuned/<mô hình>.json; chép vào đây để huấn luyện lại / chạy web không cần thư mục results.
"""
ORDER = ["median", "ridge", "rf", "lightgbm", "xgboost"]
DEFAULT_MODEL = "xgboost"            # MAE CV thấp nhất; dùng cho web demo

LABELS = {
    "median": "Trung vị (mốc tham chiếu)",
    "ridge": "Ridge Regression",
    "rf": "Random Forest",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
}

PARAMS = {
    "ridge": dict(alpha=0.3),
    "rf": dict(n_estimators=300, min_samples_leaf=1, max_features=0.6),
    "lightgbm": dict(num_leaves=127, min_child_samples=10, n_estimators=1000, learning_rate=0.05,
                     subsample=1.0, colsample_bytree=1.0, reg_lambda=0.0),
    "xgboost": dict(max_depth=10, n_estimators=1400, learning_rate=0.03, subsample=0.7,
                    colsample_bytree=1.0, min_child_weight=1, reg_lambda=1.0),
}


def get_estimator(name: str, threads: int = 8):
    """Bộ hồi quy (chưa bọc pipeline đặc trưng; xem src/features_v2.make_model_v2)."""
    p = PARAMS.get(name, {})
    if name == "median":
        from sklearn.dummy import DummyRegressor
        return DummyRegressor(strategy="median")
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(**p))
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**p, n_jobs=threads, random_state=0)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**p, subsample_freq=1, verbosity=-1, n_jobs=threads, random_state=0)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**p, tree_method="hist", n_jobs=threads, random_state=0)
    raise ValueError(name)
