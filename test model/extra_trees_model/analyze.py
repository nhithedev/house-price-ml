"""Phân tích trên validation bằng hoán vị và huấn luyện lại khi bỏ nhóm đặc trưng."""
import json

import joblib
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from data import FOLDER, read_split
from extra_trees_model.evaluate import metrics
from extra_trees_model.features import RAW_COLS, TARGET
from extra_trees_model.models import NAME, THREADS, build_models


DETAILS = ["mat_tien", "duong_vao", "so_tang", "so_phong_ngu", "so_phong_tam", "phap_ly", "noi_that",
           "huong_nha", "la_du_an"]
ABLATIONS = {
    "without_ward": ["phuong_xa"],
    "without_district_and_ward": ["quan_huyen", "phuong_xa"],
    "without_house_details": DETAILS,
}
NAMES = {"tinh": "Tỉnh/thành", "quan_huyen": "Quận/huyện", "phuong_xa": "Phường/xã", "la_du_an": "Thuộc dự án",
         "dien_tich": "Diện tích", "mat_tien": "Mặt tiền", "duong_vao": "Đường vào", "huong_nha": "Hướng nhà",
         "so_tang": "Số tầng", "so_phong_ngu": "Số phòng ngủ", "so_phong_tam": "Số phòng tắm",
         "phap_ly": "Pháp lý", "noi_that": "Nội thất"}


def analyze(folder=FOLDER):
    train, val = read_split("train"), read_split("val")
    x_train, y_train = train[RAW_COLS], train[TARGET]
    x_val, y_val = val[RAW_COLS], val[TARGET]
    saved = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    best_index = min(range(len(saved["grid"])), key=lambda i: saved["grid"][i]["mae"])
    ablations = []
    with threadpool_limits(limits=THREADS):
        model = joblib.load(folder / "model.joblib")
        baseline = metrics(y_val, model.predict(x_val))
        importance = permutation_importance(
            model, x_val, y_val, scoring="neg_mean_absolute_error",
            n_repeats=5, random_state=0, n_jobs=1,
        )
        for setting, columns in ABLATIONS.items():
            candidate = build_models()[best_index]
            candidate.fit(x_train.drop(columns=columns), y_train)
            scores = metrics(y_val, candidate.predict(x_val.drop(columns=columns)))
            ablations.append({
                "setting": setting, "removed_columns": columns, **scores,
                "mae_change": scores["mae"] - baseline["mae"],
            })
            print(f"{NAME} | {setting} | val MAE {scores['mae']:.3f}", flush=True)

    features = sorted((
        {"column": column, "feature": NAMES[column], "mae_increase": float(mean), "std": float(std)}
        for column, mean, std in zip(RAW_COLS, importance.importances_mean, importance.importances_std)
    ), key=lambda row: -row["mae_increase"])
    result = {
        "name": NAME, "split": "val", "params": saved["params"], "baseline": baseline,
        "permutation_importance": features, "ablation": ablations,
    }
    (folder / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    analyze()
