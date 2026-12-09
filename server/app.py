"""API dự đoán giá nhà và phục vụ giao diện web.

Chạy từ thư mục gốc của dự án (sau `python -m src.train` và `python -m src.make_options`):
    uvicorn server.app:app --reload
rồi mở http://127.0.0.1:8000

Mô hình mặc định: XGBoost (MAE CV thấp nhất). Biến môi trường MODEL đổi mặc định (median, ridge, rf, lightgbm, xgboost);
người dùng cũng chọn được mô hình ngay trên giao diện. Mô hình nạp lười, lần đầu được chọn mới đọc từ đĩa
(Random Forest nặng ~540 MB).
"""
import json
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                      # để joblib import được src.features_v2
from src.explain import group_contrib              # noqa: E402
from src.features_v2 import RAW_COLS_V2, prepare_v2  # noqa: E402
from src.models import DEFAULT_MODEL, LABELS, ORDER  # noqa: E402

MODELS = ROOT / "server" / "models"
MODEL_NAME = os.environ.get("MODEL", DEFAULT_MODEL)
TOP_FACTORS = 5
state = {"models": {}, "lock": threading.Lock()}


class House(BaseModel):
    """Dữ liệu một căn nhà. Chỉ tỉnh, quận/huyện và diện tích là bắt buộc."""
    tinh: str
    quan_huyen: str
    phuong_xa: Optional[str] = None
    duong: Optional[str] = Field(None, description="tên đường (trong phường đã chọn)")
    du_an: Optional[str] = Field(None, description="tên dự án; nếu có thì thay cho tên đường")
    dien_tich: float = Field(ge=10, le=300, description="m²")
    so_phong_ngu: Optional[int] = Field(None, ge=1, le=9)
    so_tang: Optional[int] = Field(None, ge=1, le=12)
    so_phong_tam: Optional[int] = Field(None, ge=1, le=9)
    mat_tien: Optional[float] = Field(None, ge=1, le=30, description="m")
    duong_vao: Optional[float] = Field(None, ge=1, le=40, description="m")
    phap_ly: Optional[str] = None
    noi_that: Optional[str] = None
    huong_nha: Optional[str] = None
    la_du_an: int = Field(0, ge=0, le=1)
    model: Optional[str] = Field(None, description="median | ridge | rf | lightgbm | xgboost; trống = mặc định")


def metrics_file():
    return json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))


def get_model(name):
    with state["lock"]:
        if name not in state["models"]:
            path = MODELS / f"{name}.joblib"
            if not path.exists():
                raise HTTPException(503, f"Chưa có {path.name}. Hãy chạy `python -m src.train` trước.")
            state["models"][name] = joblib.load(path)
        return state["models"][name]


@asynccontextmanager
async def lifespan(_app):
    if MODEL_NAME not in ORDER:
        raise RuntimeError(f"MODEL={MODEL_NAME} không hợp lệ; chọn một trong {ORDER}")
    state["metrics"] = metrics_file()["models"]
    get_model(MODEL_NAME)
    yield


app = FastAPI(title="Dự đoán giá nhà Việt Nam", lifespan=lifespan)


def known_counts(model, row):
    """Số tin trong tập train có cùng đường / cùng dự án (0 nghĩa là mô hình chưa từng thấy; nó rơi về mức phường)."""
    te = model.regressor_.named_steps["pre"].named_transformers_["te"]
    keys = prepare_v2(row)
    out = {}
    for field, key in (("street", "street_key"), ("project", "project_key")):
        k = keys[key].iloc[0]
        out[field] = None if pd.isna(k) else int(te.maps_[key]["count"].get(k, 0))
    return out


@app.get("/api/health")
def health():
    return {"status": "ok", "default": LABELS[MODEL_NAME], "loaded": list(state["models"])}


@app.post("/api/predict")
def predict(h: House):
    name = h.model or MODEL_NAME
    if name not in ORDER:
        raise HTTPException(422, f"Mô hình không hợp lệ: {name}")
    model = get_model(name)
    d = h.model_dump(exclude={"model", "du_an"})
    if h.du_an:                                       # tin thuộc dự án: tên dự án nằm ở cột 'duong' như trong dữ liệu huấn luyện
        d["duong"] = h.du_an if h.du_an.lower().startswith("dự án") else f"Dự án {h.du_an}"
        d["la_du_an"] = 1
    row = pd.DataFrame([d]).reindex(columns=RAW_COLS_V2)
    try:
        price = float(model.predict(row)[0])
    except Exception as e:                            # lỗi bất ngờ của pipeline -> 500 có thông điệp rõ
        raise HTTPException(500, f"Không dự đoán được: {e}")
    iv = state["metrics"][name]["interval80"]
    low, high = price * np.exp(iv["log_ratio_lo"]), price * np.exp(iv["log_ratio_hi"])
    res = {"gia_m2": round(price, 2), "model": LABELS[name], "model_id": name,
           "low": round(low, 2), "high": round(high, 2), "interval_level": 80,
           "tong_gia_ty": round(price * h.dien_tich / 1000, 2),
           "tong_low_ty": round(low * h.dien_tich / 1000, 2), "tong_high_ty": round(high * h.dien_tich / 1000, 2),
           "known": known_counts(model, row)}
    if name in ("lightgbm", "xgboost"):               # giải thích: đóng góp của từng nhóm đặc trưng (TreeSHAP), thang log ≈ phần trăm
        g = group_contrib(model, row).iloc[0].drop("_base")
        top = g.reindex(g.abs().sort_values(ascending=False).index)[:TOP_FACTORS]
        # nhóm "Dự án" gồm cả việc tin có thuộc dự án hay không; với nhà thường nó phản ánh "không thuộc dự án"
        label = lambda k: "Không thuộc dự án" if k.startswith("Dự án") and not d.get("la_du_an") else k
        res["factors"] = [{"name": label(k), "effect_pct": round(float(np.expm1(v) * 100), 1)} for k, v in top.items()]
    return res


@app.get("/api/models")
def models():
    """Bảng so sánh 5 mô hình trên tập train / CV / test."""
    rows = []
    for k, v in metrics_file()["models"].items():
        rows.append({"id": k, "name": v["name"], "in_use": k == MODEL_NAME, "train_mae": v["train"]["mae"],
                     "cv_mae": (v["cv"] or {}).get("mae_mean"), "cv_std": (v["cv"] or {}).get("mae_std"),
                     **{x: v["test"][x] for x in ("mae", "rmse", "r2", "mape")}})
    return rows


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")   # phải đặt sau các route /api
