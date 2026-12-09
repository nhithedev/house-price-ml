"""Sinh dữ liệu tĩnh cho giao diện web (dựa trên đúng tập TRAIN mà mô hình đã học).

    python -m src.make_options

- web/options.json : tỉnh -> quận/huyện -> phường/xã (kèm số tin, giá/m² trung vị, danh sách tên đường trong phường),
                     danh sách dự án theo tỉnh, các lựa chọn pháp lý / nội thất / hướng nhà, khoảng giá trị số.
- web/metrics.json : bảng so sánh 5 mô hình (train / CV / test) từ server/models/metrics.json, để giao diện hiển thị
                     kể cả khi chưa chạy server.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features_v2 import _project, _street        # noqa: E402  (đúng hàm chuẩn hoá tên đường / dự án của mô hình)
from src.models import DEFAULT_MODEL, ORDER          # noqa: E402
from src.split_strict import load_splits             # noqa: E402

WEB = ROOT / "web"
MIN_STREET, MIN_PROJECT = 3, 3        # chỉ liệt kê đường / dự án có ít nhất từng ấy tin trong train


def stat(g):
    return {"count": int(len(g)), "median": round(float(g["gia_m2"].median()), 2)}


def display_names(series, norm):
    """{khoá chuẩn hoá: (tên hiển thị phổ biến nhất, số tin)} cho một chuỗi tên thô."""
    cnt, shown = Counter(), {}
    for raw in series.dropna():
        k = norm(raw)
        if isinstance(k, str):
            cnt[k] += 1
            shown.setdefault(k, Counter())[raw] += 1
    return {k: (shown[k].most_common(1)[0][0], n) for k, n in cnt.items()}


def last_part(raw):
    return str(raw).split(",")[-1].strip()


def first_part(raw):
    return str(raw).split(",")[0].strip()


def main():
    train, _, _ = load_splits()
    d = train
    provinces = {}
    for t, gt in d.groupby("tinh"):
        districts = {}
        for q, gq in gt.groupby("quan_huyen"):
            wards = {}
            for w, gw in gq.groupby("phuong_xa"):
                st = {}
                for k, (name, n) in display_names(gw["duong"], _street).items():
                    if n >= MIN_STREET:
                        st[last_part(name)] = n
                wards[w] = {**stat(gw), "streets": dict(sorted(st.items(), key=lambda kv: -kv[1]))}
            districts[q] = {**stat(gq), "wards": dict(sorted(wards.items(), key=lambda kv: -kv[1]["count"]))}
        proj = {first_part(n): c for _, (n, c) in display_names(gt["duong"], _project).items() if c >= MIN_PROJECT}
        provinces[t] = {**stat(gt), "projects": dict(sorted(proj.items(), key=lambda kv: -kv[1])),
                        "districts": dict(sorted(districts.items(), key=lambda kv: -kv[1]["count"]))}
    opts = {
        "provinces": dict(sorted(provinces.items(), key=lambda kv: -kv[1]["count"])),
        "legal": sorted(d["phap_ly"].dropna().unique().tolist()),
        "furniture": sorted(d["noi_that"].dropna().unique().tolist()),
        "directions": sorted(d["huong_nha"].dropna().unique().tolist()),
        "area": {"min": 10, "max": 300, "median": float(d["dien_tich"].median())},
        "price_cap_ty": float(d["gia_ty"].max()),     # dữ liệu chỉ có nhà không vượt mức này
        "overall_median": round(float(d["gia_m2"].median()), 2),
    }
    (WEB / "options.json").write_text(json.dumps(opts, ensure_ascii=False), encoding="utf-8")
    n_st = sum(len(w["streets"]) for p in provinces.values() for q in p["districts"].values() for w in q["wards"].values())
    print(f"web/options.json: {len(provinces)} tỉnh, {sum(len(p['districts']) for p in provinces.values())} quận/huyện, "
          f"{n_st} đường (theo phường), {sum(len(p['projects']) for p in provinces.values())} dự án")

    mpath = ROOT / "server" / "models" / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))["models"]
        rows = [{"id": k, "name": m[k]["name"], "in_use": k == DEFAULT_MODEL,
                 "train_mae": m[k]["train"]["mae"], "cv_mae": (m[k]["cv"] or {}).get("mae_mean"), "cv_std": (m[k]["cv"] or {}).get("mae_std"),
                 **{x: m[k]["test"][x] for x in ("mae", "rmse", "r2", "mape")}} for k in ORDER if k in m]
        (WEB / "metrics.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        print("web/metrics.json:", len(rows), "mô hình")


if __name__ == "__main__":
    main()
