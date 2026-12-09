"""Chia train / val / test CHẶT HƠN src/split.py: nhóm theo (địa chỉ, diện tích), KHÔNG dùng giá.

    python -m src.split_strict

src/split.py nhóm theo (địa chỉ, diện tích, giá) nên tin đăng lại với giá đã chỉnh vẫn có thể rơi vào hai tập khác nhau
(≈23% dòng test có cùng địa chỉ + diện tích với một dòng train). Ở đây mọi dòng cùng (địa chỉ, diện tích) luôn nằm chung một tập.
Cách chia, tỷ lệ 70/15/15, phân tầng theo tỉnh và seed giữ nguyên như src/split.py để so sánh được.
Đầu ra: data/splits_strict/{train,val,test}.csv (không đụng data/splits/).
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
SPLIT_DIR = ROOT / "data" / "splits_strict"
SEED, N_FOLDS = 42, 20            # 20 phần: 3 test (15%), 3 val (15%), 14 train (70%)
RARE_PROVINCE_MIN = 100
GROUP_KEY = ["dia_chi", "dien_tich"]


def split(df):
    cnt = df["tinh"].value_counts()
    strat = df["tinh"].where(df["tinh"].map(cnt) >= RARE_PROVINCE_MIN, "Khác")
    groups = df.groupby(GROUP_KEY, dropna=False).ngroup()
    fold = pd.Series(-1, index=df.index)
    for i, (_, idx) in enumerate(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(df, strat, groups)):
        fold.iloc[idx] = i
    return df[fold >= 6], df[(fold >= 3) & (fold < 6)], df[fold < 3]


def load_splits():
    return tuple(pd.read_csv(SPLIT_DIR / f"{n}.csv", encoding="utf-8-sig") for n in ("train", "val", "test"))


def main():
    df = pd.read_csv(INTERIM / "04_values_fixed.csv", encoding="utf-8-sig")
    train, val, test = split(df)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(SPLIT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    key = lambda d: d[GROUP_KEY].astype(str).agg("|".join, axis=1)
    overlap = {n: int(key(p).isin(set(key(train))).sum()) for n, p in (("val", val), ("test", test))}
    top = df["tinh"].value_counts().head(5).index
    info = {"train/val/test": [len(train), len(val), len(test)], "giao nhau theo (địa chỉ, diện tích) với train": overlap,
            "giá/m² trung vị": [round(float(p["gia_m2"].median()), 1) for p in (train, val, test)],
            "tỷ lệ 5 tỉnh lớn nhất (test)": test["tinh"].value_counts(normalize=True).reindex(top).round(3).to_dict()}
    (SPLIT_DIR / "split_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
