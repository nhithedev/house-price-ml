"""Đọc các tập đã chia và xác định thư mục đầu ra của mô hình."""
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
EXPERIMENTS = FOLDER.parent
ROOT = EXPERIMENTS.parent

# Đường dẫn dự án cũng giúp joblib đọc các pipeline cũ lưu src.features.prepare.
sys.path[:0] = [str(EXPERIMENTS), str(ROOT)]
packages = EXPERIMENTS / ".venv" / "packages"
if packages.is_dir():
    sys.path.append(str(packages))

import pandas as pd


def read_split(name):
    path = ROOT / "data" / "splits" / f"{name}.csv"
    return pd.read_csv(path, encoding="utf-8-sig")
