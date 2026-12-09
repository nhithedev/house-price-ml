# Dự đoán giá nhà Việt Nam

Dự án Machine Learning: nhập thông tin một căn nhà (tỉnh, quận, phường, tên đường hoặc dự án, diện tích, số tầng...) và mô hình ước tính **giá bán theo triệu đồng/m²**, kèm khoảng dự đoán 80% và các yếu tố ảnh hưởng nhiều nhất. Có kèm một trang web để thử trực tiếp.

**Kết quả tóm tắt:** mô hình tốt nhất (XGBoost) có MAE 15,6 triệu/m² (MAPE 16,5%, R² = 0,839) trên tập kiểm tra chưa từng dùng để chọn gì. Sai số giữa CV, val và test khớp nhau (15,9 / 15,9 / 15,6), nên kết quả ổn định trên dữ liệu mới.

## Mục lục

1. [Chạy thử nhanh](#1-chạy-thử-nhanh)
2. [Dữ liệu](#2-dữ-liệu)
3. [Tiền xử lý và chia dữ liệu](#3-tiền-xử-lý-và-chia-dữ-liệu)
4. [Đặc trưng và mô hình](#4-đặc-trưng-và-mô-hình)
5. [Kết quả](#5-kết-quả)
6. [Cấu trúc thư mục](#6-cấu-trúc-thư-mục)
7. [Chạy lại toàn bộ từ đầu](#7-chạy-lại-toàn-bộ-từ-đầu)
8. [Hạn chế cần biết](#8-hạn-chế-cần-biết)

---

## 1. Chạy thử nhanh

Yêu cầu: Python 3.11 trở lên (dự án được làm trên 3.14).

```bash
git clone <địa-chỉ-repo>
cd house-price-ml

python -m venv .venv
.venv\Scripts\activate            # Windows. macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Lưu ý:** repo **không chứa file mô hình** (`*.joblib`, riêng Random Forest nặng khoảng 540 MB). Lần đầu bạn cần tạo chúng:

```bash
python -m src.preprocess          # làm sạch dữ liệu (vài giây)
python -m src.split_strict        # chia train/val/test không rò rỉ (vài giây)
python -m src.train               # huấn luyện 5 mô hình, tham số đã chọn sẵn trong src/models.py (khoảng 1 phút)
python -m src.make_options        # dữ liệu cho giao diện web
```

Sau đó chạy web:

```bash
uvicorn server.app:app --reload
```

Mở http://127.0.0.1:8000, chọn tỉnh, quận, phường, (tên đường hoặc dự án), nhập diện tích rồi bấm **Dự đoán giá**.
- **Chọn mô hình** ngay trên form (XGBoost mặc định; LightGBM, Random Forest, Ridge, Trung vị). Mô hình nạp lần đầu khi được chọn (Random Forest nặng nên chậm hơn).
- **Kết quả** gồm giá/m², tổng giá, khoảng dự đoán 80%, so sánh với trung vị khu vực, các yếu tố ảnh hưởng nhiều nhất (XGBoost, LightGBM), cảnh báo khi đường/dự án chưa có trong dữ liệu hoặc giá vượt phạm vi dữ liệu.
- **Bảng so sánh 5 mô hình** (MAE Train / CV / Test, RMSE, R², MAPE) ở cuối trang. Tài liệu API tự sinh: http://127.0.0.1:8000/docs.

Đổi mô hình mặc định: đặt biến môi trường `MODEL` (`xgboost`, `lightgbm`, `rf`, `ridge`, `median`).

> Nếu không chạy server, giao diện vẫn mở được (ví dụ `python -m http.server 8000 -d web`) nhưng nút dự đoán chỉ cho ước tính tạm theo giá trung vị khu vực, có ghi rõ trên màn hình.

---

## 2. Dữ liệu

- **File dùng:** `original-dataset/vietnam_housing_dataset.csv` — 30.229 tin rao bán nhà trên cả nước, thu thập từ trang batdongsan (Hà Nội và Hồ Chí Minh chiếm khoảng 75%).
- **Các cột:** địa chỉ, diện tích, mặt tiền, đường vào, hướng nhà, hướng ban công, số tầng, số phòng ngủ, số phòng tắm, pháp lý, nội thất và **giá (tỷ đồng, cho cả căn)**.
- **Biến dự đoán:** giá trên mỗi m² = giá × 1000 / diện tích (triệu đồng/m²). Dùng giá/m² để so sánh công bằng giữa nhà to và nhà nhỏ; tổng giá = giá/m² × diện tích.
- **Điểm cần biết:** dữ liệu chỉ có nhà giá tối đa khoảng **11,5 tỷ** (99% dưới 10 tỷ). Mô hình vì vậy không dự đoán được biệt thự hay nhà cao cấp.

---

## 3. Tiền xử lý và chia dữ liệu

Việc làm sạch gồm **4 bước** (ghi vào `data/interim/`), sau đó là bước chia tập.

| Bước | Làm gì | File ra | Số dòng |
|---|---|---|---|
| (gốc) | | `vietnam_housing_dataset.csv` | 30.229 |
| 1. Chuẩn hoá | Đổi tên cột; tách địa chỉ thành tỉnh / quận / phường / đường; sửa tên tỉnh viết sai; tính giá/m²; hợp nhất các cách viết của cùng một quận/phường. Bỏ 11 dòng không xác định được tỉnh | `01_standardized.csv` | 30.218 |
| 2. Loại trùng | Bỏ tin đăng lại (giống nhau ở địa chỉ, diện tích, giá, số tầng, số phòng, mặt tiền, đường vào); giữ bản đầy đủ nhất | `02_deduplicated.csv` | 29.976 |
| 3. Loại ngoại lai | Bỏ giá/m² ngoài 10–400 triệu, diện tích ngoài 10–300 m², nhà có dưới 4 m² mỗi phòng ngủ, phòng tắm nhiều hơn phòng ngủ quá 2, phòng ngủ vượt 3 × số tầng + 3 | `03_filtered.csv` | 29.601 |
| 4. Sửa số đo | Mặt tiền > 30 m hoặc đường vào > 40 m chuyển thành "thiếu"; bỏ 25 dòng có chiều sâu ước tính dưới 3 m | `04_values_fixed.csv` | 29.576 |
| 5. Chia tập | 70% **train** / 15% **val** / 15% **test** | `data/splits_strict/` | 20.690 / 4.441 / 4.445 |

**Chia tập không rò rỉ** (`src/split_strict.py`): các tin có cùng (địa chỉ, diện tích) luôn nằm chung một tập (`StratifiedGroupKFold`, phân tầng theo tỉnh, hạt giống 42), nên số cặp trùng giữa test và train bằng 0. Cách chia theo khoá (địa chỉ, diện tích, giá) trước đây để lọt khoảng 23% dòng test có cùng địa chỉ và diện tích với một dòng ở train.

Phần xử lý còn lại nằm trong pipeline mô hình và chỉ học trên train: điền thiếu bằng trung vị kèm cột "vốn thiếu", one-hot cho biến phân loại (giá trị dưới 20 lần gộp chung), học trên `log1p(giá/m²)`.

---

## 4. Đặc trưng và mô hình

**Đặc trưng** (`src/features.py`, `src/features_v2.py`): 13 trường thô + tên đường + tên dự án, thêm:
- **Mã hoá mục tiêu phân cấp, làm mịn** (tỉnh → quận → phường → đường; phường → dự án), tính out-of-fold theo nhóm (địa chỉ, diện tích) khi huấn luyện để không rò rỉ. Làm mịn `m = 1`.
- 5 đặc trưng phái sinh: chiều sâu ước tính, diện tích mỗi tầng, phòng ngủ mỗi tầng, phòng tắm/phòng ngủ, mặt tiền/đường vào.

**Năm mô hình** (`src/models.py`), cùng một pipeline đặc trưng:

| Mô hình | Vai trò | Tham số chọn (dò trên val) |
|---|---|---|
| Trung vị | Mốc tham chiếu | – |
| Ridge | Mô hình đơn giản | `alpha` = 0,3 |
| Random Forest | Tầng giữa | 300 cây, `min_samples_leaf` = 1, `max_features` = 0,6 |
| LightGBM | Boosting (mạnh) | 1000 vòng, `num_leaves` = 127, `learning_rate` = 0,05, `min_child_samples` = 10 |
| XGBoost | Boosting (mạnh, **mặc định**) | `max_depth` = 10, 1400 cây, `learning_rate` = 0,03, `subsample` = 0,7 |

Tham số được dò bằng tìm kiếm ngẫu nhiên (`src/tune_v2.py`, 10 cấu hình mỗi mô hình, cấu hình cũ luôn là cấu hình đầu tiên) và chọn theo MAE trên **val**, không dùng test. Một số tham số nằm ở biên của lưới (xem `at_edge` trong `results/tuned/*.json`), nghĩa là có thể còn dư địa chỉnh thêm.

---

## 5. Kết quả

Tập **test** (4.445 tin) chỉ được chấm sau khi đã chọn mô hình và tham số. MAE, RMSE tính bằng triệu/m²; CV là 5 fold chia theo nhóm trên train+val.

| Mô hình | MAE Train | MAE CV | MAE Test | RMSE Test | R² Test | MAPE Test |
|---|---|---|---|---|---|---|
| Trung vị (mốc) | 44,08 | 44,30 ± 0,26 | 45,14 | 55,5 | −0,012 | 65,1% |
| Ridge | 16,33 | 18,11 ± 0,18 | 18,05 | 25,2 | 0,792 | 19,1% |
| Random Forest | 9,72 | 16,32 ± 0,20 | 16,23 | 23,1 | 0,825 | 17,2% |
| LightGBM | 8,50 | 16,11 ± 0,13 | 15,90 | 22,5 | 0,833 | 16,9% |
| **XGBoost** | 9,18 | **15,88 ± 0,22** | **15,57** | 22,2 | **0,839** | **16,5%** |

- Các mô hình cây có MAE Train thấp hơn Test nhiều: đó là đặc tính của cây sâu. Độ tin cậy dựa vào việc CV, val và test khớp nhau (XGBoost 15,88 / 15,87 / 15,57), và test chưa bao giờ được dùng để chọn tham số. CV hơi lạc quan vì val nằm trong tập gộp.
- Kiểm định cặp (bootstrap 2.000 lần trên test): mọi cặp mô hình đều khác biệt có ý nghĩa; XGBoost tốt hơn LightGBM 0,33 [0,17; 0,50] và Random Forest 0,66 [0,47; 0,85].
- Mã hoá tên đường và dự án giúp giảm MAE CV khoảng 0,5 (LightGBM 16,71 → 16,18; XGBoost 16,39 → 15,90); đặc trưng phái sinh đóng góp rất nhỏ (0,04–0,07).
- Khoảng dự đoán 80%: phủ 80,2% trên test (Hà Nội 83%, Hồ Chí Minh 82%, tỉnh khác 73%). Kém phủ hơn ở giá rất thấp (< 60 triệu/m²) và rất cao (≥ 200).

Số liệu chi tiết: `server/models/metrics.json`, `results/final/summary.json`.

---

## 6. Cấu trúc thư mục

```
original-dataset/   dữ liệu thô (chỉ vietnam_housing_dataset.csv được dùng)
data/
  interim/          kết quả từng bước tiền xử lý (01-04) + log + các dòng bị loại
  splits_strict/    train.csv, val.csv, test.csv (chia theo nhóm, không rò rỉ)
  splits/           bộ chia cũ (chỉ để đối chiếu)
src/
  preprocess.py     tiền xử lý, bước 1-4
  split_strict.py   bước 5: chia train/val/test theo nhóm
  features.py       đặc trưng cơ bản (tiền xử lý trong pipeline)
  features_v2.py    + mã hoá tên đường/dự án, đặc trưng phái sinh
  models.py         5 mô hình và tham số đã chọn
  tune_v2.py        dò tham số (tìm kiếm ngẫu nhiên, chọn bằng val, CV 5 fold)
  train.py          huấn luyện 5 mô hình, chấm train/val/test, lưu cho web
  ablate_final.py   thử bỏ mã hoá đường/dự án và đặc trưng phái sinh
  final_analysis.py kiểm định cặp, khoảng dự đoán, SHAP, phụ thuộc từng phần
  explain.py        TreeSHAP theo nhóm đặc trưng (dùng cho biểu đồ và web)
  evaluate.py       các chỉ số (MAE, RMSE, R², MAPE)
  make_options.py   sinh dữ liệu cho giao diện web
server/
  app.py            API (FastAPI), đồng thời phục vụ giao diện web
  models/           mô hình đã huấn luyện (*.joblib, không có trong git) và metrics.json
web/                giao diện (HTML + CSS + JS thuần, không cần build)
results/            tuned/ (tham số + CV), ablate/ (thí nghiệm bỏ đặc trưng), final/ (kết quả cuối)
TIEN_DO.md          nhật ký tiến độ
```

---

## 7. Chạy lại toàn bộ từ đầu

```bash
python -m src.preprocess       # 1. tiền xử lý, bước 1-4 -> data/interim/
python -m src.split_strict     # 2. chia train/val/test -> data/splits_strict/
python -m src.tune_v2 --model xgboost --trials 10 --threads 3    # 3. (tuỳ chọn) dò tham số, lặp cho lightgbm, rf, ridge -> results/tuned/
python -m src.train            # 4. huấn luyện 5 mô hình, lưu server/models/
python -m src.final_analysis   # 5. kiểm định cặp, khoảng dự đoán, SHAP -> results/final/
python -m src.make_options     # 6. dữ liệu cho giao diện web
```

- Bước 3 là tuỳ chọn: tham số đã chép sẵn trong `src/models.py`. Muốn có điểm CV và khoảng dự đoán trong `metrics.json` thì cần `results/tuned/*.json`.
- Các hạt giống đã cố định nên kết quả chạy lại trùng.
- Test chỉ nên được chấm sau khi đã chốt mô hình; đừng chỉnh tham số dựa trên điểm test.

---

## 8. Hạn chế cần biết

- **Giá bị chặn ở khoảng 10 tỷ:** mô hình không dự đoán được nhà cao cấp; web cảnh báo khi tổng giá vượt mức này.
- **Không có cột thời gian:** không chia theo thời gian và không đánh giá được tác động của biến động giá thị trường.
- **Giá niêm yết, không phải giá giao dịch.**
- **Hồi quy về trung bình:** nhà rất rẻ bị đoán cao và nhà đắt (≥ 7 tỷ) bị đoán thấp hơn giá thật.
- **Tỉnh ít dữ liệu** (43 tỉnh dưới 100 tin): sai số tương đối cao hơn, khoảng dự đoán kém phủ hơn (73%).
- **Đường/dự án chưa từng thấy** được xử lý bằng mức giá của phường/khu vực, độ chính xác thấp hơn.
- CV hơi lạc quan vì tập val nằm trong tập gộp; một số tham số nằm ở biên lưới dò.
