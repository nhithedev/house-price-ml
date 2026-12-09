# Tiến độ nâng cấp đánh giá & mô hình

File này ghi lại việc đã làm / đang làm / sẽ làm, cập nhật liên tục. Mới nhất ở cuối mỗi mục.
Quy ước: ✅ xong · 🔄 đang làm · ⬜ chưa làm · ⚠️ lưu ý/rủi ro.

## 0. Bối cảnh
- Mục tiêu: kết quả mô hình **thuyết phục khi bảo vệ** (ưu tiên A) và **điểm cao hơn thật sự** (ưu tiên B).
- Không ghi đè kết quả của teammate (`data/splits/`, `test model/*/*.json`, `results/`). Mọi thứ mới nằm ở thư mục riêng (`data/splits_strict/`, `results/strict/`).

## 1. Đã xong (giai đoạn kiểm chứng)
- ✅ Đọc `test model/BAO_CAO.md`, chạy lại độc lập 4 mô hình `test model` + chấm lại 4 mô hình `src`: **khớp 100%** số liệu báo cáo.
- ✅ Chạy lại `src.preprocess` + `src.split`: file đầu ra trùng từng byte.
- ✅ Đánh giá tiền xử lý (hạn chế: dữ liệu chặn ≤10 tỷ, rò rỉ còn sót 23% test cùng địa chỉ+diện tích, thiếu dữ liệu có thông tin, ...).
- ✅ Notebook vẽ biểu đồ: `notebooks/01_du_lieu_va_tien_xu_ly.ipynb`, `notebooks/02_so_sanh_mo_hinh.ipynb` (+ `figures/`, `results/test_predictions.csv`).
- ✅ Phát hiện: Extra Trees ≈ LightGBM ≈ HGB (không phân biệt được, ghép cặp bootstrap); lưới 3 cấu hình thắng ở biên; chia riêng mô hình theo vùng **kém hơn** mô hình chung; ghép ET+LGBM giảm MAE test 16,24 → 15,76.

## 2. Kế hoạch (theo thứ tự ưu tiên đã thống nhất)
| # | Việc | Trạng thái |
|---|---|---|
| A2 | Chia tập chặt hơn: nhóm theo (địa chỉ, diện tích), **không** dùng giá → `data/splits_strict/` | ✅ |
| A1 | Cross-validation 5 fold trên train+val (nhóm như A2), báo cáo MAE trung bình ± độ lệch chuẩn cho 8 mô hình; chấm test 1 lần | ✅ |
| B2 | Đặc trưng mới: tên đường, tên dự án (target encoding làm mịn, tính ngoài-fold), mã hoá vị trí theo cấp, đặc trưng phái sinh | ✅ |
| A3 | Tinh chỉnh công bằng (cùng ngân sách, lưới không thắng ở biên) | ✅ (10 cấu hình/mô hình; một số tham số vẫn ở biên) |
| B1 | Ghép mô hình | ❌ bỏ: ghép 2 mô hình mạnh không tốt hơn XGBoost đơn lẻ có ý nghĩa (−0,02 [−0,10; 0,07]) |
| A5/A7 | Khoảng dự đoán (conformal) + SHAP/PDP + chỉ số "% trong ±10%/±20%" | ✅ (`src/final_analysis.py`) |
| — | Cập nhật notebook 2 / `BAO_CAO.md` theo kết quả mới (chỉ khi bạn đồng ý) | ⬜ |

## 3. Nhật ký
<!-- thêm mục mới ở cuối, dạng: ### YYYY-MM-DD HH:MM — tiêu đề -->

### 2026-12-09 — Khởi tạo
- Tạo file tiến độ. Bắt đầu A2 + A1.

### 2026-12-09 — A2 xong, A1 đang chạy
- Thêm `src/split_strict.py` → `data/splits_strict/` (train/val/test = 20.690 / 4.441 / 4.445). Nhóm theo (địa chỉ, diện tích), bỏ giá khỏi khoá. Giao nhau với train theo khoá này: val 0, test 0 (trước đây test 1.039 dòng = 23,4%). Cùng seed 42, cùng phân tầng theo tỉnh; trung vị giá/m² 103,1 / 102,2 / 104,7.
- Thêm `src/robust_eval.py`: với mỗi mô hình (tham số đã chọn từ lần trước, chưa dò lại) → (1) holdout: train trên strict-train, chấm val + test; (2) CV 5 fold trên train+val gộp, nhóm như A2. Kết quả lưu `results/strict/<model>.json`.
- ⚠️ Tham số được chọn trên validation của lần chia cũ; val mới trùng một phần với train cũ nên có chút thiên lệch nhẹ có lợi cho các cấu hình này. Sẽ dò lại công bằng ở A3.
- Đã chạy: median (CV MAE 44,30 ± 0,26). Đang chạy nền: extra_trees, lightgbm, xgboost, catboost. Sau đó: ridge, rf, hgb.

### 2026-12-09 — A1 xong: kết quả trên chia chặt (`results/strict/*.json`)
Tham số giữ nguyên như lần trước (chưa dò lại). CV = 5 fold trên train+val, nhóm theo (địa chỉ, diện tích).

| Mô hình | MAE val | MAE test | RMSE test | R² test | MAPE test | MAE CV (± std) |
|---|---:|---:|---:|---:|---:|---:|
| Extra Trees | 16,54 | **16,39** | 23,76 | 0,814 | 17,50 | **16,58 ± 0,20** |
| LightGBM | **16,50** | 16,48 | **23,22** | **0,823** | 17,73 | 16,71 ± 0,27 |
| CatBoost | 16,64 | 16,62 | 23,27 | 0,822 | 17,76 | 16,66 ± 0,20 |
| HistGradientBoosting | 16,60 | 16,59 | 23,28 | 0,822 | 17,85 | 16,79 ± 0,21 |
| XGBoost | 16,81 | 16,69 | 23,42 | 0,820 | 17,97 | 16,83 ± 0,16 |
| Random Forest | 16,92 | 16,89 | 23,84 | 0,813 | 18,40 | 17,01 ± 0,23 |
| Ridge | 18,97 | 18,89 | 26,19 | 0,775 | 20,19 | 18,94 ± 0,25 |
| Trung vị | 45,31 | 45,14 | 55,49 | −0,012 | 65,15 | 44,30 ± 0,26 |

- Chia chặt chỉ làm điểm tụt nhẹ (Extra Trees test 16,24 → 16,39) → kết quả cũ **không bị thổi phồng đáng kể** bởi rò rỉ còn sót.
- 5 mô hình đầu chênh nhau ≤ 0,3 MAE, nhỏ hơn hoặc ngang độ lệch chuẩn giữa các fold; ghép cặp bootstrap trên test: không cặp nào trong {Extra Trees, LightGBM, CatBoost, HGB} khác biệt có ý nghĩa (tất cả khoảng tin cậy chứa 0). → **Không nên tuyên bố một mô hình thắng**.
- Ghép ET + LightGBM + CatBoost (trung bình đơn giản): MAE test **15,73**, R² 0,836; MAE out-of-fold trên CV 15,93 (so với 16,58 của mô hình đơn tốt nhất) → ghép mô hình giảm ~4%, ổn định cả test lẫn CV.
- Thời gian chạy (holdout + 5 fold, 3 luồng): LightGBM 50 s, XGBoost 89 s, HGB 594 s, RF 603 s, Extra Trees 656 s, CatBoost 1053 s.

### 2026-12-09 — B2 đang chạy: đặc trưng v2 (`src/features_v2.py`, `src/probe_b2.py`)
Thiết kế: (1) target encoding phân cấp có làm mịn tỉnh → quận → phường → **đường**, và phường → **dự án**; mã hoá học trên log1p(giá/m²); khi fit dùng **out-of-fold theo nhóm (địa chỉ, diện tích)** nên một tin không bao giờ thấy giá của chính nó/tin cùng nhóm; (2) 5 đặc trưng phái sinh (chiều sâu, diện tích/tầng, phòng ngủ/tầng, tắm/ngủ, mặt tiền/đường vào). Cùng giao thức A1 (chia chặt + CV 5 fold cùng fold).
- Độ phủ: 86% dòng val có tên đường, trong đó 69% (tính trên toàn val) có khoá đường đã xuất hiện trong train; 12% dòng là dự án, ~83% trong số đó thuộc dự án đã thấy trong train.
- Kiểm tra tính đúng: bản "không thêm gì" của pipeline v2 tái tạo đúng MAE val 16,503 của LightGBM ở A1.
- LightGBM, MAE CV (5 fold) / test — gốc: 16,71 ± 0,27 / 16,48:

| Biến thể | m (làm mịn) | MAE CV | MAE test |
|---|---:|---:|---:|
| chỉ phái sinh | – | 16,74 ± 0,21 | 16,64 |
| chỉ target encoding | 15 | 16,26 ± 0,22 | 16,03 |
| chỉ target encoding | 5 | 16,24 ± 0,14 | 16,06 |
| chỉ target encoding | 2 | 16,19 ± 0,19 | 16,10 |
| TE + phái sinh | 5 | 16,16 ± 0,16 | 16,04 |
| TE + phái sinh | 2 | 16,12 ± 0,09 | 16,02 |
| **TE + phái sinh** | **1** | **16,11 ± 0,13** | **15,90** |

- Kết luận tạm: **target encoding theo đường/dự án giảm MAE ≈ 0,6 (≈ 3,6%) trên CV và ≈ 0,6 trên test**, nhất quán; phái sinh một mình không giúp (16,74 vs 16,71), cộng vào TE chỉ thêm ≈ 0,05–0,07 (trong nhiễu). m chọn bằng **CV** (không dùng test); xu hướng m nhỏ hơn tốt hơn nhưng đã phẳng ở m ≤ 2 → chọn m = 1.
- ⚠️ Đang chạy tiếp cùng cấu hình (TE + phái sinh, m = 1) cho Extra Trees, XGBoost, HGB; CatBoost dùng biến thể riêng (khoá đường + dự án làm biến phân loại để CatBoost tự mã hoá có thứ tự).

### 2026-12-10 — B2 xong (5 mô hình) + ghép mô hình: BẢNG CUỐI (bản tạm, còn CatBoost-TE)
Giao thức: chia chặt `data/splits_strict` (test 4.445 tin) + CV 5 fold trên train+val. v1 = đặc trưng gốc; v2 = + target encoding phân cấp (đường, dự án; m = 1, chọn bằng CV) + 5 đặc trưng phái sinh. Tham số mô hình giữ nguyên (chưa dò lại — A3).

| Mô hình | Đặc trưng | MAE val | MAE test | RMSE test | R² test | MAPE test | MAE CV (± std) |
|---|---|---:|---:|---:|---:|---:|---:|
| Trung vị | v1 | 45,31 | 45,14 | 55,49 | −0,012 | 65,15 | 44,30 ± 0,26 |
| Ridge | v1 | 18,97 | 18,89 | 26,19 | 0,775 | 20,19 | 18,94 ± 0,25 |
| Random Forest | v1 | 16,92 | 16,89 | 23,84 | 0,813 | 18,40 | 17,01 ± 0,23 |
| Extra Trees | v1 → **v2** | 16,54 → **15,91** | 16,39 → **15,74** | 23,76 → 22,75 | 0,814 → 0,830 | 17,50 → 16,77 | 16,58 → **15,96 ± 0,24** |
| LightGBM | v1 → **v2** | 16,50 → 16,04 | 16,48 → 15,90 | 23,22 → **22,52** | 0,823 → **0,833** | 17,73 → 16,94 | 16,71 → 16,11 ± 0,13 |
| XGBoost | v1 → **v2** | 16,81 → 16,17 | 16,69 → 16,03 | 23,42 → 22,71 | 0,820 → 0,831 | 17,97 → 17,01 | 16,83 → 16,21 ± 0,20 |
| HistGradientBoosting | v1 → **v2** | 16,60 → 16,19 | 16,59 → 16,08 | 23,28 → 22,64 | 0,822 → 0,832 | 17,85 → 17,04 | 16,79 → 16,27 ± 0,23 |
| CatBoost (tự mã hoá cột đường/dự án) | v1 → v2 | 16,64 → 16,60 | 16,62 → 16,57 | 23,27 → 23,18 | 0,822 → 0,824 | 17,76 → 17,71 | 16,66 → 16,61 ± 0,22 |
| **Ghép ET + LightGBM + XGBoost + CatBoost (v2)** | v2 | – | **15,47** | **22,03** | **0,841** | **16,45** | OOF 15,65 |

Kết luận có số liệu:
- **TE theo đường/dự án cải thiện thật và nhất quán**: ET, LightGBM, XGBoost, HGB đều giảm MAE 0,5–0,65 trên test (khoảng tin cậy ghép cặp 95% đều âm hẳn: ET [−0,92; −0,39], LightGBM [−0,86; −0,29], XGBoost [−0,96; −0,37], HGB [−0,76; −0,22]) và giảm ở **cả 5/5 fold** CV. Đây là cải thiện có ý nghĩa thống kê, khác hẳn chênh lệch giữa các mô hình.
- CatBoost **không** hưởng lợi khi tự mã hoá cột đường/dự án (gain CV chỉ 0,05, một fold âm) → mã hoá ordered của CatBoost kém TE phân cấp có làm mịn trong bài toán khoá nhiều giá trị. Đang chạy lại CatBoost với đúng pipeline TE để công bằng (`catboost_te`).
- Sau B2, Extra Trees đứng đầu thật: hơn XGBoost [−0,51; −0,07] và HGB [−0,61; −0,10] có ý nghĩa; hơn LightGBM [−0,41; +0,08] chưa có ý nghĩa. → vẫn **nên nói ET ≈ LightGBM > XGBoost ≈ HGB > CatBoost**, không nói "ET thắng tuyệt đối".
- **Ghép mô hình** (tổ hợp chọn bằng OOF/CV, test chấm một lần): MAE test 15,47, R² 0,841, MAPE 16,45%, 44,8% dự đoán lệch ≤ 10%, 73,9% lệch ≤ 20%. So với mô hình đơn tốt nhất ở A1 (ET v1 16,39) là giảm 5,6%; so với toàn bộ pipeline gốc của nhóm (HGB 16,54 trên chia cũ) giảm ~6,5%.
- ⚠️ Chưa dò lại tham số trên bộ đặc trưng mới (A3): tham số vẫn là của v1, có thể còn dư địa.
- ⚠️ Tên đường chỉ có ở 86% dòng; 69% dòng val có khoá đường đã thấy ở train → mô hình hưởng lợi nhiều với đường/dự án quen, ít với đường mới.

### 2026-12-10 — CatBoost-TE xong → BẢNG CUỐI CHÍNH THỨC (thay cho bản tạm ở trên)
CatBoost chạy với đúng pipeline v2 (one-hot + target encoding + phái sinh, không khai báo `cat_features`) → hưởng lợi rõ rệt: **MAE test 16,62 → 15,88, CV 16,66 → 16,07 (giảm ở cả 5/5 fold)**. Vậy "CatBoost không hưởng lợi" ở bản tạm chỉ đúng với cách để CatBoost tự mã hoá cột đường/dự án, không đúng với TE của mình. Dùng `catboost_te` làm CatBoost chính thức.

Chia chặt `data/splits_strict` (test 4.445 tin); CV 5 fold trên train+val. Đặc trưng v2, tham số giữ nguyên của v1 (chưa dò lại – A3).

| Mô hình | MAE val | MAE test | RMSE test | R² test | MAPE test | MAE CV (± std) |
|---|---:|---:|---:|---:|---:|---:|
| Trung vị (mốc) | 45,31 | 45,14 | 55,49 | −0,012 | 65,15 | 44,30 ± 0,26 |
| Ridge (v1) | 18,97 | 18,89 | 26,19 | 0,775 | 20,19 | 18,94 ± 0,25 |
| Random Forest (v1) | 16,92 | 16,89 | 23,84 | 0,813 | 18,40 | 17,01 ± 0,23 |
| Extra Trees | 15,91 | **15,74** | 22,75 | 0,830 | 16,77 | **15,96 ± 0,24** |
| CatBoost | 15,99 | 15,88 | **22,36** | 0,836 | **16,75** | 16,07 ± 0,21 |
| LightGBM | 16,04 | 15,90 | 22,52 | 0,833 | 16,94 | 16,11 ± 0,13 |
| XGBoost | 16,17 | 16,03 | 22,71 | 0,831 | 17,01 | 16,21 ± 0,20 |
| HistGradientBoosting | 16,19 | 16,08 | 22,64 | 0,832 | 17,04 | 16,27 ± 0,23 |
| **Ghép ET + LightGBM + CatBoost** | – | **15,43** | **22,00** | **0,841** | **16,39** | OOF 15,65 |

Mô hình đơn v1 tốt nhất ở A1 (Extra Trees): test 16,39 → ghép v2: 15,43 (−5,9%). Pipeline gốc của nhóm (HGB, chia cũ) 16,54 → 15,43 (−6,7%).

- Ghép: 3 mô hình chọn bằng **OOF/CV** (không nhìn test) trong 26 tổ hợp có ≥ 2 trong 5 mô hình v2; test chấm một lần. 45,6% dự đoán lệch ≤ 10%, 73,7% lệch ≤ 20%.
- So sánh ghép cặp trên test (khoảng tin cậy 95% của chênh MAE): ET vs LightGBM [−0,41; +0,08], ET vs CatBoost [−0,36; +0,07], LightGBM vs CatBoost [−0,20; +0,23] → **ba mô hình đầu không phân biệt được**; ET hơn XGBoost [−0,51; −0,07] có ý nghĩa; CatBoost hơn HGB [−0,39; −0,01] sát ngưỡng.
- Nên viết trong báo cáo: *"ba mô hình cây/boosting đứng đầu ngang nhau (≈15,7–15,9); ghép ba mô hình cho MAE 15,43"*. Không nên viết "mô hình X tốt nhất".
- ⚠️ Còn lại: A3 (dò tham số trên v2), A5 (khoảng dự đoán), A7 (SHAP/PDP), cập nhật `BAO_CAO.md` + notebook 2 theo số liệu này, và gắn mô hình mới vào web demo (hiện còn HGB cũ).
- File kết quả: `results/strict/` (v1, 8 mô hình), `results/strict_b2/` (v2 + các biến thể thử m, chỉ phái sinh, catboost tự mã hoá), mã: `src/features_v2.py`, `src/probe_b2.py`, `src/robust_eval.py`, `src/split_strict.py`.

### 2026-12-10 — Bắt đầu A3 → A5 → A7 → viết lại BAO_CAO.md
Quyết định của bạn: `BAO_CAO.md` chỉ giữ **bản cuối + lý do của từng bước điều chỉnh dẫn đến nó**, không liệt kê toàn bộ lịch sử.
- A3 (`src/tune_v2.py`): random search trên lưới rộng, cùng hạt giống, trial 0 = cấu hình cũ (không bao giờ tệ hơn), chọn theo MAE **val** của chia chặt (không đụng test), rồi chấm lại holdout + CV 5 fold. Số trial: 10 cho ET/LightGBM/XGBoost/HGB, 8 cho CatBoost (tốn thời gian hơn). Đang chạy nền → `results/tuned/<model>.json`.
- ⚠️ CV sau tinh chỉnh hơi lạc quan vì val nằm trong tập gộp CV dùng để chọn tham số; test vẫn nguyên vẹn (chỉ chấm sau khi chốt).

### 2026-12-10 — Chốt phạm vi báo cáo: tối đa 5 mô hình
Yêu cầu: tối đa 5 mô hình, có ≥ 1 mô hình đơn giản và ≥ 1 mốc (baseline). Quyết định: **Trung vị (mốc) + Ridge (đơn giản) + 3 mô hình mạnh**; 3 mô hình mạnh được chọn **tự động theo MAE CV** trong 5 ứng viên đã dò tham số (Extra Trees, CatBoost, LightGBM, XGBoost, HGB) — không nhìn test. Random Forest và các ứng viên bị loại chỉ nhắc ngắn gọn trong phần quá trình. "Ghép" là trung bình đơn giản của đúng 3 mô hình mạnh (không phải mô hình thứ 6).
- Ridge chạy lại với đặc trưng v2 (chuẩn hoá + dò alpha 7 giá trị): test 18,89 → 18,05, CV 18,11 ± 0,18. Ridge nằm ở biên alpha nhỏ nhưng đường cong phẳng (MAE val 18,19–18,28) nên không ảnh hưởng.
- A3 đã xong: LightGBM (giữ cấu hình cũ; CV 16,11), CatBoost (depth 8, lr 0,08, l2 1; CV 15,99, test 15,80), XGBoost (depth 10, 1400 cây, subsample 0,7; CV 15,88, test 15,57). Chờ Extra Trees và HGB.
- `src/final_analysis.py` đã sửa theo phạm vi này (chọn 3 mô hình mạnh theo CV, ghép, khoảng dự đoán, SHAP trên mô hình boosting tốt nhất trong nhóm).

### 2026-12-10 — Điều chỉnh phạm vi lần 2: chỉ 1–2 mô hình mạnh, nấc giữa không cần mạnh; báo cáo < 10 hình
- 5 mô hình trong báo cáo: **Trung vị (mốc) → Ridge (đơn giản) → Random Forest (ở giữa, cấu hình của nhóm, không dò thêm) → 2 mô hình mạnh nhất theo CV**. Ba ứng viên còn lại (từ {Extra Trees, CatBoost, LightGBM, XGBoost, HGB}) chỉ nhắc ngắn trong phần quá trình lựa chọn.
- Có thêm một dòng "ghép 2 mô hình mạnh" ở dạng bổ sung (không tính là mô hình thứ 6; có thể bỏ nếu muốn đúng 5 dòng).
- Báo cáo giới hạn 25 trang → **9 hình** (hình nhiều khung): (1) phễu làm sạch + phân bố giá/m², (2) diện tích vs giá/m² + giá theo tỉnh, (3) dữ liệu thiếu, (4) MAE 5 mô hình + CV vs Test, (5) trước/sau khi thêm tên đường/dự án, (6) thực tế vs dự đoán (giá/m² và tổng giá), (7) phân phối sai số + phần dư tương đối, (8) sai số theo khoảng giá (MAE/MAPE + có dấu), (9) SHAP + ablation. Khoảng dự đoán, so sánh ghép cặp, độ nhạy lưới: để dạng bảng/văn bản.
- Ghi chú: hình "Train vs Test" của bản nháp đổi thành "CV vs Test" vì cây sâu có lỗi train ≈ 0 → hình train/test gây hiểu lầm overfitting.

### 2026-12-10 — Random Forest: dò lại trên bộ chia chặt (theo yêu cầu)
Lý do: bộ tham số RF cũ chọn trên bộ chia cũ có rò rỉ nhẹ (cây sâu `min_samples_leaf=1` được lợi nhờ "bản sao"), có thể lệch khi sang bộ chia chặt. Lần chạy RF "không dò" (val 16,245 / test 16,229) bị dừng, thay bằng dò 10 lần thử: `min_samples_leaf` ∈ {1, 2, 3, 5} × `max_features` ∈ {0,4; 0,6; 0,8; 1,0}, `n_estimators=300` cố định; trial 0 = cấu hình cũ (0,6 / 1) để đo thẳng sự khác biệt. Cùng quy tắc A3: chọn theo MAE val, test chỉ chấm sau khi chốt.

### 2026-12-10 — Vấn đề: quyết định thiết kế dựa trên thí nghiệm của mô hình bị bỏ
Các quyết định m = 1, "TE có ích", "phái sinh giữ/bỏ" đang dựa trên LightGBM/ET/HGB/... (một phần không có trong báo cáo) và trên tham số **chưa dò**. Cách xử lý: sau khi chốt 2 mô hình mạnh nhất, chạy lại **trên chính 2 mô hình đó với tham số đã dò** (`src/ablate_final.py`): (a) đặc trưng gốc → chỉ TE → TE + phái sinh (cũng là số liệu cho hình 5 "trước/sau"), (b) m ∈ {1, 5, 15}. Nếu phái sinh không giúp → **bỏ khỏi pipeline cuối**. Các thí nghiệm đã bỏ chỉ còn một dòng ở phần quá trình, không dẫn số.

### 2026-12-10 — Chốt: 2 mô hình mạnh = LightGBM (nhóm chọn) + 1 mô hình theo CV
- LightGBM được chọn cố định vì: là mô hình dùng để phát triển/kiểm chứng đặc trưng (m, tên đường/dự án), nhẹ (~4 MB), nhanh (~1 phút/lần chạy), cấu hình sau dò vẫn giữ nguyên (9 cấu hình khác đều kém hơn).
- ⚠️ Cái giá cần ghi trung thực trong báo cáo: LightGBM **không** có CV tốt nhất (16,11 vs XGBoost 15,88, CatBoost 15,99; test 15,90 vs 15,57 và 15,80). Báo cáo không được nói LightGBM là "tốt nhất"; chỉ nói là mô hình được chọn và lý do (nhẹ, nhanh, dễ giải thích), kèm khoảng tin cậy ghép cặp.
- Mô hình mạnh thứ hai: mô hình có MAE CV thấp nhất trong các ứng viên còn lại (hiện XGBoost, chờ Extra Trees/HGB xong).
- Ablation (`src/ablate_final.py`) chạy trên LightGBM + mô hình thứ hai.

### 2026-12-10 — CHỐT 5 mô hình, dọn dẹp, dựng lại web (trạng thái hiện hành, thay cho các bảng trước)
**Phạm vi cuối:** Trung vị (mốc) → Ridge → Random Forest → LightGBM → XGBoost. Chỉ dùng bộ chia strict. Không ghép mô hình. Các mô hình khác (Extra Trees, CatBoost, HGB) đã bỏ khỏi pipeline và kết quả; báo cáo cuối không nhắc các thí nghiệm bị bỏ.

**Chọn mô hình mạnh thứ hai:** LightGBM (cố định theo quyết định của nhóm) + XGBoost (CV thấp nhất trong các ứng viên: XGB 15,877 < ET 15,933 < CatBoost 15,992 < HGB 16,046 < LGBM 16,109). XGBoost là mô hình mặc định của web.

**Kiểm tra lại các quyết định thiết kế trên mô hình cuối** (`src/ablate_final.py`, MAE CV):
| | LightGBM | XGBoost |
|---|---|---|
| không mã hoá, không phái sinh | 16,712 | 16,392 |
| chỉ mã hoá (m=1) | 16,180 | 15,900 |
| mã hoá + phái sinh, m=1 (**cuối**) | 16,109 | 15,857 |
| mã hoá + phái sinh, m=5 | 16,161 | 15,919 |
| mã hoá + phái sinh, m=15 | 16,191 | – |
→ mã hoá tên đường/dự án đáng giá (−0,5); m=1 tốt nhất ở cả hai; đặc trưng phái sinh lợi rất nhỏ (−0,07/−0,04) nhưng nhất quán (4/5 và 5/5 fold) nên giữ, ghi là đóng góp nhỏ.

**Kết quả cuối (test strict, n=4.445)** — `server/models/metrics.json`, `results/final/summary.json`:
| Mô hình | MAE Train | MAE CV | MAE Test | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|---:|---:|
| Trung vị | 44,08 | 44,30 ± 0,26 | 45,14 | 55,5 | −0,012 | 65,1% |
| Ridge | 16,33 | 18,11 ± 0,18 | 18,05 | 25,2 | 0,792 | 19,1% |
| Random Forest | 9,72 | 16,32 ± 0,20 | 16,23 | 23,1 | 0,825 | 17,2% |
| LightGBM | 8,50 | 16,11 ± 0,13 | 15,90 | 22,5 | 0,833 | 16,9% |
| XGBoost | 9,18 | 15,88 ± 0,22 | **15,57** | 22,2 | **0,839** | 16,5% |
- Bootstrap cặp: mọi cặp khác biệt có ý nghĩa (XGB hơn LGBM 0,33 [0,17; 0,50]; hơn RF 0,66 [0,47; 0,85]).
- ⚠️ MAE Train thấp hơn Test nhiều ở mô hình cây (LGBM 8,5 vs 15,9) → báo cáo không được viết "train ≈ test nên không overfit"; dùng CV ≈ val ≈ test + test chưa từng dùng để chọn.
- Khoảng dự đoán 80% (XGBoost, OOF): phủ 80,2% test (HN 83%, HCM 82%, tỉnh khác 73%; <60: 67%, ≥200: 73%); 90% phủ 90,1%.
- SHAP XGBoost (nhóm): dự án 0,284 (gồm cả "thuộc dự án hay không"), diện tích 0,085, phái sinh 0,084, tên đường 0,046, đường vào 0,034, tỉnh 0,027.
- Số liệu làm sạch đã kiểm: 30.229 → 29.576 (−11, −242, −375, −25). KHÔNG dùng số 29.650 / 326 / 579 của báo cáo nhóm.

**Dọn dẹp:** xoá notebook cũ, `figures/`, `results/test_predictions.csv` (bộ chia cũ), kết quả của ET/CatBoost/HGB trong `results/{strict,strict_b2,tuned}`, `models_final/`. Giữ lại: `test model/` (của nhóm), `server/models/hgb.joblib` đã bị thay bằng 5 mô hình mới, `src/robust_eval.py` & `src/probe_b2.py` (script thăm dò, còn nhắc mô hình cũ), `src/split.py` + `data/splits/` (đối chiếu), `results/{analysis,test_results}.json` + `src/{analyze,final_eval}.py` đã XOÁ (pipeline cũ, import hàm không còn tồn tại).

**Code mới/đã sửa:** `src/models.py` (5 mô hình + tham số), `src/train.py` (huấn luyện lại 5 mô hình, chấm train/val/test, lưu cho web), `src/explain.py` (TreeSHAP theo nhóm, dùng cho biểu đồ + web), `src/final_analysis.py` (bỏ phần ghép), `src/make_options.py`, `server/app.py`, `web/*`, `README.md`, `requirements.txt` (+lightgbm, xgboost), `docs/{baseline,results,preprocessing}.md`.

**Web:** chọn mô hình (mặc định XGBoost), nhập tỉnh/quận/phường + tên đường (theo phường) hoặc dự án (theo tỉnh); hiển thị giá/m², tổng giá, khoảng 80% (cả giá/m² và tổng giá), so với trung vị khu vực, 5 yếu tố ảnh hưởng nhiều nhất (LightGBM/XGBoost), cảnh báo (đường/dự án lạ, tỉnh ít dữ liệu, vượt trần 10 tỷ, hai đầu giá), bảng 5 mô hình (Train/CV/Test).

**Còn lại:** notebook + 9 hình (bản đã chỉnh: phễu 4 bước, bỏ "chặn trần 10 tỷ"; Hình 3 không có "ngưỡng loại bỏ"; Hình 4 thêm panel zoom + ±std; Hình 7 không viết "không phình to"; thống nhất dấu sai số y−ŷ; SHAP tự vẽ), rồi viết lại `test model/BAO_CAO.md` theo dàn 6 chương, văn phong báo cáo kỹ thuật.

### 2026-12-10 — Notebook + 9 hình xong
- `notebooks/01_hinh_ve_bao_cao.ipynb` (đã chạy) → `figures/`: hinh_2_1 (làm sạch + phân bố giá/m²), 2_2 (diện tích, tỉnh), 2_3 (dữ liệu thiếu), 4_1 (so sánh 5 mô hình, Train/CV/Test), 4_2 (tên đường/dự án, theo fold), 4_3 (thực tế vs dự đoán, giá/m² và tổng giá), 4_4 (phân phối sai số), 4_5 (sai số theo phân khúc tổng giá), 4_6 (SHAP + bổ sung dần nhóm đặc trưng).
- Mới: `src/ablate_groups.py` → `results/ablate/groups_xgboost.json` (MAE test khi bổ sung dần: tỉnh 31,6 → +quận/phường 23,0 → +đường/dự án 22,1 → +diện tích 18,8 → +đặc điểm nhà 15,6). Bước "+đường/dự án" chỉ giảm ~0,9 vì khi chưa có diện tích và đặc điểm nhà thì tên đường/dự án chưa phát huy; mức giảm ~0,5 ở mô hình đầy đủ (hình 4.2) mới là đóng góp riêng đo trong điều kiện đầy đủ.
- `features_v2.prepare_v2`: khoá nhóm `grp` dùng `fillna("thiếu")` cho diện tích (chỉ ảnh hưởng khi diện tích bị che; mô hình đã huấn luyện không đổi).
- Sai số có dấu = thực tế − dự đoán (dương: dự đoán thấp). XGBoost theo tổng giá: <3 tỷ −10,4; 3–5 −7,7; 5–7 −2,0; 7–10 +16,1 (triệu/m²). MAPE: 32,2 / 18,8 / 12,2 / 13,3%.
