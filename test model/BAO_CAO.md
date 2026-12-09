# Báo cáo dự đoán giá rao bán nhà tại Việt Nam

Báo cáo đối chiếu bốn mô hình trong `src` với Extra Trees, LightGBM, CatBoost và XGBoost trên cùng **4.437 tin rao**. Extra Trees có MAE thấp nhất (**16,24 triệu đồng/m²**), giảm **0,30 triệu đồng/m²** so với HistGradientBoosting, mô hình dẫn đầu trong `src` theo MAE. LightGBM có RMSE thấp nhất và R² cao nhất.

## 1. Bài toán và đầu vào

Dữ liệu gốc có 30.229 tin rao bán nhà. Mỗi dòng tương ứng với một tin rao, gồm địa chỉ, thông tin căn nhà và giá rao cho cả căn theo tỷ đồng. Biến mục tiêu `gia_m2` được tính bằng `gia_ty × 1000 / dien_tich` và lưu theo triệu đồng/m². Tổng giá dự đoán theo tỷ đồng được tính bằng giá/m² dự đoán nhân với diện tích rồi chia cho 1.000. [Dữ liệu gốc](../original-dataset/vietnam_housing_dataset.csv) · [Mã tiền xử lý](../src/preprocess.py)

Các mô hình hồi quy nhận cùng 13 cột đầu vào. Mô hình trung vị luôn trả về một giá trị cố định, nên dự đoán của nó độc lập với thông tin căn nhà. [Danh sách cột và pipeline](../src/features.py)

| Nhóm | Cột đầu vào | Nội dung |
| --- | --- | --- |
| Vị trí | `tinh`, `quan_huyen`, `phuong_xa` | Tỉnh/thành, quận/huyện và phường/xã |
| Kích thước | `dien_tich`, `mat_tien`, `duong_vao` | Diện tích theo m², mặt tiền và bề rộng đường vào theo m |
| Quy mô nhà | `so_tang`, `so_phong_ngu`, `so_phong_tam` | Số tầng, phòng ngủ và phòng tắm |
| Đặc điểm nhà | `phap_ly`, `noi_that`, `huong_nha` | Tình trạng pháp lý, mức nội thất, hướng nhà |
| Dự án | `la_du_an` | Cờ 0/1, lấy từ tiền tố “Dự án” trong địa chỉ gốc |

Giá rao là nhãn huấn luyện. Địa chỉ nguyên văn, tên đường và hướng ban công nằm ngoài 13 cột dự đoán. Tên đường có nhiều giá trị riêng lẻ, còn hướng ban công thiếu ở nhiều tin. [Pipeline đặc trưng](../src/features.py)

## 2. Làm sạch và chia dữ liệu

| Bước | Xử lý | Số dòng còn lại |
| --- | --- | ---: |
| Dữ liệu gốc | Đọc CSV tin rao | 30.229 |
| Chuẩn hóa | Đổi tên cột, tách cấp địa chỉ, thống nhất cách viết tỉnh/quận/phường, chuẩn hóa pháp lý và nội thất, tính giá/m². Bỏ 11 tin có địa chỉ thiếu cấp hoặc tỉnh không nhận diện được | 30.218 |
| Loại tin trùng gần | So khớp địa chỉ, diện tích, giá, số tầng, số phòng, mặt tiền và đường vào. Giữ bản ghi có nhiều thông tin hơn | 29.976 |
| Lọc ngoại lai | Bỏ tin có giá ngoài 10–400 triệu đồng/m² hoặc diện tích ngoài 10–300 m². Lọc thêm nếu diện tích dưới 4 m²/phòng ngủ, số phòng tắm vượt số phòng ngủ quá 2 hoặc số phòng ngủ vượt `3 × số tầng + 3` | 29.601 |
| Sửa số đo | Đánh dấu thiếu nếu mặt tiền vượt 30 m hoặc vượt một nửa giá trị số của diện tích, hoặc nếu đường vào rộng hơn 40 m. Bỏ các dòng có chiều sâu ước tính dưới 3 m | 29.576 |
| Chia tập | Train 20.702 dòng, validation 4.437 dòng, test 4.437 dòng | 29.576 |

Tập dữ liệu được chia theo tỷ lệ 70/15/15, phân tầng theo tỉnh/thành và giữ các tin có cùng địa chỉ, diện tích và giá trong cùng một tập để giảm nguy cơ rò rỉ giữa các tập. Train dùng để học mô hình và các phép biến đổi phụ thuộc dữ liệu. Validation dùng để chọn cấu hình theo MAE và phân tích đặc trưng. Test dùng để đánh giá cấu hình đã chốt. TP.HCM và Hà Nội chiếm khoảng 74,5% tập test. [Nhật ký tiền xử lý](../data/interim/preprocessing_log.json) · [Mã chia tập](../src/split.py) · [Các tập dữ liệu](../data/splits/)

## 3. Xử lý đặc trưng

- **Địa lý.** Ghép tỉnh với quận để tạo khóa quận, rồi ghép thêm phường để tạo khóa phường. Cách này phân biệt các đơn vị trùng tên ở địa phương khác nhau. Giá trị phân loại bị thiếu được gán nhãn `Không rõ`.
- **Diện tích và giá.** Diện tích đi vào mô hình dưới dạng `log1p(dien_tich)`. Mô hình học trên `log1p(gia_m2)` và dùng `expm1` để đưa kết quả về triệu đồng/m² trước khi tính sai số.
- **Pipeline one-hot.** Bốn mô hình trong `src`, Extra Trees, XGBoost và LightGBM dùng one-hot cho sáu cột phân loại. Nhãn xuất hiện dưới 20 lần trong train được gộp vào nhóm hiếm. Cột số được điền bằng trung vị train và thêm cờ thiếu khi cần. Pipeline tuyến tính còn chuẩn hóa các cột số. [Pipeline src](../src/features.py) · [Pipeline XGBoost](xgboost_model/features.py) · [Pipeline LightGBM](lightgbm_model/features.py) · [Pipeline Extra Trees](extra_trees_model/features.py)
- **Pipeline CatBoost.** CatBoost nhận trực tiếp sáu cột phân loại sau khi tạo khóa địa lý và xử lý giá trị thiếu dạng chuỗi. Các giá trị thiếu dạng số được giữ để CatBoost tự xử lý. [Pipeline CatBoost](catboost_model/features.py)

## 4. Thuật toán

| Nguồn | Mô hình | Cách dự đoán |
| --- | --- | --- |
| `src` | Trung vị | Trả về một mức giá cố định học từ trung vị của tập train. Dùng làm mốc tham chiếu. |
| `src` | Ridge Regression | Hồi quy tuyến tính với phạt L2 lên hệ số. Các đặc trưng đóng góp tuyến tính vào dự đoán trên thang log. |
| `src` | Random Forest | Huấn luyện nhiều cây trên các mẫu lấy lại có hoàn lại và xét tập con đặc trưng tại mỗi điểm chia. Lấy trung bình dự đoán của các cây. |
| `src` | HistGradientBoosting | Huấn luyện cây tuần tự để giảm sai số. Gom giá trị đặc trưng vào các khoảng trước khi tìm điểm chia. |
| `test model` | Extra Trees | Lấy trung bình nhiều cây. Mỗi cây xét các ngưỡng chia được chọn ngẫu nhiên để tăng khác biệt giữa các cây. |
| `test model` | XGBoost | Tăng cường cây tuần tự, có điều chuẩn. Cấu hình thử nghiệm dùng phương pháp histogram để tìm điểm chia. |
| `test model` | LightGBM | Tăng cường cây dựa trên histogram và ưu tiên tách lá đem lại mức giảm hàm mất mát lớn nhất. |
| `test model` | CatBoost | Tăng cường cây với cơ chế mã hóa đặc trưng phân loại dựa trên thống kê có thứ tự. Trong thử nghiệm này, mô hình nhận trực tiếp các cột phân loại. |

Mỗi mô hình thử nghiệm có ba cấu hình. Quy trình huấn luyện trên train và giữ cấu hình cho MAE validation thấp nhất. Với các mô hình trong `src`, lưới đã lưu gồm một cấu hình trung vị, sáu cấu hình Ridge, chín cấu hình Random Forest và 20 cấu hình HistGradientBoosting. Ridge chọn `alpha=0.3`. Random Forest chọn `n_estimators=300`, `min_samples_leaf=1` và `max_features=0.6`. HistGradientBoosting dùng 500 vòng với `learning_rate=0.1`, `max_leaf_nodes=63` và `l2_regularization=1.0`. [Cấu hình trong src](../src/models.py) · [Thông số và điểm validation của src](../server/models/metrics.json)

## 5. So sánh trên cùng tập test

Bảng dùng điểm đã lưu của bốn mô hình `src` và điểm chấm lại từ bốn file `model.joblib` trong `test model`. Các file đầy đủ đặc trưng của `test model` được huấn luyện từ lượt trước khi tách mã nguồn. Sau khi tách, quy trình huấn luyện mới được kiểm tra bằng các lượt rút gọn, còn 12 lượt bỏ nhóm đặc trưng ở mục 6 được huấn luyện lại trên tập train đầy đủ.

| Mô hình | Nguồn | MAE validation | MAE test | RMSE test | MAPE test | R² test | MAE tổng giá (tỷ đồng) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Extra Trees** | `test model` | **15,93** | **16,24** | 24,40 | **16,99%** | 0,809 | **0,888** |
| **LightGBM** | `test model` | 15,96 | 16,34 | **23,62** | 17,30% | **0,821** | 0,901 |
| HistGradientBoosting | `src` | 16,11 | 16,54 | 23,78 | 17,36% | 0,819 | 0,912 |
| Random Forest | `src` | 16,24 | 16,66 | 24,58 | 17,85% | 0,806 | 0,922 |
| CatBoost | `test model` | 16,02 | 16,72 | 24,01 | 17,46% | 0,815 | 0,920 |
| XGBoost | `test model` | 16,06 | 16,72 | 24,03 | 17,65% | 0,815 | 0,921 |
| Ridge Regression | `src` | 18,41 | 18,94 | 26,82 | 20,00% | 0,769 | 1,053 |
| Trung vị | `src` | 43,78 | 45,12 | 56,14 | 66,03% | −0,011 | 3,009 |

MAE là mức sai lệch tuyệt đối trung bình. RMSE nhấn mạnh các sai lệch lớn hơn. Hai chỉ số tính theo triệu đồng/m², ngoại trừ cột MAE tổng giá. MAPE là trung bình của sai số tuyệt đối theo phần trăm. R² đo mức độ mô hình giải thích biến động giá trong tập test. MAE tổng giá của mô hình trung vị được tính bằng cách lấy dự đoán giá/m² cố định nhân với diện tích từng căn, giống cách quy đổi của các mô hình còn lại. [Kết quả test trong src](../results/test_results.json) · [Đánh giá theo tổng giá](../results/audit/audit_results.json)

- **Extra Trees** giảm MAE **1,8%** so với HistGradientBoosting và có sai số tổng giá trung bình thấp nhất, khoảng **888 triệu đồng/căn**. File mô hình khoảng **144,5 MB**.
- **LightGBM** giảm MAE **0,20 triệu đồng/m² (1,2%)** so với HistGradientBoosting. File mô hình khoảng **4,1 MB**.
- **CatBoost và XGBoost** có MAE cao hơn HistGradientBoosting khoảng **0,17 triệu đồng/m²** trong các cấu hình đã thử. **Ridge** cải thiện nhiều so với mốc trung vị, còn các mô hình cây tiếp tục giảm sai số so với Ridge.
- Khoảng tin cậy bootstrap 95% cho MAE của Extra Trees là **15,75–16,83**, LightGBM là **15,85–16,84** và HistGradientBoosting là **16,06–17,07 triệu đồng/m²**. Đây là các khoảng riêng cho từng mô hình. Chênh lệch MAE chưa được kiểm định ghép cặp. [Extra Trees](extra_trees_model/test_results.json) · [LightGBM](lightgbm_model/test_results.json) · [HistGradientBoosting](../results/test_results.json)

### MAE test theo khu vực (triệu đồng/m²)

| Mô hình | TP.HCM (1.748 tin) | Hà Nội (1.556 tin) | Tỉnh/thành khác (1.133 tin) |
| --- | ---: | ---: | ---: |
| Extra Trees | 15,03 | 21,22 | 11,28 |
| LightGBM | 15,22 | 21,36 | 11,18 |
| CatBoost | 15,28 | 22,13 | 11,49 |
| XGBoost | 15,34 | 22,02 | 11,57 |
| HistGradientBoosting | 15,36 | 21,65 | 11,36 |
| Random Forest | 15,62 | 21,39 | 11,79 |
| Ridge Regression | 17,29 | 24,53 | 13,81 |
| Trung vị | 32,13 | 55,41 | 51,04 |

Trong sáu mô hình dựa trên cây, MAE ở Hà Nội đều cao hơn TP.HCM và nhóm tỉnh/thành khác. Extra Trees có MAE thấp nhất tại TP.HCM và Hà Nội. LightGBM có MAE thấp nhất ở nhóm tỉnh/thành khác.

## 6. Đặc trưng quan trọng trên validation

Hoán vị giá trị một cột giữa các tin rồi đo MAE tăng bao nhiêu. Điểm càng cao cho thấy mô hình đang dựa nhiều hơn vào cột đó trong dữ liệu validation.

| Mô hình | Đặc trưng thứ nhất | Thứ hai | Thứ ba |
| --- | --- | --- | --- |
| HistGradientBoosting | Quận/huyện | Tỉnh/thành | Diện tích |
| Extra Trees | Quận/huyện | Tỉnh/thành | Diện tích |
| LightGBM | Quận/huyện | Tỉnh/thành | Diện tích |
| CatBoost | Quận/huyện | Tỉnh/thành | Diện tích |
| XGBoost | Diện tích | Quận/huyện | Tỉnh/thành |

Vị trí và diện tích nằm trong ba đặc trưng hàng đầu ở cả năm mô hình được phân tích. Mức độ quan trọng này phản ánh cách mô hình dự đoán trên dữ liệu hiện có. Dữ liệu là giá rao bán và đánh giá dựa trên cách chia theo nhóm tin, nên kết quả chủ yếu phản ánh hiệu năng trên tập tin rao có phân bố tương tự. [Phân tích của src](../results/analysis.json)

### Huấn luyện lại khi bỏ nhóm đặc trưng

Mỗi mô hình thử nghiệm giữ bộ tham số đã chọn và huấn luyện lại ba lần, mỗi lần bỏ một nhóm thông tin ở cả train và validation. Cột **Đủ đặc trưng** lấy điểm validation của mô hình đầy đủ đã lưu. Các cột còn lại lấy điểm validation sau khi huấn luyện lại. Bảng ghi MAE theo triệu đồng/m². Lượt bỏ quận/huyện và phường/xã vẫn giữ tỉnh/thành. Lượt bỏ chi tiết nhà vẫn giữ vị trí và diện tích. Hàng HistGradientBoosting lấy từ phân tích tương ứng đã lưu trong `src`.

| Mô hình | Đủ đặc trưng | Bỏ phường/xã | Bỏ quận/huyện và phường/xã | Bỏ chi tiết căn nhà |
| --- | ---: | ---: | ---: | ---: |
| HistGradientBoosting (`src`) | 16,11 | 17,58 | 22,27 | 19,61 |
| Extra Trees | 15,93 | 17,69 | 23,70 | 20,51 |
| LightGBM | 15,96 | 17,50 | 22,39 | 19,74 |
| CatBoost | 16,02 | 17,51 | 21,90 | 19,53 |
| XGBoost | 16,06 | 17,24 | 22,00 | 19,49 |

Bỏ cả quận/huyện và phường/xã làm MAE tăng nhiều nhất trong ba phép thử ở cả năm mô hình. Với Extra Trees, MAE tăng từ **15,93** lên **23,70 triệu đồng/m²**. [Phân tích của src](../results/analysis.json) · [Extra Trees](extra_trees_model/analysis.json) · [LightGBM](lightgbm_model/analysis.json) · [CatBoost](catboost_model/analysis.json) · [XGBoost](xgboost_model/analysis.json)

## 7. Cấu hình và tệp mô hình thử nghiệm

| Mô hình | Tham số được chọn trên validation | Tệp |
| --- | --- | --- |
| Extra Trees | `n_estimators=180`, `min_samples_leaf=1`, `max_features=0.65` | [model.joblib](extra_trees_model/model.joblib) |
| LightGBM | `num_leaves=127`, `min_child_samples=10`, `n_estimators=1000`, `learning_rate=0.05` | [model.joblib](lightgbm_model/model.joblib) |
| CatBoost | `depth=10`, `iterations=1100`, `learning_rate=0.05` | [model.joblib](catboost_model/model.joblib) |
| XGBoost | `max_depth=9`, `n_estimators=900`, `learning_rate=0.05` | [model.joblib](xgboost_model/model.joblib) |

| Mô hình | Cấu hình và validation | Đánh giá test | Phân tích đặc trưng |
| --- | --- | --- | --- |
| Extra Trees | [metrics.json](extra_trees_model/metrics.json) | [test_results.json](extra_trees_model/test_results.json) | [analysis.json](extra_trees_model/analysis.json) |
| LightGBM | [metrics.json](lightgbm_model/metrics.json) | [test_results.json](lightgbm_model/test_results.json) | [analysis.json](lightgbm_model/analysis.json) |
| CatBoost | [metrics.json](catboost_model/metrics.json) | [test_results.json](catboost_model/test_results.json) | [analysis.json](catboost_model/analysis.json) |
| XGBoost | [metrics.json](xgboost_model/metrics.json) | [test_results.json](xgboost_model/test_results.json) | [analysis.json](xgboost_model/analysis.json) |

Kết quả test theo mô hình có khoảng tin cậy bootstrap cho MAE và R², sai số theo khu vực, diện tích và khoảng giá, cùng các dự đoán lệch nhiều nhất. Ngoài phép đo hoán vị trên validation, mỗi mô hình được huấn luyện lại với cấu hình đã chọn sau khi bỏ từng nhóm đặc trưng. Mức thay đổi MAE được tính so với mô hình đủ đặc trưng.

## 8. Tổ chức mã nguồn và chạy lại

Chạy từ thư mục gốc của dự án bằng Python 3.14. Lượt thử nghiệm này dùng scikit-learn 1.8.0, pandas 3.0.3, NumPy 2.4.6, SciPy 1.17.1 và joblib 1.5.3.

```powershell
python -m pip install scikit-learn==1.8.0 pandas==3.0.3 numpy==2.4.6 scipy==1.17.1 joblib==1.5.3 xgboost==3.4.1 lightgbm==4.7.0 catboost==1.2.10
```

Mỗi thư mục mô hình có cùng cách tổ chức. Các lệnh đọc CSV từ `data/splits/` và ghi kết quả vào thư mục của mô hình đang chạy.

| File | Vai trò |
| --- | --- |
| `data.py` | Đọc train, validation hoặc test từ CSV đã chia |
| `features.py` | Tạo khóa địa lý, biến đổi diện tích và xử lý dữ liệu thiếu theo pipeline của mô hình |
| `models.py` | Định nghĩa ba cấu hình huấn luyện |
| `train.py` | Huấn luyện trên train, chọn theo MAE validation và lưu `model.joblib`, `metrics.json` |
| `evaluate.py` | Tính chỉ số sai số, khoảng tin cậy bootstrap và các thống kê theo nhóm |
| `analyze.py` | Đo độ quan trọng bằng hoán vị, huấn luyện lại khi bỏ nhóm đặc trưng và lưu `analysis.json` |
| `final_eval.py` | Nạp mô hình đã chọn, chấm trên test và lưu `test_results.json` |

Ví dụ chạy toàn bộ quy trình cho XGBoost từ thư mục gốc.

```powershell
python "test model/xgboost_model/train.py"
python "test model/xgboost_model/analyze.py"
python "test model/xgboost_model/final_eval.py"
```

Dùng `catboost_model`, `extra_trees_model` hoặc `lightgbm_model` trong các lệnh trên để chạy mô hình khác. Bốn quy trình dùng cùng [các CSV đã chia](../data/splits/). Các file mô hình đã lưu từ trước vẫn nạp được qua pipeline cũ của `src`. Các lượt huấn luyện mới lưu pipeline từ `features.py` của thư mục mô hình tương ứng. Điểm đối chiếu lấy từ [kết quả test](../results/test_results.json), [kết quả validation](../server/models/metrics.json) và [đánh giá tổng giá](../results/audit/audit_results.json) của dự án.
