# Xây dựng mô hình Machine Learning dự đoán giá nhà tại Việt Nam

[ĐIỀN: tên học phần · giảng viên hướng dẫn · nhóm thực hiện · thành viên · thời gian]

---

## CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI

### 1.1. Lý do chọn đề tài

Thị trường bất động sản tại Việt Nam có sự khác biệt lớn về loại hình nhà ở và mức giá giữa các khu vực. Giá của một căn nhà không chỉ phụ thuộc vào diện tích mà còn chịu ảnh hưởng của vị trí, tuyến đường, dự án, quy mô công trình và tình trạng pháp lý. Việc định giá thủ công khó xem xét đồng thời tất cả các yếu tố này, nên kết quả thường thiếu nhất quán giữa những người định giá khác nhau.

Học máy (Machine Learning) cho phép học mối quan hệ giữa đặc điểm căn nhà và giá rao bán từ một tập dữ liệu lớn, từ đó đưa ra ước tính nhất quán và có thể kiểm chứng bằng số liệu. Đề tài này xây dựng và so sánh một số mô hình hồi quy (Regression) cho bài toán dự đoán giá nhà dựa trên các tin rao bán tại Việt Nam.

### 1.2. Mục tiêu nghiên cứu

Đề tài hướng đến bốn mục tiêu. Thứ nhất, thu thập, khảo sát và làm sạch một bộ dữ liệu tin rao bán nhà. Thứ hai, phân tích các yếu tố ảnh hưởng đến giá và xây dựng đặc trưng phù hợp, đặc biệt là thông tin tên đường và tên dự án. Thứ ba, xây dựng năm mô hình hồi quy ở các mức độ phức tạp khác nhau và so sánh chúng bằng một quy trình đánh giá thống nhất, có kiểm soát rò rỉ dữ liệu. Cuối cùng, tích hợp mô hình tốt nhất vào một ứng dụng web đơn giản để minh họa khả năng sử dụng thực tế.

### 1.3. Đối tượng và phạm vi nghiên cứu

Đối tượng nghiên cứu là các tin rao bán nhà ở tại Việt Nam, tập trung vào Hà Nội, Thành phố Hồ Chí Minh và một số tỉnh/thành khác. Bài toán được đặt ra dưới dạng hồi quy, trong đó biến cần dự đoán là giá trên mỗi mét vuông (triệu đồng/m²); tổng giá căn nhà được suy ra bằng cách nhân với diện tích.

Dữ liệu sau tiền xử lý gồm 29.576 tin rao thuộc 58 tỉnh/thành. Giá trong dữ liệu là giá rao bán, không phải giá giao dịch. Ngoài ra, giá các căn nhà gần như không vượt quá 10 tỷ đồng, nên kết quả nghiên cứu chỉ có giá trị trong phạm vi giá này.

### 1.4. Phương pháp nghiên cứu

Nghiên cứu được thực hiện theo trình tự: thu thập dữ liệu; khảo sát và tiền xử lý; xây dựng và mã hóa đặc trưng (Feature Engineering); chia dữ liệu theo nhóm để tránh rò rỉ; huấn luyện và tối ưu siêu tham số (Hyperparameter Tuning) cho từng mô hình; đánh giá bằng kiểm định chéo (Cross-validation), tập kiểm tra độc lập và kiểm định thống kê giữa các mô hình. Mô hình cuối cùng được đưa vào ứng dụng web để minh họa.

---

## CHƯƠNG 2. DỮ LIỆU VÀ TIỀN XỬ LÝ

### 2.1. Thu thập và lựa chọn nguồn dữ liệu

Ban đầu, nghiên cứu sử dụng một bộ dữ liệu tin rao bán nhà chỉ gồm khu vực Hà Nội ([ĐIỀN: liên kết nguồn dữ liệu cũ]). Quá trình khảo sát cho thấy nguồn này có chất lượng thấp: nhiều tin bị lặp hoặc thiếu trường, dữ liệu không được chuẩn hóa, và sau khi làm sạch vẫn còn nhiều tin trùng không rõ nguồn gốc cùng nhiều mức giá vô lý. Do đó, nghiên cứu chuyển sang một bộ dữ liệu khác được thu thập từ trang batdongsan ([ĐIỀN: liên kết nguồn dữ liệu mới]).

Việc thay đổi nguồn dữ liệu không làm thay đổi chủ đề của đề tài, nhưng mở rộng phạm vi từ Hà Nội sang nhiều tỉnh/thành, trong đó Hà Nội và Thành phố Hồ Chí Minh chiếm khoảng 74,5% số bản ghi.

### 2.2. Mô tả bộ dữ liệu ban đầu

Bộ dữ liệu gốc gồm 30.229 tin rao, mỗi tin có 12 thuộc tính (Bảng 2.1). Giá được ghi theo tỷ đồng cho cả căn, không phải giá trên mỗi mét vuông.

**Bảng 2.1.** Các thuộc tính của bộ dữ liệu gốc.

| Thuộc tính gốc | Ý nghĩa | Kiểu |
| --- | --- | --- |
| Address | Địa chỉ dạng chuỗi tự do (đường/dự án, phường/xã, quận/huyện, tỉnh/thành) | Phân loại |
| Area | Diện tích (m²) | Số |
| Frontage | Chiều rộng mặt tiền (m) | Số |
| Access Road | Bề rộng đường vào (m) | Số |
| House direction | Hướng nhà | Phân loại |
| Balcony direction | Hướng ban công | Phân loại |
| Floors | Số tầng | Số |
| Bedrooms | Số phòng ngủ | Số |
| Bathrooms | Số phòng tắm | Số |
| Legal status | Tình trạng pháp lý | Phân loại |
| Furniture state | Mức nội thất | Phân loại |
| Price | Giá rao bán cả căn (tỷ đồng) | Số |

### 2.3. Tiền xử lý và làm sạch dữ liệu

Quá trình tiền xử lý gồm bốn bước tuần tự; kết quả của mỗi bước được lưu riêng để có thể kiểm tra lại (Bảng 2.2).

**Bảng 2.2.** Các bước tiền xử lý và số bản ghi còn lại.

| Bước | Nội dung xử lý | Số bản ghi bị loại | Số bản ghi còn lại |
| --- | --- | ---: | ---: |
| Dữ liệu gốc | | | 30.229 |
| 1. Chuẩn hóa | Tách địa chỉ thành tỉnh/thành, quận/huyện, phường/xã, đường; sửa tên tỉnh viết sai; hợp nhất các cách viết khác nhau của cùng một quận/phường; tính giá/m². Loại bản ghi không xác định được tỉnh hoặc quận | 11 | 30.218 |
| 2. Loại bản ghi trùng | So khớp địa chỉ, diện tích, giá, số tầng, số phòng, mặt tiền, đường vào; giữ bản ghi đầy đủ thông tin nhất | 242 | 29.976 |
| 3. Loại ngoại lai | Loại bản ghi có giá/m² ngoài 10–400 triệu đồng, diện tích ngoài 10–300 m², dưới 4 m² mỗi phòng ngủ, số phòng tắm vượt số phòng ngủ quá 2, hoặc số phòng ngủ vượt 3 × số tầng + 3 | 375 | 29.601 |
| 4. Sửa số đo bất thường | Chuyển mặt tiền (lớn hơn 30 m hoặc lớn hơn một nửa diện tích) và đường vào (lớn hơn 40 m) bất hợp lý thành giá trị thiếu; loại bản ghi có chiều sâu ước tính dưới 3 m | 25 | 29.576 |

Ở bước loại bản ghi trùng, hai tin chỉ được xem là trùng khi giống nhau đồng thời ở tất cả các trường đã nêu. Các tin chỉ trùng địa chỉ, diện tích và giá vẫn được giữ lại, vì đó có thể là các căn khác nhau trong cùng một dự án. Ở bước loại ngoại lai, điều kiện về giá/m² loại 175 bản ghi, điều kiện về diện tích loại 144 bản ghi, phần còn lại bị loại do số phòng không hợp lý so với diện tích hoặc số tầng. Bước 4 ưu tiên chuyển các số đo sai thành giá trị thiếu thay vì xóa cả bản ghi, nhằm giữ lại thông tin hợp lệ ở các cột khác.

![Hình 2.1](../figures/hinh_2_1_lam_sach_va_phan_bo_gia.png)

*Hình 2.1. Số bản ghi bị loại ở từng bước làm sạch và phân bố giá/m² trước và sau làm sạch.*

Tổng cộng 653 bản ghi (2,2%) bị loại. Hình 2.1 cho thấy việc làm sạch chủ yếu cắt bỏ phần đuôi bất thường của phân bố: độ lệch (skewness) của giá/m² giảm từ 2,14 xuống 0,57 và giá trị lớn nhất giảm từ 1.897 xuống 400 triệu đồng/m², trong khi trung bình và trung vị gần như không đổi (từ 107,9 và 102,3 thành 108,7 và 103,2 triệu đồng/m²). Như vậy, quá trình làm sạch loại bỏ các quan sát bất thường mà không làm thay đổi đáng kể đặc điểm chung của dữ liệu.

### 2.4. Phân tích đặc điểm dữ liệu sau tiền xử lý

**Bảng 2.3.** Thống kê mô tả các thuộc tính số (n = 29.576).

| Thuộc tính | Trung bình | Trung vị | Độ lệch chuẩn | Nhỏ nhất | Lớn nhất |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diện tích (m²) | 65,6 | 56,0 | 37,3 | 10,0 | 300,0 |
| Mặt tiền (m) | 4,9 | 4,5 | 1,9 | 1,0 | 30,0 |
| Đường vào (m) | 7,4 | 5,5 | 5,8 | 1,0 | 40,0 |
| Số tầng | 3,4 | 3,0 | 1,3 | 1,0 | 10,0 |
| Số phòng ngủ | 3,5 | 3,0 | 1,3 | 1,0 | 9,0 |
| Số phòng tắm | 3,4 | 3,0 | 1,4 | 1,0 | 9,0 |
| Giá cả căn (tỷ đồng) | 5,89 | 5,90 | 2,20 | 1,0 | 11,5 |
| Giá/m² (triệu đồng) | 108,7 | 103,2 | 54,9 | 10,0 | 400,0 |

Bảng 2.3 cho thấy hai đặc điểm quan trọng. Thứ nhất, giá cả căn gần như không vượt 10 tỷ đồng (chỉ 9 tin vượt mức này, lớn nhất 11,5 tỷ đồng), nên dữ liệu không đại diện cho phân khúc giá cao. Thứ hai, phân bố địa lý rất lệch: Thành phố Hồ Chí Minh có 11.654 tin, Hà Nội có 10.370 tin, trong khi 43 trong 58 tỉnh/thành có dưới 100 tin.

![Hình 2.2](../figures/hinh_2_2_dien_tich_va_tinh.png)

*Hình 2.2. Quan hệ giữa diện tích và giá/m² (trái) và phân bố giá/m² theo tỉnh/thành (phải).*

Theo Hình 2.2, giá/m² có xu hướng giảm khi diện tích tăng (hệ số tương quan hạng Spearman bằng −0,69). Giá/m² cũng khác biệt rõ giữa các địa phương: trung vị ở Hà Nội cao hơn Thành phố Hồ Chí Minh, và cả hai cao hơn đáng kể so với các tỉnh còn lại. Điều này cho thấy diện tích và vị trí là hai nhóm thông tin cần được mô hình khai thác tốt.

![Hình 2.3](../figures/hinh_2_3_du_lieu_thieu.png)

*Hình 2.3. Tỷ lệ giá trị thiếu của các thuộc tính sau làm sạch.*

Tỷ lệ giá trị thiếu khác nhau đáng kể giữa các thuộc tính (Hình 2.3): hướng ban công thiếu 82,7%, hướng nhà 70,5%, nội thất 46,5%, đường vào 44,6% và mặt tiền 39,0%. Cách xử lý các giá trị thiếu này được trình bày ở mục 2.6.

### 2.5. Xây dựng biến mục tiêu và các đặc trưng

**Biến mục tiêu.** Nghiên cứu dự đoán giá trên mỗi mét vuông thay vì tổng giá:

$$ gia\_m2 = \frac{Price \times 1000}{Area} $$

trong đó Price là giá cả căn (tỷ đồng), Area là diện tích (m²) và gia_m2 có đơn vị triệu đồng/m². Cách đặt bài toán này giảm sự phụ thuộc trực tiếp của biến mục tiêu vào diện tích, giúp so sánh các căn nhà có quy mô khác nhau. Do giá/m² lệch về phía giá trị lớn, mô hình được huấn luyện trên log(1 + gia_m2), sau đó kết quả được đổi ngược về triệu đồng/m².

**Đặc trưng đầu vào.** Bên cạnh các thuộc tính có sẵn, tên đường và tên dự án được tách ra từ địa chỉ để mô tả vị trí chi tiết hơn mức phường/xã. Ngoài ra, một số đặc trưng phái sinh được tính từ các thuộc tính số nhằm mô tả hình dạng và cách bố trí của căn nhà (Bảng 2.4).

**Bảng 2.4.** Các nhóm đặc trưng đầu vào.

| Nhóm | Đặc trưng |
| --- | --- |
| Vị trí hành chính | Tỉnh/thành, quận/huyện, phường/xã |
| Vị trí chi tiết | Tên đường, tên dự án |
| Kích thước | Diện tích, mặt tiền, đường vào |
| Quy mô nhà | Số tầng, số phòng ngủ, số phòng tắm |
| Đặc điểm nhà | Pháp lý, nội thất, hướng nhà, thuộc dự án hay không |
| Đặc trưng phái sinh | Chiều sâu ước tính (diện tích/mặt tiền), diện tích mỗi tầng, số phòng ngủ mỗi tầng, tỷ lệ phòng tắm/phòng ngủ, tỷ lệ mặt tiền/đường vào |

Hướng ban công bị thiếu tới 82,7% nên không được đưa vào mô hình.

### 2.6. Mã hóa và xử lý đặc trưng

**Giá trị thiếu.** Các thuộc tính số bị thiếu được điền bằng trung vị của tập huấn luyện, kèm một cột đánh dấu ô vốn bị thiếu để mô hình có thể học được ý nghĩa của việc thiếu thông tin. Các thuộc tính phân loại bị thiếu được gán nhãn "Không rõ". Diện tích được biến đổi qua log(1 + diện tích) để giảm độ lệch.

**Vị trí hành chính và đặc điểm nhà.** Các thuộc tính phân loại có ít giá trị được mã hóa one-hot. Do tên quận và tên phường có thể trùng nhau giữa các tỉnh, mỗi giá trị được ghép với tên đơn vị cấp trên trước khi mã hóa. Các giá trị xuất hiện dưới 20 lần được gộp vào một nhóm "hiếm" để tránh tạo ra quá nhiều cột ít thông tin.

**Tên đường và tên dự án.** Hai thuộc tính này có số giá trị rất lớn nên không phù hợp với mã hóa one-hot. Nghiên cứu sử dụng mã hóa mục tiêu (Target Encoding) [6] có làm mịn, theo cấu trúc phân cấp tỉnh → quận → phường → đường và phường → dự án. Với mỗi cấp $k$, giá trị mã hóa được tính như sau:

$$ enc_k = \frac{n_k \cdot \bar{y}_k + m \cdot enc_{k-1}}{n_k + m} $$

trong đó $n_k$ là số tin của nhóm ở cấp $k$ trong tập huấn luyện, $\bar{y}_k$ là trung bình log(1 + gia_m2) của nhóm đó, $enc_{k-1}$ là giá trị mã hóa của cấp cha và $m = 1$ là hệ số làm mịn. Với nhóm có ít tin, giá trị mã hóa được kéo gần về giá trị của cấp cha; nhóm chưa từng xuất hiện ($n_k = 0$) nhận đúng giá trị của cấp cha. Nhờ vậy, một tên đường hoặc dự án mới vẫn nhận được ước lượng hợp lý theo phường hoặc quận.

Do mã hóa mục tiêu sử dụng chính giá nhà, cách làm này dễ gây rò rỉ dữ liệu. Để hạn chế vấn đề này, giá trị mã hóa trên tập huấn luyện được tính theo phương pháp out-of-fold, chia fold theo nhóm (địa chỉ, diện tích), nên một tin không bao giờ được mã hóa bằng giá của chính nó hoặc của tin cùng nhóm. Tập validation và tập kiểm tra sử dụng bảng mã hóa học trên toàn bộ tập huấn luyện. Sau khi mã hóa, mỗi bản ghi có 485 cột đặc trưng đầu vào.

### 2.7. Phân chia tập dữ liệu

Dữ liệu được chia theo tỷ lệ 70/15/15 thành tập huấn luyện (train), tập validation (val) và tập kiểm tra (test) (Bảng 2.5). Tập train dùng để học mô hình, tập val dùng để chọn siêu tham số, còn tập test chỉ được dùng để đánh giá sau khi đã chốt cấu hình.

**Bảng 2.5.** Kích thước các tập dữ liệu.

| Tập | Số bản ghi | Trung vị giá/m² (triệu đồng) |
| --- | ---: | ---: |
| Train | 20.690 | 103,1 |
| Validation | 4.441 | 102,2 |
| Test | 4.445 | 104,7 |

Phép chia được thực hiện bằng `StratifiedGroupKFold` (20 phần, hạt giống 42) với hai ràng buộc. Thứ nhất, các tin có cùng địa chỉ và cùng diện tích luôn nằm trong cùng một tập, vì đây thường là tin đăng lại hoặc các căn gần như giống nhau trong một dự án; nếu bị tách sang các tập khác nhau, kết quả đánh giá sẽ cao hơn thực tế. Sau khi chia, không có cặp (địa chỉ, diện tích) nào xuất hiện đồng thời ở tập train và tập val hoặc tập test. Thứ hai, phép chia được phân tầng theo tỉnh/thành để tỷ lệ các tỉnh lớn tương đương nhau giữa ba tập (ở tập test, Hồ Chí Minh chiếm 39,3% và Hà Nội 35,0%). Kiểm định chéo 5 fold trên tập train và val gộp lại cũng tuân theo cùng quy tắc nhóm, và các fold được dùng chung cho mọi mô hình.

---

## CHƯƠNG 3. XÂY DỰNG MÔ HÌNH

### 3.1. Thiết kế thực nghiệm và tối ưu siêu tham số

Năm mô hình được lựa chọn để so sánh ở các mức độ phức tạp tăng dần: Median Baseline làm mốc tham chiếu, Ridge Regression đại diện cho mô hình tuyến tính, Random Forest đại diện cho nhóm tập hợp cây, LightGBM và XGBoost đại diện cho nhóm tăng cường cây (Gradient Boosting). Cả năm mô hình dùng chung một tập đặc trưng (mục 2.5 và 2.6) và cùng học trên log(1 + gia_m2).

Quy trình thực nghiệm được áp dụng thống nhất cho mọi mô hình. Siêu tham số được dò bằng tìm kiếm ngẫu nhiên (Random Search) trên không gian ở Bảng 3.1, với cùng hạt giống ngẫu nhiên và 10 cấu hình cho mỗi mô hình. Cấu hình được chọn theo MAE trên tập val; tập test không tham gia vào quá trình lựa chọn. Sau đó, mô hình được huấn luyện lại với cấu hình đã chọn và được đánh giá trên cả ba tập, đồng thời được kiểm tra thêm bằng kiểm định chéo 5 fold.

Môi trường thực nghiệm gồm Python 3.14 với pandas 3.1.1, NumPy 2.5.4, scikit-learn 1.9.0 [11], LightGBM 4.7.0 và XGBoost 3.4.1 [ĐIỀN: cấu hình máy tính nếu cần].

**Bảng 3.1.** Không gian tìm kiếm và cấu hình được chọn của các mô hình.

| Mô hình | Không gian tìm kiếm | Cấu hình được chọn |
| --- | --- | --- |
| Median Baseline | – | – |
| Ridge | `alpha` ∈ {0,3; 1; 3; 10; 30; 100; 300} | `alpha` = 0,3 |
| Random Forest | `n_estimators` = 300; `min_samples_leaf` ∈ {1, 2, 3, 5}; `max_features` ∈ {0,4; 0,6; 0,8; 1,0} | `min_samples_leaf` = 1, `max_features` = 0,6 |
| LightGBM | `num_leaves` ∈ {31, 63, 127, 255, 511}; `min_child_samples` ∈ {5, 10, 20, 40}; `learning_rate` ∈ {0,02; 0,03; 0,05}; `subsample` ∈ {0,7; 0,85; 1,0}; `colsample_bytree` ∈ {0,5; 0,7; 1,0}; `reg_lambda` ∈ {0, 1, 5, 20} | `num_leaves` = 127, `min_child_samples` = 10, 1.000 vòng, `learning_rate` = 0,05, `subsample` = 1,0, `colsample_bytree` = 1,0, `reg_lambda` = 0 |
| XGBoost | `max_depth` ∈ {6, 8, 10, 12}; `n_estimators` ∈ {600, 900, 1.400}; `learning_rate` ∈ {0,03; 0,05}; `subsample` ∈ {0,7; 0,85; 1,0}; `colsample_bytree` ∈ {0,5; 0,7; 1,0}; `min_child_weight` ∈ {1, 3, 5}; `reg_lambda` ∈ {1, 5} | `max_depth` = 10, 1.400 cây, `learning_rate` = 0,03, `subsample` = 0,7, `colsample_bytree` = 1,0, `min_child_weight` = 1, `reg_lambda` = 1 |

### 3.2. Median Baseline

Median Baseline luôn dự đoán giá/m² bằng trung vị của tập train (khoảng 103 triệu đồng/m²), không phụ thuộc vào thông tin của căn nhà. Mô hình này không có tham số cần dò và không học được gì từ đặc trưng. Vai trò của nó là cung cấp mốc sai số tối thiểu mà các mô hình khác cần vượt qua, qua đó cho biết các mô hình đó có thực sự học được cấu trúc của dữ liệu hay không.

### 3.3. Ridge Regression

Ridge Regression [1] là hồi quy tuyến tính có thêm thành phần phạt L2 lên độ lớn của các hệ số, nhằm hạn chế quá khớp khi các đặc trưng tương quan với nhau. Mô hình tìm vector hệ số $\beta$ thỏa mãn:

$$ \min_{\beta}\ \sum_{i=1}^{n}\left(y_i - x_i^{\top}\beta\right)^2 + \alpha \lVert \beta \rVert_2^2 $$

trong đó $x_i$ là vector đặc trưng, $y_i$ là giá trị mục tiêu của bản ghi thứ $i$, và $\alpha$ điều chỉnh mức độ phạt. Các đặc trưng số được chuẩn hóa (StandardScaler) trước khi huấn luyện để mức phạt tác động đồng đều lên các hệ số; giá trị được chọn là $\alpha = 0{,}3$.

Ridge huấn luyện nhanh, ổn định và có hệ số dễ diễn giải. Tuy nhiên, mô hình chỉ biểu diễn được quan hệ tuyến tính trên thang log và không tự nắm bắt được tương tác giữa các đặc trưng, chẳng hạn ảnh hưởng của diện tích khác nhau giữa các khu vực.

### 3.4. Random Forest

Random Forest [2] xây dựng nhiều cây quyết định độc lập, mỗi cây được huấn luyện trên một mẫu bootstrap của tập train và chỉ xét một tập con ngẫu nhiên của các đặc trưng tại mỗi điểm chia. Dự đoán cuối cùng là trung bình dự đoán của các cây. Việc kết hợp nhiều cây giúp giảm phương sai so với một cây đơn lẻ, đồng thời cho phép biểu diễn quan hệ phi tuyến và tương tác giữa các đặc trưng.

Mô hình sử dụng 300 cây; `min_samples_leaf` = 1 cho phép cây phát triển sâu, và `max_features` = 0,6 nghĩa là mỗi điểm chia xét ngẫu nhiên 60% số đặc trưng. Random Forest ít nhạy với siêu tham số và không cần chuẩn hóa dữ liệu. Hạn chế chính là các cây được xây dựng độc lập nên không sửa lỗi lẫn nhau như Gradient Boosting, và mô hình sau huấn luyện có kích thước lớn (khoảng 540 MB), gây khó khăn khi triển khai.

### 3.5. LightGBM

LightGBM [4] là một cài đặt của Gradient Boosting [3], trong đó các cây được xây dựng tuần tự và mỗi cây mới học cách sửa phần sai số còn lại của các cây trước. LightGBM tìm điểm chia dựa trên histogram và phát triển cây theo hướng ưu tiên lá có mức giảm hàm mất mát lớn nhất (leaf-wise), nhờ đó huấn luyện nhanh và thường đạt sai số thấp với cùng số lá.

Cấu hình được chọn gồm 1.000 vòng với tốc độ học 0,05, tối đa 127 lá mỗi cây và tối thiểu 10 mẫu mỗi lá, không lấy mẫu con và không dùng điều chuẩn L2. Mô hình có kích thước nhỏ (khoảng 14 MB), phù hợp để triển khai. Nhược điểm là có nhiều siêu tham số, và cách phát triển leaf-wise dễ quá khớp nếu không giới hạn số lá cũng như số mẫu tối thiểu trên mỗi lá.

### 3.6. XGBoost

XGBoost [5] cũng thuộc họ Gradient Boosting, nhưng tối ưu hàm mất mát bằng khai triển bậc hai (sử dụng cả đạo hàm bậc nhất và bậc hai) và có thêm thành phần điều chuẩn lên độ phức tạp của cây, giúp kiểm soát quá khớp tốt hơn. Cây được phát triển theo từng tầng và bị giới hạn bởi độ sâu tối đa.

Cấu hình được chọn gồm 1.400 cây với tốc độ học 0,03, độ sâu tối đa 10, mỗi cây dùng 70% số dòng, `min_child_weight` = 1 và `reg_lambda` = 1; điểm chia được tìm bằng phương pháp histogram. Mô hình có kích thước vừa phải (khoảng 18 MB). Nhược điểm là thời gian huấn luyện lâu hơn LightGBM và khó diễn giải trực tiếp nếu không dùng thêm công cụ giải thích như SHAP.

---

## CHƯƠNG 4. KẾT QUẢ VÀ ĐÁNH GIÁ

### 4.1. Các chỉ số đánh giá

Bốn chỉ số được sử dụng, tính trên giá/m² (triệu đồng/m²), với $y_i$ là giá thực tế, $\hat{y}_i$ là giá dự đoán, $\bar{y}$ là giá thực tế trung bình và $n$ là số bản ghi:

$$ MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i| \qquad RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2} $$

$$ MAPE=\frac{100}{n}\sum_{i=1}^{n}\frac{|y_i-\hat{y}_i|}{y_i} \qquad R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2} $$

MAE là sai số tuyệt đối trung bình và là chỉ số chính để chọn mô hình; RMSE nhạy hơn với các sai số lớn; MAPE thể hiện sai số tương đối; $R^2$ đo tỷ lệ biến thiên của giá được mô hình giải thích. Trong phân tích sai số, sai số có dấu được định nghĩa là $e_i = y_i - \hat{y}_i$, trong đó giá trị dương nghĩa là mô hình dự đoán thấp hơn thực tế. Để kiểm tra khác biệt giữa hai mô hình có ý nghĩa thống kê hay không, khoảng tin cậy 95% của chênh lệch MAE được ước lượng bằng bootstrap [10] với 2.000 lần lấy mẫu lại trên tập test.

### 4.2. So sánh hiệu suất các mô hình

**Bảng 4.1.** Kết quả của năm mô hình (MAE tính bằng triệu đồng/m²; CV là trung bình ± độ lệch chuẩn của 5 fold).

| Mô hình | MAE Train | MAE CV | MAE Val | MAE Test | RMSE Test | MAPE Test | R² Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Median Baseline | 44,08 | 44,30 ± 0,26 | 45,31 | 45,14 | 55,49 | 65,1% | −0,012 |
| Ridge | 16,33 | 18,11 ± 0,18 | 18,19 | 18,05 | 25,18 | 19,1% | 0,792 |
| Random Forest | 9,72 | 16,32 ± 0,20 | 16,25 | 16,23 | 23,09 | 17,2% | 0,825 |
| LightGBM | 8,50 | 16,11 ± 0,13 | 16,04 | 15,90 | 22,52 | 16,9% | 0,833 |
| **XGBoost** | 9,18 | **15,88 ± 0,22** | **15,87** | **15,57** | **22,17** | **16,5%** | **0,839** |

![Hình 4.1](../figures/hinh_4_1_so_sanh_mo_hinh.png)

*Hình 4.1. MAE của năm mô hình trên tập test kèm khoảng tin cậy 95% (trái) và MAE trên tập Train, CV và Test của bốn mô hình học máy (phải).*

Kết quả ở Bảng 4.1 cho thấy các mô hình học máy giảm MAE từ khoảng 45 triệu đồng/m² của Median Baseline xuống còn 15,6–18,1 triệu đồng/m². Thứ hạng giữa các mô hình nhất quán ở cả ba phép đo độc lập (CV, val và test): XGBoost tốt nhất, tiếp theo là LightGBM, Random Forest, Ridge và Median Baseline. Các mô hình dựa trên cây vượt rõ Ridge, cho thấy quan hệ giữa đặc trưng và giá có tính phi tuyến và phụ thuộc vào tương tác giữa các yếu tố.

Bảng 4.1 cũng cho thấy MAE trên tập train của các mô hình cây thấp hơn nhiều so với tập test (ví dụ XGBoost 9,18 so với 15,57), trong khi khoảng cách này ở Ridge nhỏ hơn nhiều (16,33 so với 18,05). Đây là đặc tính thường gặp của các cây sâu, vốn khớp rất sát dữ liệu huấn luyện. Khả năng tổng quát hóa được đánh giá dựa trên sự ổn định giữa CV, val và test của cùng một mô hình (chênh lệch không quá 0,4 triệu đồng/m²), cùng với việc tập test không được dùng để chọn siêu tham số. Tuy nhiên, MAE CV có thể hơi lạc quan vì tập val nằm trong tập gộp dùng cho CV.

**Bảng 4.2.** Chênh lệch MAE trên tập test giữa các cặp mô hình và khoảng tin cậy 95% bằng bootstrap.

| Cặp mô hình (thứ nhất − thứ hai) | Chênh lệch | Khoảng tin cậy 95% |
| --- | ---: | --- |
| Ridge − Random Forest | 1,83 | [1,51; 2,15] |
| Random Forest − LightGBM | 0,33 | [0,09; 0,56] |
| Random Forest − XGBoost | 0,66 | [0,47; 0,85] |
| LightGBM − XGBoost | 0,33 | [0,17; 0,50] |
| Ridge − XGBoost | 2,48 | [2,17; 2,83] |

Tất cả các khoảng tin cậy trong Bảng 4.2 đều không chứa 0, nên các khác biệt có ý nghĩa thống kê. Dù vậy, khác biệt giữa hai mô hình boosting và Random Forest khá nhỏ (0,3–0,7 triệu đồng/m², tương đương 2–4%) so với khoảng cách giữa nhóm mô hình cây và Ridge.

**Bảng 4.3.** Sai số ở thang tổng giá căn nhà (tập test).

| Mô hình | MAE (tỷ đồng) | RMSE (tỷ đồng) | R² | Dự đoán trong ±15% |
| --- | ---: | ---: | ---: | ---: |
| Median Baseline | 2,93 | 4,18 | −2,538 | 20,3% |
| Ridge | 1,00 | 1,36 | 0,626 | 53,8% |
| Random Forest | 0,89 | 1,22 | 0,696 | 60,6% |
| LightGBM | 0,88 | 1,21 | 0,703 | 60,4% |
| XGBoost | 0,86 | 1,18 | 0,718 | 61,6% |

Khi quy đổi sang tổng giá (Bảng 4.3), MAE của XGBoost là 0,86 tỷ đồng, tương đương khoảng 15% giá trung vị của căn nhà (5,9 tỷ đồng). $R^2$ ở thang tổng giá thấp hơn thang giá/m² vì tổng giá trong dữ liệu chỉ dao động trong khoảng hẹp (1–11,5 tỷ đồng), khiến phần biến thiên cần giải thích nhỏ hơn.

### 4.3. Đánh giá đóng góp của các nhóm đặc trưng và SHAP

**Đóng góp của tên đường và tên dự án.** Để đo tác động của hai đặc trưng này, LightGBM và XGBoost được huấn luyện lại với cùng siêu tham số ở các cấu hình đặc trưng khác nhau (Bảng 4.4, Hình 4.2).

**Bảng 4.4.** MAE kiểm định chéo (trung bình ± độ lệch chuẩn của 5 fold) theo cấu hình đặc trưng.

| Cấu hình đặc trưng | LightGBM | XGBoost |
| --- | ---: | ---: |
| Không có tên đường, dự án | 16,71 ± 0,27 | 16,39 ± 0,15 |
| Có tên đường, dự án | 16,18 ± 0,23 | 15,90 ± 0,22 |
| Có thêm đặc trưng phái sinh (cấu hình cuối) | 16,11 ± 0,13 | 15,86 ± 0,22 |
| Cấu hình cuối với $m$ = 5 | 16,16 ± 0,16 | 15,92 ± 0,19 |
| Cấu hình cuối với $m$ = 15 | 16,19 ± 0,19 | – |

![Hình 4.2](../figures/hinh_4_2_ten_duong_du_an.png)

*Hình 4.2. Tác động của việc bổ sung tên đường và tên dự án: MAE CV (trái) và mức giảm MAE theo từng fold (phải).*

Việc bổ sung tên đường và tên dự án làm giảm MAE CV khoảng 0,5 triệu đồng/m² ở cả hai mô hình (LightGBM từ 16,71 xuống 16,18; XGBoost từ 16,39 xuống 15,90), và mức giảm xuất hiện ở cả 5 fold. Kết quả này cho thấy vị trí chi tiết dưới cấp phường mang thông tin hữu ích về giá. Các đặc trưng phái sinh chỉ đóng góp thêm rất ít (0,07 với LightGBM và 0,04 với XGBoost), nhưng cải thiện ổn định ở phần lớn các fold. Hệ số làm mịn $m = 1$ cho kết quả tốt nhất so với $m = 5$ và $m = 15$. Các số liệu CV trong Bảng 4.4 đến từ các lần chạy riêng nên có thể lệch nhẹ so với Bảng 4.1.

**Giải thích mô hình bằng SHAP.** Mức ảnh hưởng của từng đặc trưng đến dự đoán của XGBoost được phân tích bằng giá trị SHAP [7, 8], tính theo thuật toán TreeSHAP trên 2.000 tin của tập test. Giá trị SHAP của một đặc trưng là mức thay đổi của dự đoán (trên thang log) do đặc trưng đó gây ra so với giá trị nền.

![Hình 4.3](../figures/hinh_4_6_shap_va_nhom_dac_trung.png)

*Hình 4.3. SHAP của các đặc trưng số trong mô hình XGBoost (trái) và MAE trên tập validation và tập test khi bổ sung dần các nhóm đặc trưng (phải).*

Xét theo nhóm, giá trị trung bình tuyệt đối của SHAP lần lượt là: nhóm dự án 0,284; diện tích 0,085; đặc trưng phái sinh 0,084; tên đường 0,046; đường vào 0,034; tỉnh/thành 0,027. Nhóm dự án có ảnh hưởng lớn nhất, một phần vì nhóm này bao gồm cả thông tin căn nhà có thuộc dự án hay không, vốn phân biệt căn hộ dự án với nhà phố thông thường. Diện tích có tác động ngược chiều (diện tích lớn làm giảm giá/m²), phù hợp với quan sát ở Hình 2.2.

Phần bên phải của Hình 4.3 cho thấy MAE trên tập test của XGBoost giảm dần khi bổ sung từng nhóm đặc trưng: 31,6 (chỉ có tỉnh/thành), 23,0 (thêm quận/huyện và phường/xã), 22,1 (thêm tên đường và dự án), 18,8 (thêm diện tích) và 15,6 (thêm đặc điểm của nhà). Mức giảm do tên đường và dự án ở đây (khoảng 0,9) lớn hơn mức khoảng 0,5 ở Bảng 4.4, vì trong phép đo này đặc trưng được thêm vào khi mô hình chưa có diện tích và đặc điểm nhà, nên một phần thông tin chưa bị các đặc trưng khác bao hàm.

### 4.4. Phân tích sai số và khoảng dự đoán

![Hình 4.4](../figures/hinh_4_3_thuc_te_va_du_doan.png)

*Hình 4.4. Giá thực tế và giá dự đoán của XGBoost trên tập test: giá/m² (trái) và tổng giá căn nhà (phải).*

Các điểm dự đoán trong Hình 4.4 tập trung quanh đường chéo (dự đoán bằng thực tế) ở cả hai thang đo, với $R^2$ bằng 0,839 ở thang giá/m² và 0,718 ở thang tổng giá. Độ phân tán tăng ở vùng giá/m² cao, nơi có ít quan sát hơn.

![Hình 4.5](../figures/hinh_4_4_phan_phoi_sai_so.png)

*Hình 4.5. Phân phối sai số của XGBoost trên tập test (trái) và sai số tương đối theo nhóm giá dự đoán chia theo ngũ phân vị (phải).*

Sai số có phân phối gần đối xứng quanh 0 (trung vị 0,4; trung bình 1,6 triệu đồng/m²), và 61,6% dự đoán nằm trong phạm vi ±15% giá thực tế (Hình 4.5). Tuy nhiên, sai số tương đối không đồng đều giữa các mức giá. Ở nhóm giá dự đoán thấp nhất (dưới 59 triệu đồng/m²), 90% sai số tương đối nằm trong khoảng từ −62% đến +36%, trong khi ở nhóm cao nhất (trên 156 triệu đồng/m²) khoảng này thu hẹp còn từ −36% đến +23%. Như vậy, dự đoán kém tin cậy hơn đối với các căn có giá/m² thấp.

![Hình 4.6](../figures/hinh_4_5_sai_so_theo_phan_khuc.png)

*Hình 4.6. Sai số của XGBoost theo phân khúc tổng giá căn nhà.*

Theo phân khúc tổng giá (Hình 4.6), MAPE giảm từ 32,2% ở phân khúc dưới 3 tỷ đồng xuống 12,2% ở phân khúc 5–7 tỷ đồng và 13,3% ở phân khúc 7–10 tỷ đồng. Sai số có dấu cho thấy xu hướng hồi quy về trung bình: các căn dưới 5 tỷ đồng thường bị dự đoán cao hơn thực tế (trung bình −10,4 và −7,7 triệu đồng/m²), còn các căn từ 7 tỷ đồng trở lên bị dự đoán thấp hơn (trung bình +16,1 triệu đồng/m²). Cần lưu ý rằng các phân khúc được xác định theo giá thực tế, nên hiệu ứng này một phần là hệ quả của cách phân nhóm.

**Bảng 4.5.** MAE / MAPE trên tập test theo khu vực (MAE: triệu đồng/m²; MAPE: %).

| Mô hình | Hồ Chí Minh (n = 1.748) | Hà Nội (n = 1.555) | Tỉnh/thành khác (n = 1.142) |
| --- | --- | --- | --- |
| Ridge | 16,6 / 17,6 | 23,6 / 16,9 | 12,6 / 24,3 |
| Random Forest | 15,6 / 16,5 | 21,2 / 15,5 | 10,5 / 20,7 |
| LightGBM | 15,2 / 16,3 | 20,8 / 15,1 | 10,3 / 20,4 |
| XGBoost | 15,0 / 16,0 | 20,4 / 14,7 | 9,8 / 19,5 |

Theo khu vực (Bảng 4.5), Hà Nội có MAE tuyệt đối cao nhất do mức giá cao và phân tán, nhưng MAPE lại thấp nhất. Ngược lại, nhóm tỉnh/thành khác có MAE thấp nhất nhưng MAPE cao nhất (19,5% với XGBoost). Nguyên nhân có thể là giá/m² ở các tỉnh này thấp và số lượng tin ít, khiến mô hình có ít dữ liệu để học đặc điểm riêng của từng địa phương.

**Khoảng dự đoán.** Một giá trị dự đoán đơn lẻ không thể hiện mức độ không chắc chắn, vì vậy XGBoost được bổ sung khoảng dự đoán theo phương pháp conformal [9]. Điểm không phù hợp được tính là $s_i = \ln(y_i / \hat{y}_i)$ trên các dự đoán out-of-fold của tập train và val gộp lại. Khoảng dự đoán cho một căn nhà mới là $[\hat{y}\,e^{q_{lo}},\ \hat{y}\,e^{q_{hi}}]$, với $q_{lo}$ và $q_{hi}$ là các phân vị tương ứng của $s_i$. Ở mức 80%, khoảng thu được là $\hat{y}$ nhân với hệ số từ 0,78 đến 1,27; ở mức 90%, hệ số là từ 0,70 đến 1,40.

**Bảng 4.6.** Độ phủ thực tế của khoảng dự đoán trên tập test (n = 4.445).

| Nhóm | Mức 80% | Mức 90% |
| --- | ---: | ---: |
| Toàn bộ tập test | 80,2% | 90,1% |
| Hà Nội | 83,2% | 92,5% |
| Hồ Chí Minh | 82,0% | 91,4% |
| Tỉnh/thành khác | 73,4% | 84,7% |
| Giá/m² dưới 60 triệu đồng | 66,3% | 80,3% |
| Giá/m² từ 200 triệu đồng | 71,5% | 86,9% |

Trên toàn bộ tập test, độ phủ đạt đúng mức danh nghĩa (80,2% và 90,1%), dù tập này không được dùng để hiệu chuẩn. Tuy nhiên, độ phủ thấp hơn ở nhóm tỉnh/thành khác và ở hai đầu của phân bố giá. Do đó, khoảng dự đoán chỉ nên được xem là khoảng tham khảo, đặc biệt đối với các tỉnh ít dữ liệu và các mức giá rất thấp hoặc rất cao.

### 4.5. Nhận xét chung

Kết quả thực nghiệm cho thấy XGBoost là mô hình tốt nhất ở cả ba phép đo CV, val và test, với MAE 15,57 triệu đồng/m² trên tập test. Tuy vậy, khoảng cách với LightGBM chỉ khoảng 0,33 triệu đồng/m² (2%), nên hai mô hình boosting có hiệu suất gần tương đương. Khoảng cách lớn hơn nằm giữa nhóm mô hình cây và Ridge, phản ánh tính phi tuyến của bài toán.

Về đặc trưng, vị trí là nhóm thông tin quan trọng nhất; việc bổ sung tên đường và tên dự án thông qua mã hóa mục tiêu phân cấp giúp giảm sai số một cách ổn định. Về hạn chế, mô hình có sai số tương đối cao ở các căn giá/m² thấp và ở các tỉnh ít dữ liệu, đồng thời có xu hướng kéo dự đoán về mức trung bình. Về quy trình đánh giá, kết quả CV có thể hơi lạc quan do tập val nằm trong tập gộp, và mỗi mô hình chỉ được dò 10 cấu hình, trong đó một số siêu tham số được chọn nằm ở biên của không gian tìm kiếm.

---

## CHƯƠNG 5. DEMO ỨNG DỤNG

### 5.1. Giao diện và chức năng dự đoán

Ứng dụng web cho phép người dùng nhập thông tin một căn nhà và nhận về giá dự đoán. Mô hình mặc định là XGBoost; người dùng có thể chọn một trong năm mô hình đã xây dựng để so sánh.

Thông tin bắt buộc gồm tỉnh/thành, quận/huyện và diện tích. Các thông tin khác như phường/xã, tên đường (gợi ý theo phường), tên dự án (gợi ý theo tỉnh), số tầng, số phòng ngủ, số phòng tắm, mặt tiền, đường vào, pháp lý, nội thất và hướng nhà có thể bỏ trống; khi đó mô hình xử lý như giá trị thiếu theo cách đã trình bày ở mục 2.6.

Kết quả hiển thị gồm giá dự đoán trên mỗi mét vuông và tổng giá căn nhà, kèm khoảng dự đoán 80% (mục 4.4). Bên cạnh đó, ứng dụng hiển thị giá/m² trung vị của khu vực để người dùng đối chiếu, năm yếu tố ảnh hưởng nhiều nhất đến dự đoán (tính bằng SHAP, áp dụng cho XGBoost và LightGBM) và bảng so sánh hiệu suất năm mô hình. Ứng dụng cũng đưa ra cảnh báo khi tên đường hoặc dự án chưa có trong dữ liệu huấn luyện, khi tỉnh có ít dữ liệu, khi tổng giá vượt giới hạn 10 tỷ đồng của dữ liệu, hoặc khi giá/m² nằm ở hai đầu phân bố.

### 5.2. Minh họa kết quả dự đoán

[ĐIỀN: Hình 5.1 — ảnh chụp giao diện nhập thông tin]

[ĐIỀN: Hình 5.2 — ảnh chụp kết quả dự đoán cho một căn nhà cụ thể, kèm mô tả ngắn: thông tin đầu vào, giá dự đoán, khoảng dự đoán, các yếu tố ảnh hưởng chính và cảnh báo (nếu có)]

---

## CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 6.1. Kết quả đạt được

Đề tài đã khảo sát và làm sạch bộ dữ liệu 30.229 tin rao, thu được 29.576 bản ghi hợp lệ. Tên đường và tên dự án được khai thác bằng mã hóa mục tiêu phân cấp có kiểm soát rò rỉ, và dữ liệu được chia theo nhóm để tránh đánh giá lạc quan. Năm mô hình đã được xây dựng và so sánh bằng kiểm định chéo, tập kiểm tra độc lập và kiểm định thống kê.

Mô hình tốt nhất là XGBoost với MAE 15,57 triệu đồng/m², MAPE 16,5% và $R^2$ = 0,839 trên tập kiểm tra, tương ứng sai số tổng giá trung bình 0,86 tỷ đồng mỗi căn. So với Median Baseline, MAE giảm khoảng 65%. Khoảng dự đoán 80% đạt độ phủ 80,2% trên tập kiểm tra. Mô hình đã được tích hợp vào một ứng dụng web có khả năng dự đoán, giải thích và cảnh báo.

### 6.2. Hạn chế

Hạn chế lớn nhất đến từ dữ liệu. Dữ liệu là giá rao bán, có thể khác giá giao dịch thực tế, và gần như không có nhà trên 10 tỷ đồng nên mô hình không áp dụng được cho phân khúc cao cấp. Dữ liệu không có ngày đăng tin, nên không thể đánh giá ảnh hưởng của biến động thị trường theo thời gian. Ngoài ra, 43 trong 58 tỉnh/thành có dưới 100 tin, dẫn đến sai số tương đối cao hơn và khoảng dự đoán kém tin cậy hơn ở nhóm này. Một số yếu tố quan trọng như chất lượng công trình, tiện ích xung quanh hay khoảng cách tới trung tâm cũng chưa có trong dữ liệu.

Về mô hình, các căn có giá rất thấp có xu hướng bị dự đoán cao và các căn giá cao bị dự đoán thấp. Về phương pháp đánh giá, kết quả CV có thể hơi lạc quan, và số cấu hình siêu tham số được thử còn hạn chế.

### 6.3. Hướng phát triển

Trong thời gian tới, dữ liệu có thể được mở rộng theo thời gian và khu vực, đặc biệt ở các tỉnh ít dữ liệu và phân khúc giá cao. Bổ sung các đặc trưng vị trí như tọa độ, khoảng cách đến trung tâm và tiện ích xung quanh có thể giúp mô hình phân biệt tốt hơn các căn trong cùng một khu vực. Về phương pháp, có thể mở rộng không gian tìm kiếm siêu tham số, sử dụng kiểm định chéo lồng nhau (Nested Cross-validation) để có ước lượng sai số khách quan hơn, và hiệu chuẩn khoảng dự đoán riêng theo vùng hoặc mức giá. Cuối cùng, ứng dụng có thể được triển khai thực tế và cập nhật mô hình định kỳ theo dữ liệu mới.

---

## TÀI LIỆU THAM KHẢO

[1] A. E. Hoerl và R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems," *Technometrics*, vol. 12, no. 1, pp. 55–67, 1970.

[2] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[3] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *The Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.

[4] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017, pp. 3146–3154.

[5] T. Chen và C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794.

[6] D. Micci-Barreca, "A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems," *ACM SIGKDD Explorations Newsletter*, vol. 3, no. 1, pp. 27–32, 2001.

[7] S. M. Lundberg và S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017, pp. 4765–4774.

[8] S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, pp. 56–67, 2020.

[9] A. N. Angelopoulos và S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," *arXiv:2107.07511*, 2021.

[10] B. Efron, "Bootstrap methods: Another look at the jackknife," *The Annals of Statistics*, vol. 7, no. 1, pp. 1–26, 1979.

[11] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
