# Phát hiện và định vị vùng giả mạo trên ảnh JPEG

Đây là dự án nghiên cứu và thực nghiệm các phương pháp phát hiện, định vị vùng có dấu hiệu giả mạo trên ảnh JPEG dựa trên việc phân tích dấu vết nén.

Dự án triển khai và đánh giá ba phương pháp chính:

- **Error Level Analysis (ELA)**
- **JPEG Ghost**
- **Fusion (kết hợp ELA và JPEG Ghost)**

Ngoài ra, dự án nghiên cứu phương pháp chuẩn hóa theo đặc trưng kết cấu ảnh (Texture Normalization) nhằm hạn chế ảnh hưởng của kết cấu tự nhiên đến điểm bất thường.

## 1. Tổng quan đề tài

Ảnh JPEG trải qua quá trình nén có mất mát dữ liệu. Khi một ảnh bị chỉnh sửa hoặc ghép từ nhiều nguồn khác nhau, một số vùng có thể mang đặc điểm nén khác biệt so với phần còn lại của ảnh.

Dự án nghiên cứu khả năng khai thác những khác biệt này để phát hiện và định vị các vùng ảnh nghi vấn.

Hệ thống xử lý ảnh theo từng khối, tạo bản đồ điểm bất thường và sử dụng ngưỡng phân loại để xác định những vùng có dấu hiệu khác biệt.

**Lưu ý:** Bản đồ bất thường chỉ thể hiện những vùng có dấu hiệu đáng chú ý, không tự nó chứng minh ảnh đã bị giả mạo.

## 2. Các phương pháp được triển khai

### 2.1. Error Level Analysis (ELA)

ELA phân tích sự khác biệt giữa ảnh JPEG đầu vào và các phiên bản được nén lại ở những mức chất lượng JPEG khác nhau.

Hệ thống tính độ sai khác giữa các ảnh, sau đó tổng hợp theo từng khối để tạo bản đồ điểm bất thường.

### 2.2. JPEG Ghost

JPEG Ghost phân tích phản ứng của từng khối ảnh khi ảnh được nén lại ở nhiều mức chất lượng JPEG.

Với mỗi khối, hệ thống xây dựng một đường cong sai khác theo chất lượng nén, sau đó so sánh với đường cong tham chiếu được tính từ toàn bộ ảnh.

Những khối có đặc điểm phản ứng khác biệt sẽ nhận điểm bất thường cao hơn.

### 2.3. Fusion

Fusion kết hợp điểm bất thường từ ELA và JPEG Ghost sau khi chuẩn hóa.

Công thức kết hợp:

\[
S_{fusion}=wS_{ELA}+(1-w)S_{Ghost}
\]

Trong cấu hình được lựa chọn qua thực nghiệm, trọng số của ELA là 0,75 và JPEG Ghost là 0,25.

### 2.4. Texture Normalization

Dự án xây dựng và so sánh hai phiên bản thuật toán:

- **V1:** Chuẩn hóa thống kê toàn cục dựa trên trung vị và MAD.
- **V2:** Bổ sung chuẩn hóa theo nhóm kết cấu ảnh, phân nhóm các khối dựa trên đặc trưng kết cấu trước khi chuẩn hóa.

Mục tiêu của V2 là nghiên cứu khả năng hạn chế các điểm bất thường phát sinh do sự khác biệt về kết cấu tự nhiên giữa các vùng ảnh.

## 3. Cấu trúc dự án

```text
Forensic-image/
├── scripts/
│   ├── run_methods.py
│   ├── evaluate.py
│   ├── texture.py
│   ├── stats_check.py
│   ├── make_fusion_figure.py
│   └── ...
├── README.md
└── requirements.txt
```

Thư mục `scripts/` chứa các chương trình thực hiện thuật toán, đánh giá, phân tích thống kê và trực quan hóa kết quả.

Dữ liệu ảnh, Ground Truth Mask và các kết quả thực nghiệm không được đưa vào repository này.

## 4. Thiết kế thực nghiệm

Bộ dữ liệu thực nghiệm gồm 42 mẫu ảnh và 42 Ground Truth Mask tương ứng.

- Tập Validation: 18 mẫu.
- Tập Test: 24 mẫu.
- Số ảnh nền ban đầu: 7.

Các trường hợp được khảo sát gồm:

1. Ảnh gốc chưa chỉnh sửa (Clean Original).
2. Ảnh gốc được nén lại (Clean Recompressed).
3. Giả mạo sao chép và di chuyển vùng ảnh (Copy-Move).
4. Ghép ảnh từ nguồn có chất lượng thấp (Splicing Low Quality).
5. Ghép ảnh từ cùng thiết bị (Splicing Same Device).
6. Ghép ảnh từ thiết bị khác (Splicing Cross Device).

Ảnh được phân tích theo các khối có kích thước 16 × 16 pixel.

Ngưỡng phân loại và trọng số Fusion được lựa chọn trên tập Validation, sau đó cố định để đánh giá trên tập Test.

## 5. Các chỉ số đánh giá

Hệ thống sử dụng những chỉ số sau:

- **Precision:** Độ chính xác của các vùng được dự đoán là giả mạo.
- **Recall:** Khả năng phát hiện các vùng giả mạo thực tế.
- **F1-score:** Trung bình điều hòa giữa Precision và Recall.
- **IoU:** Mức độ giao nhau giữa vùng dự đoán và Ground Truth.
- **FPR:** Tỷ lệ dự đoán nhầm vùng nguyên bản thành vùng giả mạo.
- **AUC:** Khả năng phân biệt giữa khối bình thường và khối giả mạo trên các ngưỡng khác nhau.

Ngoài ra, dự án sử dụng Bootstrap để ước lượng khoảng tin cậy cho kết quả F1-score ở cấp độ ảnh.

## 6. Môi trường và thư viện

- Python 3
- NumPy
- Pillow

Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

Nếu chưa có file `requirements.txt`, có thể cài đặt các thư viện chính bằng lệnh:

```bash
pip install numpy Pillow
```

## 7. Hướng dẫn thực thi

Các chương trình được thiết kế để chạy trong cấu trúc thư mục dữ liệu và kết quả của dự án.

Các giai đoạn thực hiện chính:

1. Chuẩn bị bộ dữ liệu ảnh và Ground Truth Mask.
2. Chạy các phương pháp ELA và JPEG Ghost.
3. Thực hiện đánh giá và lựa chọn ngưỡng.
4. Tạo kết quả Fusion.
5. Thực hiện phân tích thống kê.
6. Sinh hình ảnh trực quan hóa kết quả.

Có thể xem các tham số dòng lệnh của từng chương trình bằng:

```bash
python scripts/run_methods.py --help
python scripts/evaluate.py --help
python scripts/texture.py --help
```

Để chạy đầy đủ pipeline, người dùng cần chuẩn bị bộ dữ liệu và cấu trúc thư mục đầu vào phù hợp.

## 8. Kết quả thực nghiệm

Kết quả tổng hợp trên tập Test của phiên bản V2:

| Chỉ số | ELA | JPEG Ghost | Fusion |
|---|---:|---:|---:|
| Precision | 0,1296 | 0,0857 | 0,1376 |
| Recall | 0,4703 | 0,4125 | 0,4535 |
| F1-score | 0,2032 | 0,1419 | 0,2111 |
| IoU | 0,1131 | 0,0764 | 0,1180 |
| FPR | 0,1231 | 0,1716 | 0,1108 |
| AUC | 0,701 | 0,646 | 0,705 |

Trong thực nghiệm này, Fusion đạt F1-score cao nhất trong ba phương pháp được so sánh.

Tuy nhiên, chênh lệch giữa Fusion và ELA khá nhỏ. Khoảng tin cậy Bootstrap 95% của chênh lệch F1 giữa hai phương pháp có chứa giá trị 0. Vì vậy, chưa đủ cơ sở để khẳng định Fusion vượt trội ELA về mặt thống kê.

## 9. Hạn chế

- Quy mô dữ liệu còn nhỏ, chỉ gồm 7 ảnh nền độc lập.
- Hiệu quả phát hiện thay đổi tùy theo loại giả mạo.
- Phương pháp còn gặp khó khăn với trường hợp Copy-Move.
- Dấu vết nén JPEG có thể bị ảnh hưởng bởi kết cấu tự nhiên và lịch sử xử lý ảnh.
- Phân tích theo khối 16 × 16 pixel hạn chế độ chính xác khi xác định ranh giới vùng giả mạo.

Do đó, kết quả cần được xem là kết quả thực nghiệm trên bộ dữ liệu hiện tại, không phải cam kết về khả năng phát hiện trên mọi ảnh thực tế.

## 10. Kết luận

Dự án đã nghiên cứu và triển khai hai phương pháp ELA, JPEG Ghost, đồng thời xây dựng phương pháp Fusion để kết hợp kết quả của chúng.




## samples
https://drive.google.com/drive/folders/173bzGV8FwOXr6kvFwhWKV7BVYSDn6Esf?usp=sharing

Bên cạnh đó, dự án thực hiện so sánh hai phiên bản V1 và V2 nhằm khảo sát ảnh hưởng của chuẩn hóa theo đặc trưng kết cấu ảnh.

Kết quả thực nghiệm cho thấy Fusion đạt F1-score 0,2111 trên tập Test. Tuy nhiên, vẫn còn những hạn chế về quy mô dữ liệu và khả năng phát hiện giữa các loại giả mạo.

Đây là dự án nghiên cứu và thực nghiệm phục vụ mục đích học tập, tìm hiểu các phương pháp xử lý ảnh và phân tích pháp chứng ảnh số.
