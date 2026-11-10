# Độ tin cậy của mô hình phân loại mức độ nghiêm trọng tai nạn giao thông khi dữ liệu thay đổi theo thời gian và cách ghi nhận

Bài nghiên cứu môn Machine Learning. Dữ liệu: STATS19 (Anh), giai đoạn 2021–2025.

## 1. Đề tài nghiên cứu điều gì? 

Các mô hình dự đoán tai nạn nghiêm trọng (KSI: tử vong hoặc bị thương nặng) thường được đánh giá bằng cách chia ngẫu nhiên train/test. Cách này dễ cho kết quả đẹp hơn thực tế, vì dữ liệu thật thay đổi theo thời gian. Ngoài ra, từ năm 2021 các lực lượng cảnh sát ở Anh lần lượt chuyển sang cách ghi nhận mới (IBRS), nên nhãn mức độ nghiêm trọng cũng thay đổi theo.

Nhóm kiểm tra xem mô hình còn đáng tin không khi:
- Đánh giá theo thời gian (huấn luyện năm cũ, test năm mới) thay vì chia ngẫu nhiên.
- Cách ghi nhận nhãn thay đổi giữa các năm và giữa các lực lượng cảnh sát.

Ở đây, nhóm dự kiến không chỉ đo độ chính xác mà còn đo cả **calibration** (xác suất mô hình đưa ra có khớp thực tế không).

## 2. Cách làm

- **Nhãn:** KSI (nghiêm trọng/tử vong) và không KSI, tính ở cấp vụ tai nạn.
- **Chia dữ liệu:** rolling-origin, test lần lượt các năm 2023, 2024, 2025. Chỉ dùng dữ liệu quá khứ để huấn luyện.
- **Mô hình:** Baseline (tỷ lệ KSI), Logistic Regression, HistGradientBoosting.
- **Hai bộ đặc trưng:** đầy đủ và hạn chế (để xem kết quả có phụ thuộc vào biến dễ bị ảnh hưởng bởi cách ghi nhận không).
- **Chỉ số:** ROC-AUC, PR-AUC, Brier, precision/recall, calibration-in-the-large, calibration curve, ECE.
- **Đối chứng:** chia ngẫu nhiên, để so sánh với chia theo thời gian.
- **Độ ổn định:** chạy 5 seed, báo cáo mean ± SD; bootstrap để lấy khoảng tin cậy.
- **Chống rò rỉ dữ liệu:** imputer, scaler, ngưỡng và siêu tham số chỉ fit trên tập train.

## 3. Cấu trúc thư mục

```
data/        Dữ liệu (KHÔNG đưa dữ liệu thô lên repo, xem data_version.md)
src/         Code: xử lý đặc trưng, đánh giá, chạy mô hình
notebooks/   Notebook kiểm tra dữ liệu và thử nghiệm
configs/     File cấu hình hai bộ đặc trưng
results/     Bảng, hình và results_log.csv
paper/       Bản thảo bài báo
```

## 4. Cách chạy lại

Dữ liệu STATS19 2021–2025 tải từ trang của Bộ Giao thông Anh (DfT) và đặt vào `data/`. Phiên bản dữ liệu, tên file, checksum ghi trong `data_version.md`.

Hướng dẫn chạy từng bước (cài thư viện, chạy pipeline, chạy mô hình) sẽ cập nhật khi pipeline hoàn thành.

Mọi con số trong bài đều lấy từ `results/results_log.csv`, kèm seed, phiên bản dữ liệu và commit.

## 5. Thành viên

| Thành viên | Phụ trách |
|---|---|
| Ngân | Dữ liệu và mô hình |
| Tú | Literature review, định hướng lý thuyết, tích hợp bản thảo |
| Trúc | Hỗ trợ phần dữ liệu, vẽ figure, chạy kiểm tra tái lập |
| Minh Anh | Tài liệu tham khảo, chạy đa seed, tổng hợp kết quả |
