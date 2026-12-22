# Evaluating the Reliability of Road Collision Severity Classification Under Temporal Shift and Reporting-Regime Change: A Study Using STATS19

> **Môn học:** Học máy căn bản (Machine Learning) — Trường Đại học Kinh tế TP.HCM (UEH)  
> **Bộ dữ liệu:** STATS19 Road Safety Data — Department for Transport (DfT), Great Britain  
> **Nhóm:** Group 5  

## 1. Giới thiệu đề tài 

Nghiên cứu này đánh giá mức độ tin cậy của các mô hình Machine Learning trong việc phân loại mức độ nghiêm trọng của tai nạn giao thông đường bộ khi áp dụng trên dữ liệu của những năm tiếp theo.

Sử dụng bộ dữ liệu STATS19 của Vương quốc Anh, nghiên cứu tập trung vào sự thay đổi hiệu suất mô hình theo thời gian và những thay đổi trong chế độ ghi nhận mức độ thương tích của cảnh sát, đặc biệt là **Injury-Based Reporting System (IBRS)**.

Nghiên cứu được triển khai theo hướng đánh giá cả khả năng phân biệt giữa các mức độ nghiêm trọng và độ tin cậy của xác suất dự đoán, thay vì chỉ tập trung vào độ chính xác phân loại.

**Phạm vi nghiên cứu:** Mô hình phân loại mức độ nghiêm trọng của các vụ va chạm đã được ghi nhận, không dự đoán thời điểm hoặc địa điểm xảy ra tai nạn.

### Research Questions

- **RQ1.** Hiệu suất phân loại và khả năng hiệu chỉnh xác suất thay đổi như thế nào khi mô hình được huấn luyện trên dữ liệu quá khứ và áp dụng cho các năm tiếp theo? Việc cập nhật mô hình có cải thiện kết quả không?
- **RQ2a.** Tỷ lệ KSI thô và tỷ lệ KSI đã điều chỉnh theo DfT thay đổi như thế nào quanh thời điểm các lực lượng cảnh sát chính thức áp dụng IBRS?
- **RQ2b.** Mức thay đổi AUC giữa các lực lượng áp dụng IBRS và các lực lượng khác có khác biệt hay không? (Phân tích khám phá).
- **RQ3.** Kết quả mô hình khác nhau như thế nào giữa bộ đặc trưng đầy đủ và bộ đặc trưng loại bỏ các biến được tổng hợp từ dữ liệu nạn nhân?

### Research Papers and Main Contributions

Nghiên cứu tập trung vào một bài báo khoa học với các nội dung chính:

- Đánh giá khả năng duy trì hiệu suất của mô hình phân loại mức độ nghiêm trọng tai nạn qua các năm.
- Phân tích sự thay đổi trong khả năng hiệu chỉnh xác suất dự đoán (calibration).
- Nghiên cứu mối liên hệ giữa thay đổi chế độ ghi nhận IBRS và đặc điểm dữ liệu.
- So sánh mô hình với các cấu hình đặc trưng khác nhau.
- Thực hiện kiểm định trên dữ liệu bên ngoài và mở rộng đánh giá với dữ liệu bổ sung năm 2026.

---

## 2. Phân công nhóm

| Thành viên | Trách nhiệm chính |
|---|---|
| **Ngân** | Phụ trách chạy mô hình Machine Learning, thực hiện các thí nghiệm, đánh giá hiệu suất và tổng hợp kết quả thực nghiệm. |
| **Trúc** | Phụ trách tiền xử lý dữ liệu (Data Preprocessing), kiểm tra chất lượng dữ liệu, làm sạch và chuẩn bị dữ liệu đầu vào cho mô hình. |
| **Diễm Tú** | Phụ trách Literature Review và kết nối phần tổng quan tài liệu với hướng nghiên cứu, phương pháp và kết quả thực nghiệm. |
| **Minh Anh** | Phụ trách trực quan hóa dữ liệu và kết quả nghiên cứu (Data Visualization). |

**Công việc chung của nhóm:**

- Cả bốn thành viên cùng đọc và nghiên cứu các bài báo khoa học liên quan để thực hiện Literature Review.
- Thảo luận, thống nhất hướng nghiên cứu, phương pháp và nội dung bài báo.
- Phân chia các phần nội dung để cùng viết và hoàn thiện paper.
- Cùng rà soát kết quả, kiểm tra tính nhất quán giữa phương pháp, số liệu, bảng biểu và kết luận nghiên cứu.

---

## 3. Dữ liệu và phương pháp nghiên cứu (Data & Methodology)

### Dataset

Nghiên cứu sử dụng dữ liệu **STATS19 Road Safety Data** do Department for Transport (DfT) công bố, theo giấy phép Open Government Licence v3.0.

- **Dữ liệu chính:** 513,801 vụ va chạm, 44 lực lượng cảnh sát, giai đoạn 2021–2025.
- **Dữ liệu bổ sung:** 49,589 vụ va chạm sơ bộ trong giai đoạn tháng 1–6/2026.
- **Biến mục tiêu:** KSI (Killed or Seriously Injured) và Slight.

Dữ liệu STATS19 bao gồm ba nhóm bảng chính:
- Collision data: thông tin về vụ va chạm.
- Vehicle data: thông tin về phương tiện liên quan.
- Casualty data: thông tin về nạn nhân.

Nguồn dữ liệu và hướng dẫn tải: [data/README.md](https://github.com/ngannguyen31251024501/STATS19_ML_GROUP5/blob/main/data/README.md).

### Models

Nghiên cứu sử dụng ba mô hình phân loại:

- Logistic Regression.
- HistGradientBoosting (mô hình chính).
- LightGBM.

### Research Workflow

```text
Raw STATS19 Data
       |
       v
Data Loading & Quality Checks
       |
       v
Data Preprocessing
(Cleaning, Missing Values, Data Validation)
       |
       v
Data Integration
(Collision + Vehicle + Casualty)
       |
       v
Feature Engineering
       |
       v
Model Development
       |
       v
Rolling-Origin Experiments
       |
       v
Temporal Evaluation & Calibration
       |
       v
IBRS Analysis & External Validation
       |
       v
Supplementary 2026 Evaluation
       |
       v
Results Export & Research Paper
       |
       v
Interactive Demo
```

### Evaluation Metrics

Các chỉ số đánh giá chính:

- ROC-AUC.
- PR-AUC.
- Brier Score.
- Brier Skill Score (BSS).
- Calibration-in-the-Large (CITL).
- Expected Calibration Error (ECE).

---

## 4. Kết quả nghiên cứu chính (Key Findings)

### Main Results: 2021–2025

- ROC-AUC của HistGradientBoosting giảm từ **0.7375** (năm kiểm tra 2023) xuống **0.7206** (năm 2025).
- Trong thực nghiệm năm 2025 với một seed, mô hình frozen được huấn luyện trên dữ liệu 2021–2022 có CITL là −0.048, so với −0.005 khi cập nhật mô hình hằng năm; AUC giảm khoảng 0.010.
- Tại các lực lượng áp dụng IBRS trong giai đoạn 2024–2025, tỷ lệ KSI thô cao hơn nhóm đối chứng khoảng 3.9 điểm phần trăm trong năm áp dụng và 4.3 điểm phần trăm trong năm tiếp theo.
- Sau khi sử dụng tỷ lệ KSI đã điều chỉnh theo DfT, chênh lệch ước lượng giảm còn khoảng 1.1 điểm phần trăm và không có ý nghĩa thống kê.
- Chưa có bằng chứng đáng tin cậy cho thấy các lực lượng áp dụng IBRS bị suy giảm AUC nhiều hơn các lực lượng khác trong giai đoạn 2023–2025.

### Supplementary Evaluation: January–June 2026

Phần mở rộng năm 2026 sử dụng dữ liệu sơ bộ trong sáu tháng đầu năm, được trình bày riêng và không thay thế kết quả nghiên cứu chính giai đoạn 2021–2025.

- HistGradientBoosting đạt ROC-AUC khoảng **0.718**.
- CITL khoảng **+0.030**, cho thấy mô hình có xu hướng dự đoán xác suất rủi ro cao hơn tỷ lệ quan sát.
- Kết quả so sánh cập nhật mô hình và các nhóm lực lượng còn mang tính khám phá.

---

## 5. Hạn chế nghiên cứu (Limitations)

- Nhãn mức độ nghiêm trọng là nhãn hành chính do cảnh sát ghi nhận.
- STATS19 chỉ bao gồm các vụ va chạm gây thương tích được báo cáo.
- Nghiên cứu có ba năm kiểm tra theo thời gian.
- Thực nghiệm so sánh cập nhật mô hình sử dụng một seed.
- Một số đặc trưng về phương tiện và nạn nhân chỉ được ghi nhận sau khi vụ va chạm xảy ra.
- Các kết quả về IBRS là phân tích quan sát, không chứng minh quan hệ nhân quả.
- Dữ liệu năm 2026 là dữ liệu sơ bộ và có thể được DfT điều chỉnh.

Xem paper để biết đầy đủ các giới hạn và thảo luận nghiên cứu.

---

## 6. Cấu trúc thư mục dự án (Repository Layout)

```text
STATS19_ML_GROUP5/
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── STATS19_MODEL_2026.ipynb
│   └── README.md
│
├── results/
│   ├── tables/
│   ├── figures/
│   └── README.md
│
├── paper/
│   ├── paper.pdf
│   ├── paper.docx
│   └── README.md
│
└── demo/
    ├── Gradio_Demo.py
    ├── Colab_Demo.ipynb
    ├── requirements.txt
    └── README.md
```

---

## 7. Cài đặt (Installation)

Cài đặt các thư viện cần thiết:

```bash
pip install -r requirements.txt
```

Môi trường chạy notebook đã lưu output sử dụng Python 3.13, scikit-learn 1.6.1, pandas 2.2.3 và numpy 2.4.6.

## 8. Chạy Research Notebook

Mở notebook `notebooks/STATS19_MODEL_2026.ipynb` bằng Google Colab.

Đặt các file dữ liệu cần thiết trong thư mục Google Drive:

```text
MyDrive/stats19/
```

Sau đó chạy các cell theo thứ tự trong notebook.

Notebook bao gồm quy trình từ tiền xử lý dữ liệu, xây dựng đặc trưng, huấn luyện mô hình đến đánh giá theo thời gian và xuất kết quả nghiên cứu.

## 9. Chạy Interactive Demo

Di chuyển đến thư mục demo:

```bash
cd demo
```

Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

Khởi chạy ứng dụng:

```bash
python Gradio_Demo.py
```



