# Breast Cancer Wisconsin Diagnostic — Logistic Regression

Báo cáo cuối kỳ môn **Kỹ thuật phần mềm và ứng dụng** — Viện Công nghệ Thông tin và Điện, Điện tử, **Trường Đại học Giao thông Vận tải TP. Hồ Chí Minh (UTH)**.

- **Đề tài 03:** Phân loại khối u vú trên tập dữ liệu *UCI Breast Cancer Wisconsin (Diagnostic)* bằng thuật toán Hồi quy Logistic (*Logistic Regression*).
- **Nhóm thực hiện:** Nhóm 2

| STT | Họ và tên sinh viên | Mã số sinh viên | Vai trò |
| :---: | :--- | :---: | :---: |
| 1 | **Nguyễn Bảo Chấn** | `051207019943` | **Nhóm trưởng** |
| 2 | Đỗ Hải Nam Phương | `079207040231` | Thành viên |
| 3 | Lê Đức Mỹ Nghĩa | `051207019756` | Thành viên |
| 4 | Tô Công Lực | `058206001923` | Thành viên |
| 5 | Lê Trường Tuấn Tú | | Thành viên |
| 6 | Nguyễn Quốc Tấn Sang | `042207014350` | Thành viên |

---

## 1. Cấu trúc dự án

```text
├── data/
│   ├── wdbc.data                      # Dữ liệu gốc UCI (569 mẫu, 32 cột)
│   └── wdbc.names                     # Tài liệu mô tả đặc trưng gốc từ UCI
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # Đọc dữ liệu, chia tập phân tầng 80:20, chuẩn hóa Z-score
│   ├── logistic_regression.py         # Cài đặt Logistic Regression từ gốc bằng NumPy (Sigmoid + BCE + GD)
│   └── evaluate.py                    # Tính chỉ số đánh giá (TP, TN, FP, FN, ROC-AUC) & xuất biểu đồ
├── results/
│   ├── cv_tuning.csv                  # Kết quả 5-Fold Stratified Cross-Validation trên tập Train
│   ├── metrics_comparison.csv         # Bảng đối chiếu Custom NumPy GD và Scikit-Learn trên tập Test
│   └── top10_features.csv             # Top 10 đặc trưng nhân tế bào có trọng số |w| lớn nhất
├── images/
│   ├── 1_class_distribution.png       # Phân bố nhãn Lành tính (0) và Ác tính (1)
│   ├── 2_training_convergence.png     # Quá trình hội tụ BCE Loss và Train Accuracy (2000 epochs)
│   ├── 3_confusion_matrix_and_roc.png # Ma trận nhầm lẫn và đường cong ROC trên tập Test
│   └── 4_top_features.png             # Trọng số hồi quy chuẩn hóa của 10 đặc trưng quan trọng nhất
├── main.py                            # Kịch bản chạy toàn bộ pipeline thực nghiệm
└── requirements.txt                   # Danh sách thư viện Python cần thiết
```

---

## 2. Phương pháp tiếp cận

1. **Tiền xử lý chống rò rỉ dữ liệu (*Zero Data Leakage*):** Chia phân tầng (*Stratified Split*) tỉ lệ `80:20` (`455` mẫu Train, `114` mẫu Test) và chỉ ước lượng tham số chuẩn hóa Z-score ($\mu, \sigma$) trên tập huấn luyện.
2. **Hiểu bản chất thuật toán:** Tự cài đặt `LogisticRegressionGD` thuần `NumPy` với hàm kích hoạt Sigmoid $g(z) = \frac{1}{1 + e^{-z}}$, hàm chi phí Binary Cross-Entropy kèm điều chuẩn $L_2$, và cập nhật đồng thời tham số bằng *Batch Gradient Descent* (`lr = 0.1`, `epochs = 2000`).
3. **Kiểm định chéo & đối chiếu chuẩn:** Dùng *5-Fold Stratified Cross-Validation* trên tập Train để kiểm định siêu tham số và đối chiếu độc lập với thư viện chuẩn `scikit-learn` trên tập Test.

---

## 3. Kết quả thực nghiệm trên tập Kiểm tra (`N = 114`)

| Mô hình | Accuracy | Precision | Recall (Độ nhạy) | Specificity | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom Logistic Regression (NumPy GD)** | **97.37%** | **97.56%** | **95.24%** | **98.61%** | **96.39%** | **99.64%** |
| Scikit-Learn `LogisticRegression` | 96.49% | 97.50% | 92.86% | 98.61% | 95.12% | 99.60% |

- Ma trận nhầm lẫn của mô hình tự cài đặt trên tập Test (`114` mẫu): `TN = 71`, `FP = 1`, `FN = 2`, `TP = 40` (dự đoán chính xác `111/114` bệnh nhân).

---

## 4. Hướng dẫn cài đặt và chạy chương trình

```bash
pip install -r requirements.txt
python3 main.py
```

*(Mặc định khi chạy `python3 main.py`, chương trình sẽ in báo cáo chi tiết ra màn hình, lưu bảng số liệu vào `results/`, xuất 4 biểu đồ vào `images/` và hiển thị trực tiếp cửa sổ đồ thị. Dùng `python3 main.py --no-show` nếu chạy trên môi trường không giao diện).*
