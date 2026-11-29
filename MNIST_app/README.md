
# MNIST Digit Recognition (LeNet + Streamlit)

Ứng dụng web nhận diện chữ số viết tay (0–9) xây dựng bằng **PyTorch** (kiến trúc mạng tích chập **LeNet**) và giao diện tương tác **Streamlit**.

## Tính năng chính
* **Vẽ chữ số trực tiếp:** Bảng vẽ tương tác (`streamlit-drawable-canvas`) cho phép vẽ tự do trên nền đen, tự động cắt gọn, căn giữa theo chuẩn MNIST (`28x28`) và dự đoán theo thời gian thực.
* **Tải ảnh lên:** Hỗ trợ nhận diện từ tệp ảnh định dạng `PNG`, `JPG`, `JPEG`.
* **Trực quan hóa xác suất:** Hiển thị nhãn dự đoán kèm độ tự tin (%) và phân phối xác suất cho cả 10 chữ số (0–9).

## Kiến trúc mô hình
Mô hình `LeNetClassifier` được huấn luyện trên bộ dữ liệu **MNIST**:
* **Conv1:** `1 -> 6` channels, kernel `5x5`, padding `'same'`, `AvgPool2d(2)`, `ReLU`
* **Conv2:** `6 -> 16` channels, kernel `5x5`, `AvgPool2d(2)`, `ReLU`
* **Classifier:** `Flatten` -> `Linear(400, 120)` -> `Linear(120, 84)` -> `Linear(84, 10)`
* **Tiền xử lý:** Grayscale, Resize `(28, 28)`, chuẩn hóa với `mean=[0.1307]`, `std=[0.3081]`.

## Cấu trúc thư mục
```text
├── app_mnist.py        # Mã nguồn ứng dụng web Streamlit
├── lenet_model.pt      # Trọng số mô hình LeNet đã huấn luyện
├── requirements.txt    # Danh sách thư viện phụ thuộc
├── pyproject.toml      # Cấu hình hỗ trợ Streamlit custom component
└── README.md
```

## Hướng dẫn cài đặt và chạy

1. **Clone repository:**
   ```bash
   git clone https://github.com/tranhathu07/Project.git
   cd MNIST_app
Linux / macOS:
```text
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Windows (PowerShell):
```text

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Khởi chạy ứng dụng web:
```text
python3 -m streamlit run app_mnist.py
```
Mở trình duyệt tại địa chỉ http://localhost:8501.