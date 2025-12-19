# Quantum Kernel Estimation (QKE) + SVM với Qiskit — Dataset Pima Indians Diabetes

Project hoàn chỉnh để:
1) Load **dataset thực tế Pima Indians Diabetes** (CSV/XLSX)  
2) Tiền xử lý (scale + xử lý "invalid zero" theo thông lệ dataset Pima)  
3) Tính **quantum kernel** bằng `FidelityQuantumKernel` (Qiskit Machine Learning)  
4) Train **SVM kernel='precomputed'** và lưu kết quả

Dataset Pima trên Kaggle thường có các cột:
`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome` citeturn0search1turn0search0

## Cấu trúc
- `src/qke_svm/data/file_dataset.py`: đọc `.csv` / `.xlsx` và tách train/test
- `src/qke_svm/quantum/`: feature map + quantum kernel
- `src/qke_svm/models/`: SVM (precomputed kernel)
- `src/qke_svm/pipeline.py`: pipeline end-to-end
- `configs/pima.yaml`: cấu hình chạy với dataset Pima (file)
- `outputs/`: cache kernel + kết quả chạy

## Cài đặt
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
# hoặc: pip install -e .
```

## Chuẩn bị dataset
Tải từ Kaggle rồi đặt file ngay thư mục project, ví dụ:
- `dataset.csv` hoặc `dataset.xlsx`

Sau đó sửa `configs/pima.yaml`:
- `dataset.path: "dataset.csv"` (hoặc `"dataset.xlsx"`)

## Chạy
```bash
qke-svm --config configs/pima.yaml
```

Kết quả được lưu trong `outputs/runs/.../` gồm:
- `classification_report.txt`
- `confusion_matrix.npy` và `confusion_matrix.png`
- `config.json`

## Gợi ý để chạy nhanh
Vì **số qubit = n_features**, nên hãy để:
- `dataset.n_features: 3 hoặc 4`
- `quantum.reps: 1 hoặc 2`
- `quantum.shots: 256..1024`

**Tip:** Nhiều bài báo/EDA cho Pima thường thấy 3 feature mạnh là `Glucose, BMI, Age` citeturn0search8  
Bạn có thể set:
```yaml
dataset:
  feature_cols: ["Glucose", "BMI", "Age"]
  n_features: 3
```
