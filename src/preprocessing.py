import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]

FEATURE_NAMES = (
    [f"{c}_mean" for c in BASE_FEATURES]
    + [f"{c}_se" for c in BASE_FEATURES]
    + [f"{c}_worst" for c in BASE_FEATURES]
)


def load_wdbc_dataset(filepath="data/wdbc.data"):
    """Đọc bộ dữ liệu UCI Breast Cancer Wisconsin (Diagnostic) gồm 569 mẫu, 30 đặc trưng."""
    columns = ["id", "diagnosis"] + FEATURE_NAMES
    df = pd.read_csv(filepath, header=None, names=columns)
    # Mã hóa nhãn nhị phân: Lành tính (Benign - B) = 0, Ác tính (Malignant - M) = 1
    df["label"] = df["diagnosis"].map({"B": 0, "M": 1})
    return df


def prepare_train_test(df, test_size=0.2, random_state=42):
    """Chia dữ liệu tỉ lệ 8:2 có phân tầng (stratify) và chuẩn hóa Z-score theo tập Train."""
    X = df[FEATURE_NAMES].values.astype(np.float64)
    y = df["label"].values.astype(np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Chỉ tính mean và std trên tập Train để chống rò rỉ dữ liệu (Data Leakage)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled, y_train, y_test, mean, std
