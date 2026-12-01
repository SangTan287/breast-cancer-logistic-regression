import numpy as np


class LogisticRegressionGD:
    """
    Mô hình Hồi quy Logistic (Logistic Regression) cài đặt từ gốc bằng NumPy,
    tối ưu hàm mất mát Binary Cross-Entropy (kèm điều chuẩn L2) bằng Batch Gradient Descent.
    """

    def __init__(self, learning_rate=0.1, epochs=2000, l2_lambda=0.1):
        self.lr = learning_rate
        self.epochs = epochs
        self.l2_lambda = l2_lambda
        self.w = None
        self.b = 0.0
        self.loss_history = []
        self.acc_history = []

    @staticmethod
    def sigmoid(z):
        """Hàm kích hoạt Sigmoid: g(z) = 1 / (1 + e^(-z)) ánh xạ z vào khoảng (0, 1)."""
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def compute_loss(self, y_hat, y):
        """Hàm chi phí Binary Cross-Entropy (BCE) kết hợp điều chuẩn L2."""
        m = len(y)
        eps = 1e-15
        y_hat = np.clip(y_hat, eps, 1.0 - eps)
        bce = -(1.0 / m) * np.sum(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat))
        l2_term = (self.l2_lambda / (2.0 * m)) * np.sum(self.w ** 2)
        return bce + l2_term

    def compute_gradients(self, X, y, y_hat):
        """Tính đạo hàm riêng dw và db theo thuật toán Batch Gradient Descent."""
        m = len(y)
        error = y_hat - y
        dw = (1.0 / m) * np.dot(X.T, error) + (self.l2_lambda / m) * self.w
        db = (1.0 / m) * np.sum(error)
        return dw, db

    def fit(self, X, y):
        """Huấn luyện mô hình bằng vòng lặp cập nhật đồng thời tham số w và b."""
        n_features = X.shape[1]
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        self.loss_history = []
        self.acc_history = []

        for _ in range(self.epochs):
            # 1. Tính xác suất dự đoán y_hat = sigmoid(X * w + b)
            y_hat = self.sigmoid(np.dot(X, self.w) + self.b)

            # 2. Ghi nhận hàm mất mát và độ chính xác trên tập huấn luyện
            loss = self.compute_loss(y_hat, y)
            acc = np.mean((y_hat >= 0.5).astype(int) == y)
            self.loss_history.append(loss)
            self.acc_history.append(acc)

            # 3. Tính đạo hàm và cập nhật đồng thời (Simultaneous Update)
            dw, db = self.compute_gradients(X, y, y_hat)
            self.w = self.w - self.lr * dw
            self.b = self.b - self.lr * db

        return self

    def predict_proba(self, X):
        """Dự đoán xác suất mẫu thuộc lớp Ác tính P(y = 1 | x; w, b)."""
        return self.sigmoid(np.dot(X, self.w) + self.b)

    def predict(self, X, threshold=0.5):
        """Phân loại nhãn nhị phân {0, 1} theo ngưỡng quyết định (mặc định 0.5)."""
        return (self.predict_proba(X) >= threshold).astype(int)
