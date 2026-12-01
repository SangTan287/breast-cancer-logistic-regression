import os
import sys
if os.environ.get("HEADLESS") == "1" or "--no-show" in sys.argv:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.preprocessing import FEATURE_NAMES, load_wdbc_dataset, prepare_train_test
from src.logistic_regression import LogisticRegressionGD
from src.evaluate import compute_classification_metrics, save_all_charts


def cross_validate_l2(X_train, y_train, lambdas=(0.0, 0.5, 1.0, 2.0, 5.0, 10.0)):
    """Dùng 5-Fold Stratified Cross-Validation trên tập Train để chọn hệ số điều chuẩn L2 tối ưu."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_lambda = lambdas[0]
    best_score = (-1.0, -1e9)
    cv_records = []

    for lam in lambdas:
        fold_accs = []
        fold_aucs = []
        for tr_idx, val_idx in skf.split(X_train, y_train):
            clf = LogisticRegressionGD(learning_rate=0.1, epochs=2000, l2_lambda=lam)
            clf.fit(X_train[tr_idx], y_train[tr_idx])
            probs = clf.predict_proba(X_train[val_idx])
            preds = (probs >= 0.5).astype(int)
            fold_accs.append(np.mean(preds == y_train[val_idx]))
            eps = 1e-15
            p_clip = np.clip(probs, eps, 1.0 - eps)
            yv = y_train[val_idx]
            val_bce = -np.mean(yv * np.log(p_clip) + (1.0 - yv) * np.log(1.0 - p_clip))
            fold_aucs.append(-val_bce)
        mean_acc = float(np.mean(fold_accs))
        std_acc = float(np.std(fold_accs))
        mean_neg_bce = float(np.mean(fold_aucs))
        cv_records.append({
            "l2_lambda": lam,
            "cv_acc_mean": mean_acc,
            "cv_acc_std": std_acc,
            "cv_bce_loss": -mean_neg_bce,
        })
        cand = (round(mean_acc, 6), mean_neg_bce)
        if cand > best_score:
            best_score = cand
            best_lambda = lam

    return best_lambda, best_score[0], pd.DataFrame(cv_records)


def main():
    show_plots = not (os.environ.get("HEADLESS") == "1" or "--no-show" in sys.argv)

    # 1. Đọc và tiền xử lý dữ liệu (80% Train = 455 mẫu, 20% Test = 114 mẫu)
    df = load_wdbc_dataset("data/wdbc.data")
    X_train, X_test, y_train, y_test, _, _ = prepare_train_test(df, test_size=0.2, random_state=42)

    print("=== 1. TỔNG QUAN BỘ DỮ LIỆU BREAST CANCER WISCONSIN (WDBC) ===")
    print(f"Tổng số mẫu     : {len(df)} bệnh nhân | Số đặc trưng: {len(FEATURE_NAMES)}")
    print(f"Phân bố nhãn    : Lành tính (B=0) = {(df['label']==0).sum()} | Ác tính (M=1) = {(df['label']==1).sum()}")
    print(f"Tập huấn luyện  : {len(X_train)} mẫu (80%) | Tập kiểm tra: {len(X_test)} mẫu (20%)\n")

    # 2. Chọn tham số điều chuẩn L2 bằng 5-Fold Cross-Validation chỉ trên tập Train
    best_lambda, best_cv_acc, cv_df = cross_validate_l2(X_train, y_train)
    print("=== 2. KẾT QUẢ 5-FOLD CROSS-VALIDATION TRÊN TẬP TRAIN ===")
    for _, row in cv_df.iterrows():
        print(
            f"lambda = {row['l2_lambda']:5.2f} -> CV Accuracy = {row['cv_acc_mean']*100:.2f}% "
            f"(±{row['cv_acc_std']*100:.2f}%) | Val BCE = {row['cv_bce_loss']:.4f}"
        )
    print(f"=> Chọn l2_lambda tối ưu = {best_lambda} (CV Accuracy = {best_cv_acc*100:.2f}%)\n")

    # 3. Huấn luyện mô hình Hồi quy Logistic tự cài đặt (NumPy Batch Gradient Descent)
    custom_model = LogisticRegressionGD(learning_rate=0.1, epochs=2000, l2_lambda=best_lambda)
    custom_model.fit(X_train, y_train)

    print("=== 3. QUÁ TRÌNH HỘI TỤ CỦA BATCH GRADIENT DESCENT (2000 EPOCHS) ===")
    for ep in [1, 100, 500, 1000, 2000]:
        loss_val = custom_model.loss_history[ep - 1]
        acc_val = custom_model.acc_history[ep - 1] * 100
        print(f"Epoch {ep:4d}/2000 | BCE Loss J(w, b) = {loss_val:.4f} | Train Accuracy = {acc_val:.2f}%")
    print()

    # 4. Đối chiếu kiểm chứng với thư viện chuẩn Scikit-Learn LogisticRegression (C=1.0 chuẩn)
    sklearn_model = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    sklearn_model.fit(X_train, y_train)

    # 5. Đánh giá trên tập Kiểm tra độc lập (Test set = 114 mẫu)
    custom_prob = custom_model.predict_proba(X_test)
    custom_pred = custom_model.predict(X_test)
    custom_metrics = compute_classification_metrics(y_test, custom_pred, custom_prob)

    sklearn_prob = sklearn_model.predict_proba(X_test)[:, 1]
    sklearn_pred = sklearn_model.predict(X_test)
    sklearn_metrics = compute_classification_metrics(y_test, sklearn_pred, sklearn_prob)

    print("=== 4. KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM TRA (TEST SET - 114 MẪU) ===")
    summary_rows = []
    for name, m in [("Custom Logistic Regression (NumPy GD)", custom_metrics), ("Scikit-Learn LogisticRegression", sklearn_metrics)]:
        summary_rows.append({
            "Model": name,
            "Accuracy (%)": round(m["Accuracy"] * 100, 2),
            "Precision (%)": round(m["Precision"] * 100, 2),
            "Recall (%)": round(m["Recall"] * 100, 2),
            "Specificity (%)": round(m["Specificity"] * 100, 2),
            "F1_Score (%)": round(m["F1_Score"] * 100, 2),
            "ROC_AUC (%)": round(m["ROC_AUC"] * 100, 2),
            "TN": m["TN"],
            "FP": m["FP"],
            "FN": m["FN"],
            "TP": m["TP"],
        })
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    summary_df.to_csv("results/metrics_comparison.csv", index=False)
    cv_df.to_csv("results/cv_tuning.csv", index=False)

    # Top 10 đặc trưng có trọng số |w| lớn nhất
    top_idx = np.argsort(np.abs(custom_model.w))[::-1][:10]
    top_df = pd.DataFrame({
        "Rank": range(1, 11),
        "Feature": [FEATURE_NAMES[i] for i in top_idx],
        "Weight": [round(float(custom_model.w[i]), 4) for i in top_idx],
        "Abs_Weight": [round(float( abs(custom_model.w[i]) ), 4) for i in top_idx],
    })
    top_df.to_csv("results/top10_features.csv", index=False)
    print("\n=== 5. TOP 10 ĐẶC TRƯNG QUAN TRỌNG NHẤT ===")
    print(top_df.to_string(index=False))

    # 6. Lưu và hiển thị 4 biểu đồ
    save_all_charts(
        y_all=df["label"].values,
        custom_model=custom_model,
        y_test=y_test,
        custom_prob=custom_prob,
        sklearn_prob=sklearn_prob,
        custom_metrics=custom_metrics,
        feature_names=FEATURE_NAMES,
        out_dir="images",
        show_plots=show_plots,
    )
    print("\nĐã lưu kết quả vào results/ và 4 biểu đồ vào images/!")


if __name__ == "__main__":
    main()
