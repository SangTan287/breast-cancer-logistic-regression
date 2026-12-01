import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve


def compute_classification_metrics(y_true, y_pred, y_prob):
    """Tính trực tiếp các chỉ số đánh giá từ ma trận nhầm lẫn (TP, TN, FP, FN) và ROC-AUC."""
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob))

    cm = np.array([[tn, fp], [fn, tp]])
    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "Confusion_Matrix": cm,
    }


def save_all_charts(
    y_all,
    custom_model,
    y_test,
    custom_prob,
    sklearn_prob,
    custom_metrics,
    feature_names,
    out_dir="images",
    show_plots=True,
):
    """Tạo và lưu 4 biểu đồ phân tích học thuật vào thư mục images/."""
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Times New Roman", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 1. Phân bố nhãn dữ liệu
    plt.figure(figsize=(6.4, 4.2))
    counts = [int(np.sum(y_all == 0)), int(np.sum(y_all == 1))]
    pcts = [c / len(y_all) * 100 for c in counts]
    bars = plt.bar(
        ["Lành tính (Benign, y = 0)", "Ác tính (Malignant, y = 1)"],
        counts,
        color=["#333333", "#888888"],
        edgecolor="black",
        width=0.48,
    )
    for bar, c, p in zip(bars, counts, pcts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            c + 8,
            f"{c} mẫu ({p:.2f}%)",
            ha="center",
            fontsize=10.5,
            fontweight="bold",
        )
    plt.ylim(0, 415)
    plt.ylabel("Số lượng bệnh nhân", fontsize=11)
    plt.title("Phân bố nhãn chẩn đoán trong bộ dữ liệu WDBC (N = 569)", fontsize=12, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "1_class_distribution.png"), dpi=220)
    if not show_plots:
        plt.close()

    # 2. Quá trình hội tụ của hàm mất mát BCE và Accuracy huấn luyện
    fig, ax1 = plt.subplots(figsize=(7.2, 4.3))
    epochs_range = np.arange(1, len(custom_model.loss_history) + 1)
    ax1.plot(epochs_range, custom_model.loss_history, color="#111111", lw=2.0, label="BCE Loss J(w, b)")
    ax1.set_xlabel("Số vòng lặp (Epoch)", fontsize=11)
    ax1.set_ylabel("Hàm chi phí BCE J(w, b)", fontsize=11, color="#111111")
    ax1.grid(linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(
        epochs_range,
        np.array(custom_model.acc_history) * 100,
        color="#666666",
        lw=1.8,
        linestyle="--",
        label="Train Accuracy (%)",
    )
    ax2.set_ylabel("Độ chính xác tập Train (%)", fontsize=11, color="#555555")
    ax2.set_ylim(88, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    plt.title("Quá trình hội tụ của Batch Gradient Descent qua 2000 vòng lặp", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "2_training_convergence.png"), dpi=220)
    if not show_plots:
        plt.close(fig)

    # 3. Ma trận nhầm lẫn & Đường cong ROC trên tập Test (N = 114)
    fig, (ax_cm, ax_roc) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    cm = custom_metrics["Confusion_Matrix"]
    im = ax_cm.imshow(cm, cmap="Greys", vmin=0, vmax=max(cm.max(), 1))
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Lành tính (0)", "Ác tính (1)"])
    ax_cm.set_yticklabels(["Lành tính (0)", "Ác tính (1)"])
    ax_cm.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=10.5)
    ax_cm.set_ylabel("Nhãn thực tế (Actual)", fontsize=10.5)
    ax_cm.set_title("Ma trận nhầm lẫn (Custom NumPy GD)", fontsize=11.5, fontweight="bold")
    labels_tag = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            txt_color = "white" if val > cm.max() * 0.5 else "black"
            ax_cm.text(
                j, i, f"{labels_tag[i][j]} = {val}",
                ha="center", va="center", color=txt_color, fontsize=12, fontweight="bold"
            )
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    fpr_c, tpr_c, _ = roc_curve(y_test, custom_prob)
    fpr_s, tpr_s, _ = roc_curve(y_test, sklearn_prob)
    auc_c = custom_metrics["ROC_AUC"]
    auc_s = roc_auc_score(y_test, sklearn_prob)
    ax_roc.plot(fpr_c, tpr_c, color="#000000", lw=2.2, label=f"Custom NumPy GD (AUC = {auc_c:.4f})")
    ax_roc.plot(fpr_s, tpr_s, color="#777777", lw=1.6, linestyle="--", label=f"Scikit-Learn LR (AUC = {auc_s:.4f})")
    ax_roc.plot([0, 1], [0, 1], color="#AAAAAA", lw=1.0, linestyle=":", label="Ngẫu nhiên (AUC = 0.5000)")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10.5)
    ax_roc.set_ylabel("True Positive Rate (Recall)", fontsize=10.5)
    ax_roc.set_title("Đường cong ROC trên tập Kiểm tra", fontsize=11.5, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=9.5)
    ax_roc.grid(linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "3_confusion_matrix_and_roc.png"), dpi=220)
    if not show_plots:
        plt.close(fig)

    # 4. Top 10 đặc trưng có ảnh hưởng lớn nhất (|w_j|)
    abs_w = np.abs(custom_model.w)
    top_idx = np.argsort(abs_w)[-10:]
    top_names = [feature_names[i] for i in top_idx]
    top_vals = custom_model.w[top_idx]
    bar_colors = ["#222222" if v > 0 else "#999999" for v in top_vals]

    plt.figure(figsize=(7.6, 4.6))
    bars = plt.barh(top_names, top_vals, color=bar_colors, edgecolor="black", height=0.62)
    plt.axvline(0, color="black", lw=1.0)
    for bar, v in zip(bars, top_vals):
        offset = 0.04 if v >= 0 else -0.04
        ha = "left" if v >= 0 else "right"
        plt.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}", va="center", ha=ha, fontsize=9.5, fontweight="bold")
    plt.xlim(min(top_vals.min() - 0.35, -0.5), top_vals.max() + 0.35)
    plt.xlabel("Trọng số hồi quy chuẩn hóa (w > 0: tăng nguy cơ Ác tính)", fontsize=10.5)
    plt.title("Top 10 đặc trưng nhân tế bào ảnh hưởng mạnh nhất đến chẩn đoán", fontsize=11.5, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "4_top_features.png"), dpi=220)
    if not show_plots:
        plt.close()

    if show_plots:
        plt.show()
