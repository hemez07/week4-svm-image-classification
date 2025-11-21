import argparse
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize
import itertools
import os


def load_features(path):
    data = np.load(path)
    return data["X"], data["y"]


# ---------------------------
# CONFUSION MATRIX PLOT
# ---------------------------
def plot_confusion_matrix(cm, class_names, out_path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j, i, cm[i, j],
            horizontalalignment="center",
            color="white" if cm[i, j] > thresh else "black"
        )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.show()


# ---------------------------
# ROC CURVE PLOT (NO WARNINGS)
# ---------------------------
def plot_roc_curves(model, X_test, y_test, class_names, out_path):
    n_classes = len(class_names)

    # Binarize labels
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    # --- Use trained model directly ---
    try:
        y_score = model.decision_function(X_test)
    except AttributeError:
        raise ValueError("Model does not support decision_function (needed for ROC).")

    # If binary (rare in this assignment)
    if len(y_score.shape) == 1:
        y_score = y_score.reshape(-1, 1)

    plt.figure(figsize=(7, 6))

    # Plot ROC curve for each class
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC = {roc_auc:.2f})")

    # Chance line
    plt.plot([0, 1], [0, 1], "k--")

    plt.title("ROC Curves (One-vs-Rest)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.show()


# ---------------------------
# MAIN
# ---------------------------
def main(model_path, test_features_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    print("\nLoading model...")
    model = joblib.load(model_path)

    print("Loading test features...")
    X_test, y_test = load_features(test_features_path)

    print("Predicting...")
    y_pred = model.predict(X_test)

    # ---------------------------
    # METRICS
    # ---------------------------
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro")
    rec = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")

    print("\n===== Metrics =====")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\n===== Classification Report =====")
    print(classification_report(y_test, y_pred))

    # ---------------------------
    # CONFUSION MATRIX
    # ---------------------------
    cm = confusion_matrix(y_test, y_pred)
    class_names = ["buildings", "forest", "sea"]

    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)

    # ---------------------------
    # ROC CURVES
    # ---------------------------
    roc_path = os.path.join(out_dir, "roc_curve.png")
    plot_roc_curves(model, X_test, y_test, class_names, roc_path)

    print(f"\nSaved results to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test-features", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    main(args.model, args.test_features, args.out_dir)
