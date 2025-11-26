import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load the saved stuff
model = joblib.load("../models/logreg_raw.pkl")
y_pred = np.load("../models/y_pred_raw.npy")
y_test = np.load("../models/y_test.npy")


# =====================
# Plot the coefficients
# =====================

def plot_coefficients(model, class_labels):
    W = model.coef_  # shape: (num_classes, 784)

    fig, axes = plt.subplots(4, 6, figsize=(12, 8))
    axes = axes.ravel()

    for i in range(len(class_labels)):
        ax = axes[i]
        weight_image = W[i].reshape(28, 28)
        ax.imshow(weight_image, cmap="coolwarm")
        ax.set_title(f"Class {class_labels[i]}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# class labels = 0..23
labels = list(range(model.coef_.shape[0]))
plot_coefficients(model, labels)

# ========================
# Plot confusion matrix
# ========================

from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, cmap="viridis")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()


plot_confusion_matrix(y_test, y_pred)
