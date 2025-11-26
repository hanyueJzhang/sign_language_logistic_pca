import numpy as np
import pandas as pd
import joblib
import os
from time import time

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# =================================================
# Ensure output folders exist
# =================================================
os.makedirs("../models", exist_ok=True)
os.makedirs("../results", exist_ok=True)

# =================================================
# Load dataset
# =================================================
train_df = pd.read_csv("../data/sign_mnist_train.csv")
test_df  = pd.read_csv("../data/sign_mnist_test.csv")

X_train = train_df.iloc[:, 1:].values  # (N, 784)
y_train = train_df.iloc[:, 0].values
X_test  = test_df.iloc[:, 1:].values
y_test  = test_df.iloc[:, 0].values

# =================================================
# Padding function (zero padding)
# New image size: (28 + 2*pad)^2
# =================================================
def pad_images(X, pad=2):
    X_imgs = X.reshape(-1, 28, 28)
    X_padded = np.pad(X_imgs, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    return X_padded.reshape(X_padded.shape[0], -1)

pad = 2
X_train_pad = pad_images(X_train, pad)
X_test_pad  = pad_images(X_test , pad)

print("Original dims:", X_train.shape[1])
print("Padded dims:",  X_train_pad.shape[1])

# =================================================
# Standardization
# =================================================
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train_pad)
X_test_std  = scaler.transform(X_test_pad)

# =================================================
# Logistic Regression Settings
# =================================================
logreg = LogisticRegression(
    solver="lbfgs",
    max_iter=2000,
    n_jobs=-1
)

param_grid = {"C": np.logspace(-3, 3, 7)}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# =================================================
# PART 1 — Baseline Logistic Regression (on padded 1024 dims)
# =================================================
print("\n===== BASELINE LOGISTIC REGRESSION (padded) =====")
start = time()

grid_raw = GridSearchCV(logreg, param_grid, cv=cv, n_jobs=-1, verbose=2)
grid_raw.fit(X_train_std, y_train)

raw_time = time() - start
y_pred_raw = grid_raw.predict(X_test_std)
raw_acc = accuracy_score(y_test, y_pred_raw)

print("\nBaseline Best C:", grid_raw.best_params_)
print("Baseline Accuracy:", raw_acc)
print(classification_report(y_test, y_pred_raw))

# Save model
joblib.dump(grid_raw.best_estimator_, "../models/logreg_padded_baseline.pkl")

# Save results
pd.DataFrame({
    "model": ["baseline_padded"],
    "accuracy": [raw_acc],
    "train_time_sec": [raw_time],
    "dims": [X_train_std.shape[1]]
}).to_csv("../results/logreg_padded_baseline.csv", index=False)

# =================================================
# PART 2 — PCA + Logistic Regression
# =================================================
pca_dims = [50, 100, 150, 200, 300, 400, 500]
pca_results = []

print("\n===== PCA + LOGISTIC REGRESSION (padded) =====")

for d in pca_dims:
    print(f"\n--- PCA = {d} components ---")
    start = time()

    # PCA transform
    pca = PCA(n_components=d)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca  = pca.transform(X_test_std)

    # Grid search LR
    grid_pca = GridSearchCV(logreg, param_grid, cv=cv, n_jobs=-1, verbose=0)
    grid_pca.fit(X_train_pca, y_train)

    # Evaluate
    y_pred = grid_pca.predict(X_test_pca)
    acc = accuracy_score(y_test, y_pred)
    runtime = time() - start

    print(f"Best C: {grid_pca.best_params_} | Test Acc: {acc:.4f} | Time: {runtime:.2f}s")

    # Save model + PCA transformer
    joblib.dump(grid_pca.best_estimator_, f"../models/logreg_padded_pca_{d}.pkl")
    joblib.dump(pca,                      f"../models/pca_padded_{d}.pkl")

    # Log result
    pca_results.append([d, acc, runtime])

# Save PCA results to CSV
df_results = pd.DataFrame(pca_results, columns=["dims", "accuracy", "train_time_sec"])
df_results.to_csv("../results/logreg_padded_pca_results.csv", index=False)

print("\n===== FINISHED =====")
print(df_results)
