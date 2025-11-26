# src/logreg_pca.py

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# =============================
# LOAD THE DATA
# =============================
train_df = pd.read_csv("../data/sign_mnist_train.csv")
test_df = pd.read_csv("../data/sign_mnist_test.csv")

X_train = train_df.iloc[:, 1:].values  # 784 pixel features
y_train = train_df.iloc[:, 0].values

X_test = test_df.iloc[:, 1:].values
y_test = test_df.iloc[:, 0].values

# =============================
# STANDARDIZE
# =============================
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

# =============================
# DEFINE LOGISTIC REGRESSION
# =============================
logreg = LogisticRegression(
    solver="lbfgs",
    max_iter=1000,
)

# Regularization strengths to try (ℓ2)
param_grid = {
    "C": np.logspace(-3, 3, 7)   # 1e-3 … 1e3
}

# Stratified K-fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# =============================
# PART 1 — FULL FEATURE SET (784 dims)
# =============================
print("===== Training Logistic Regression on RAW 784 features =====")

grid_raw = GridSearchCV(logreg, param_grid, cv=cv, n_jobs=-1, verbose=2)
grid_raw.fit(X_train_std, y_train)

print("Best C:", grid_raw.best_params_)

# Evaluate on test set
y_pred_raw = grid_raw.predict(X_test_std)
acc_raw = accuracy_score(y_test, y_pred_raw)

print("\nTest Accuracy (Full 784 features):", acc_raw)
print(classification_report(y_test, y_pred_raw))


# =============================
# PART 2 — PCA REDUCED FEATURES
# =============================
print("\n===== Training PCA + Logistic Regression =====")

# Try several PCA dimensions
pca_dims = [50, 100, 150, 200, 300]

results = {}

for d in pca_dims:
    print(f"\n--- PCA = {d} components ---")

    pca = PCA(n_components=d)
    X_train_pca = pca.fit_transform(X_train_std)
    X_test_pca = pca.transform(X_test_std)

    grid_pca = GridSearchCV(logreg, param_grid, cv=cv, n_jobs=-1, verbose=0)
    grid_pca.fit(X_train_pca, y_train)

    y_pred_pca = grid_pca.predict(X_test_pca)
    acc_pca = accuracy_score(y_test, y_pred_pca)

    print(f"Best C: {grid_pca.best_params_} | Test Accuracy: {acc_pca}")

    results[d] = acc_pca

    # >>> SAVE MODELS HERE
    joblib.dump(grid_pca.best_estimator_, f"../models/logreg_pca_{d}.pkl")
    joblib.dump(pca, f"../models/pca_{d}.pkl")

# =============================
# SUMMARY OUTPUT
# =============================
print("\n===== PCA vs Accuracy =====")
for d, acc in results.items():
    print(f"PCA {d} → Accuracy: {acc:.4f}")



# Save raw model
joblib.dump(grid_raw.best_estimator_, "../models/logreg_raw.pkl")

# Save PCA models if you want
# joblib.dump(grid_pca.best_estimator_, f"../models/logreg_pca_{d}.pkl")

# Save predictions
np.save("../models/y_pred_raw.npy", y_pred_raw)
np.save("../models/y_test.npy", y_test)
