import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
import seaborn as sns

# ========================
# Load data if needed
# ========================
import pandas as pd

train_df = pd.read_csv("../data/sign_mnist_train.csv")
X_train = train_df.iloc[:, 1:].values

# Standardize to match original processing
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)

# ========================
# 1. PCA Explained Variance Plot
# ========================
pca_full = PCA().fit(X_train_std)

plt.figure(figsize=(8,5))
plt.plot(np.cumsum(pca_full.explained_variance_ratio_[:300]))
plt.xlabel("Number of PCA Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance")
plt.grid(True)
plt.show()

# ========================
# 2. PCA Component Heatmaps
# ========================
def plot_pca_components(pca, num=24):
    fig, axes = plt.subplots(4, 6, figsize=(12, 8))
    for i in range(num):
        axes[i//6][i%6].imshow(pca.components_[i].reshape(28, 28), cmap='coolwarm')
        axes[i//6][i%6].set_title(f"PC {i+1}")
        axes[i//6][i%6].axis("off")
    plt.tight_layout()
    plt.show()

pca_200 = PCA(n_components=200).fit(X_train_std)
plot_pca_components(pca_200)

# ========================
# 3. Load PCA Logistic Regression Model and Reconstruct Weights
# ========================

model_pca_200 = joblib.load("../models/logreg_pca_200.pkl")  # adjust if needed

W_pca = model_pca_200.coef_
W_reconstructed = pca_200.inverse_transform(W_pca)

fig, axes = plt.subplots(4, 6, figsize=(12, 8))
for i in range(24):
    axes[i//6][i%6].imshow(W_reconstructed[i].reshape(28, 28), cmap="coolwarm")
    axes[i//6][i%6].set_title(f"Class {i} (PCA recon)")
    axes[i//6][i%6].axis("off")

plt.tight_layout()
plt.show()
