"""
Week 3 Task - Unsupervised Learning & Model Evaluation
AI Pioneers Internship (Machine Learning)

Part A: Clustering (K-Means + Hierarchical) on the Titanic dataset
Part B: Model Evaluation techniques (cross-validation, confusion matrix,
        precision/recall/F1/ROC-AUC, hyperparameter tuning) on a
        classification model
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    roc_curve, roc_auc_score
)

sns.set_style("whitegrid")

# ===========================================================
# PART A: CLUSTERING
# ===========================================================
df = pd.read_csv("titanic_cleaned.csv")
X_cluster = df.drop(columns=["Survived"])  # cluster on features only, unsupervised

print("=" * 60)
print("PART A - STEP 1: LOAD DATA FOR CLUSTERING")
print("=" * 60)
print("Shape:", X_cluster.shape)

# ---- Step 2: Find optimal K using the Elbow Method ----
inertias = []
sil_scores = []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_cluster)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_cluster, labels))

print("\n" + "=" * 60)
print("PART A - STEP 2: ELBOW METHOD + SILHOUETTE SCORES")
print("=" * 60)
for k, inertia, sil in zip(K_range, inertias, sil_scores):
    print(f"K={k}: Inertia={inertia:.1f}, Silhouette={sil:.4f}")

best_k = K_range[int(np.argmax(sil_scores))]
print(f"\nBest K by silhouette score: {best_k}")

# ---- Step 3: Final K-Means with best K ----
kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["KMeans_Cluster"] = kmeans_final.fit_predict(X_cluster)

# ---- Step 4: Hierarchical Clustering ----
hier = AgglomerativeClustering(n_clusters=best_k)
df["Hierarchical_Cluster"] = hier.fit_predict(X_cluster)

print("\n" + "=" * 60)
print("PART A - STEP 3/4: CLUSTERING DONE")
print("=" * 60)
print("KMeans cluster counts:\n", df["KMeans_Cluster"].value_counts())
print("\nHierarchical cluster counts:\n", df["Hierarchical_Cluster"].value_counts())

# ---- Step 5: Dimensionality Reduction for visualization ----
pca = PCA(n_components=2)
components = pca.fit_transform(X_cluster)
df["PCA1"], df["PCA2"] = components[:, 0], components[:, 1]

print(f"\nPCA explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance captured by 2 components: {pca.explained_variance_ratio_.sum():.2%}")

# ---- Step 6: Plots ----
fig, axes = plt.subplots(2, 2, figsize=(13, 11))

axes[0, 0].plot(list(K_range), inertias, marker="o")
axes[0, 0].set_title("Elbow Method (Inertia vs K)")
axes[0, 0].set_xlabel("K")
axes[0, 0].set_ylabel("Inertia")

axes[0, 1].plot(list(K_range), sil_scores, marker="o", color="green")
axes[0, 1].set_title("Silhouette Score vs K")
axes[0, 1].set_xlabel("K")
axes[0, 1].set_ylabel("Silhouette Score")

sns.scatterplot(x="PCA1", y="PCA2", hue="KMeans_Cluster", palette="Set2", data=df, ax=axes[1, 0])
axes[1, 0].set_title(f"K-Means Clusters (K={best_k}, PCA-reduced)")

# Dendrogram on a sample (full 891 rows makes it unreadable)
sample = X_cluster.sample(40, random_state=42)
Z = linkage(sample, method="ward")
dendrogram(Z, ax=axes[1, 1])
axes[1, 1].set_title("Hierarchical Clustering Dendrogram (40-row sample)")
axes[1, 1].set_xlabel("Sample index")

plt.tight_layout()
plt.savefig("clustering_plots.png", dpi=150)
print("\nClustering plots saved as clustering_plots.png")

df.drop(columns=["PCA1", "PCA2"]).to_csv("titanic_clustered.csv", index=False)

# ===========================================================
# PART B: MODEL EVALUATION (cross-val, confusion matrix,
#          precision/recall/F1/ROC-AUC, hyperparameter tuning)
# ===========================================================
print("\n\n" + "=" * 60)
print("PART B: MODEL EVALUATION")
print("=" * 60)

X = df.drop(columns=["Survived", "KMeans_Cluster", "Hierarchical_Cluster"])
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Step 1: Cross-validation on default model ----
base_model = RandomForestClassifier(random_state=42)
cv_scores = cross_val_score(base_model, X_train, y_train, cv=5, scoring="accuracy")

print("\n" + "-" * 60)
print("STEP 1: 5-FOLD CROSS-VALIDATION (default Random Forest)")
print("-" * 60)
print("Fold scores:", np.round(cv_scores, 4))
print(f"Mean CV Accuracy: {cv_scores.mean():.4f}  (+/- {cv_scores.std():.4f})")

# ---- Step 2: Hyperparameter tuning with GridSearchCV ----
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
}
grid = GridSearchCV(
    RandomForestClassifier(random_state=42), param_grid, cv=5,
    scoring="f1", n_jobs=-1
)
grid.fit(X_train, y_train)

print("\n" + "-" * 60)
print("STEP 2: HYPERPARAMETER TUNING (GridSearchCV)")
print("-" * 60)
print("Best parameters:", grid.best_params_)
print(f"Best CV F1-score: {grid.best_score_:.4f}")

best_model = grid.best_estimator_

# ---- Step 3: Evaluate tuned model on held-out test set ----
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)
fpr, tpr, _ = roc_curve(y_test, y_proba)

print("\n" + "-" * 60)
print("STEP 3: FINAL TUNED MODEL - TEST SET RESULTS")
print("-" * 60)
print("Confusion Matrix:\n", cm)
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

# ---- Step 4: Plots ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0])
axes[0].set_title("Confusion Matrix (Tuned Random Forest)")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

axes[1].plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})", color="darkorange")
axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve")
axes[1].legend()

plt.tight_layout()
plt.savefig("evaluation_plots.png", dpi=150)
print("\nEvaluation plots saved as evaluation_plots.png")

print("\n" + "=" * 60)
print("WEEK 3 COMPLETE")
print("=" * 60)
