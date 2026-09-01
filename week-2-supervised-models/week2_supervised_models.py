"""
Week 2 Task - Supervised Machine Learning Models
AI Pioneers Internship (Machine Learning)

Using the cleaned Titanic dataset from Week 1 to train and compare
supervised classification models predicting passenger survival.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

sns.set_style("whitegrid")

# ---------------------------------------------------------
# STEP 1: LOAD THE CLEANED DATASET (from Week 1)
# ---------------------------------------------------------
df = pd.read_csv("titanic_cleaned.csv")
print("=" * 60)
print("STEP 1: LOAD CLEANED DATA")
print("=" * 60)
print("Shape:", df.shape)
print(df.head())

# ---------------------------------------------------------
# STEP 2: SPLIT FEATURES / TARGET AND TRAIN/TEST
# ---------------------------------------------------------
X = df.drop(columns=["Survived"])
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n" + "=" * 60)
print("STEP 2: TRAIN/TEST SPLIT")
print("=" * 60)
print("Train shape:", X_train.shape, " Test shape:", X_test.shape)

# ---------------------------------------------------------
# STEP 3: TRAIN MULTIPLE MODELS
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
}

results = []
conf_matrices = {}

print("\n" + "=" * 60)
print("STEP 3 & 4: TRAINING + EVALUATION")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    conf_matrices[name] = cm

    results.append({
        "Model": name, "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1-Score": f1
    })

    print(f"\n--- {name} ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("Confusion Matrix:\n", cm)

results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)

print("\n" + "=" * 60)
print("STEP 5: MODEL COMPARISON TABLE")
print("=" * 60)
print(results_df.to_string(index=False))

results_df.to_csv("model_comparison.csv", index=False)

# ---------------------------------------------------------
# STEP 6: VISUAL COMPARISON
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

results_melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
sns.barplot(data=results_melted, x="Model", y="Score", hue="Metric", ax=axes[0])
axes[0].set_title("Model Comparison Across Metrics")
axes[0].set_ylim(0, 1)
axes[0].tick_params(axis="x", rotation=20)

best_model_name = results_df.iloc[0]["Model"]
sns.heatmap(conf_matrices[best_model_name], annot=True, fmt="d", cmap="Blues", ax=axes[1])
axes[1].set_title(f"Confusion Matrix — {best_model_name} (best)")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("model_comparison_plots.png", dpi=150)
print("\nComparison plots saved as model_comparison_plots.png")

# ---------------------------------------------------------
# STEP 7: FEATURE IMPORTANCE (Random Forest)
# ---------------------------------------------------------
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
print("Feature importance plot saved as feature_importance.png")
print("\nTop features:\n", importances)

print("\n" + "=" * 60)
print(f"BEST MODEL: {best_model_name} (Accuracy: {results_df.iloc[0]['Accuracy']:.4f})")
print("=" * 60)
