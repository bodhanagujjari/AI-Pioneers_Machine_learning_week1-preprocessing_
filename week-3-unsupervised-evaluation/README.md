# Week 3 – Unsupervised Learning & Model Evaluation
### AI Pioneers Internship (Machine Learning)

## Overview
Part A: K-Means and Hierarchical clustering on the Titanic dataset (unsupervised, no target label used), with PCA for visualization.
Part B: Model evaluation on a Random Forest classifier using 5-fold cross-validation, GridSearchCV hyperparameter tuning, confusion matrix, precision/recall/F1, and ROC-AUC.

## Files
- `week3_unsupervised_evaluation.py` — main script (both parts)
- `titanic_cleaned.csv` — input dataset (from Week 1)
- `titanic_clustered.csv` — dataset with cluster labels added
- `clustering_plots.png` — elbow method, silhouette scores, PCA scatter, dendrogram
- `evaluation_plots.png` — confusion matrix + ROC curve for the tuned model

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
python week3_unsupervised_evaluation.py
```

## Result
Best K by silhouette score: 2. Tuned Random Forest (GridSearchCV): max_depth=10, min_samples_split=5, n_estimators=300 — F1=0.719, ROC-AUC=0.846 on the test set.
