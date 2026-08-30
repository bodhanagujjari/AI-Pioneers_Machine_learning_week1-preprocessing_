# Week 2 – Supervised Machine Learning Models
### AI Pioneers Internship (Machine Learning)

## Overview
Trained and compared four supervised classification models on the cleaned Titanic dataset (from Week 1) to predict passenger survival: Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors.

## Files
- `week2_supervised_models.py` — main training + evaluation script
- `titanic_cleaned.csv` — input dataset (output of Week 1 preprocessing)
- `model_comparison.csv` — accuracy/precision/recall/F1 for each model
- `model_comparison_plots.png` — bar chart comparison + confusion matrix of best model
- `feature_importance.png` — Random Forest feature importance chart

## Steps performed
1. Load cleaned dataset
2. Train/test split (80/20, stratified)
3. Train 4 models: Logistic Regression, Decision Tree, Random Forest, KNN
4. Evaluate with Accuracy, Precision, Recall, F1-Score
5. Compare models visually with bar charts + confusion matrix
6. Extract feature importance from Random Forest

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python week2_supervised_models.py
```

## Result
Decision Tree and Random Forest performed best, both at ~82.1% accuracy on the test set. Fare, Sex, and Age were the most important predictive features.
