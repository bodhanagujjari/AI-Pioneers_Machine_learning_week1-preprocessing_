# Week 1 – Python for Machine Learning & Data Preprocessing
### AI Pioneers Internship (Machine Learning)

## Overview
This project performs end-to-end data preprocessing on the Titanic dataset — loading, cleaning, handling missing values, feature selection, encoding categorical variables, normalization, and exploratory data analysis (EDA) — using Python, Pandas, NumPy, and Scikit-learn.

## Files
- `week1_preprocessing.py` — main preprocessing script
- `titanic.csv` — raw dataset
- `titanic_cleaned.csv` — cleaned, model-ready output
- `eda_plots.png` — EDA visualizations (survival count, age distribution, correlation heatmap, fare outliers)

## Steps performed
1. Load dataset with pandas, inspect shape/types/summary stats
2. Check missing values
3. Handle missing values (median for Age, mode for Embarked, dropped Cabin)
4. Feature selection (dropped PassengerId, Name, Ticket)
5. Encode categorical variables (Label Encoding for Sex, One-Hot Encoding for Embarked)
6. Feature scaling with StandardScaler
7. Exploratory Data Analysis (count plot, histogram, correlation heatmap, boxplot)
8. Save cleaned dataset

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python week1_preprocessing.py
```

## Output
`titanic_cleaned.csv` — 891 rows × 9 columns, fully numeric, no missing values, ready for model training (Week 2).
