"""
Week 1 Task - Python for Machine Learning & Data Preprocessing
AI Pioneers Internship (Machine Learning)

Dataset: Titanic - Machine Learning from Disaster
Goal: Clean and preprocess the dataset, documenting every step.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

sns.set_style("whitegrid")

# ---------------------------------------------------------
# STEP 1: LOAD THE DATASET
# ---------------------------------------------------------
df = pd.read_csv("titanic.csv")

print("=" * 60)
print("STEP 1: LOAD DATA")
print("=" * 60)
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nColumn info:")
print(df.info())
print("\nStatistical summary:\n", df.describe())

# ---------------------------------------------------------
# STEP 2: IDENTIFY MISSING VALUES
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: MISSING VALUES (before cleaning)")
print("=" * 60)
missing_before = df.isnull().sum()
print(missing_before[missing_before > 0])

# ---------------------------------------------------------
# STEP 3: HANDLE MISSING VALUES
# ---------------------------------------------------------
# Age: numeric, right-skewed -> fill with median (robust to outliers)
df["Age"] = df["Age"].fillna(df["Age"].median())

# Embarked: categorical, only 2 missing -> fill with mode (most frequent port)
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Cabin: ~77% missing -> too sparse to impute meaningfully, so drop the column
df = df.drop(columns=["Cabin"])

print("\n" + "=" * 60)
print("STEP 3: MISSING VALUES (after cleaning)")
print("=" * 60)
print(df.isnull().sum())

# ---------------------------------------------------------
# STEP 4: FEATURE SELECTION
# ---------------------------------------------------------
# Drop columns that carry no predictive signal for survival:
# - PassengerId: just a row index
# - Name: unique per person (raw form has no ML value)
# - Ticket: mostly unique alphanumeric codes, low signal in raw form
drop_cols = ["PassengerId", "Name", "Ticket"]
df = df.drop(columns=drop_cols)

print("\n" + "=" * 60)
print("STEP 4: FEATURE SELECTION")
print("=" * 60)
print("Dropped columns:", drop_cols)
print("Remaining columns:", list(df.columns))

# ---------------------------------------------------------
# STEP 5: ENCODE CATEGORICAL VARIABLES
# ---------------------------------------------------------
# Sex: binary category -> Label Encoding (male=1, female=0 or vice versa)
le_sex = LabelEncoder()
df["Sex"] = le_sex.fit_transform(df["Sex"])

# Embarked: 3 categories, no natural order -> One-Hot Encoding
df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked", drop_first=True)

print("\n" + "=" * 60)
print("STEP 5: ENCODING CATEGORICAL VARIABLES")
print("=" * 60)
print("Sex encoded ->", dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_))))
print("Embarked one-hot columns added:", [c for c in df.columns if "Embarked" in c])
print(df.head())

# ---------------------------------------------------------
# STEP 6: FEATURE SCALING / NORMALIZATION
# ---------------------------------------------------------
num_cols = ["Age", "Fare", "SibSp", "Parch"]
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

print("\n" + "=" * 60)
print("STEP 6: FEATURE SCALING")
print("=" * 60)
print("Scaled columns:", num_cols)
print(df[num_cols].describe())

# ---------------------------------------------------------
# STEP 7: EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Survival count
sns.countplot(x="Survived", data=df, ax=axes[0, 0])
axes[0, 0].set_title("Survival Count (0 = Died, 1 = Survived)")

# Age distribution
sns.histplot(df["Age"], kde=True, ax=axes[0, 1])
axes[0, 1].set_title("Age Distribution (scaled)")

# Correlation heatmap
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 0])
axes[1, 0].set_title("Correlation Heatmap")

# Fare boxplot (outlier check)
sns.boxplot(x=df["Fare"], ax=axes[1, 1])
axes[1, 1].set_title("Fare Boxplot (outlier check)")

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150)
print("\nEDA plots saved as eda_plots.png")

# ---------------------------------------------------------
# STEP 8: SAVE THE CLEANED DATASET
# ---------------------------------------------------------
df.to_csv("titanic_cleaned.csv", index=False)
print("\n" + "=" * 60)
print("STEP 8: CLEANED DATASET SAVED -> titanic_cleaned.csv")
print("=" * 60)
print("Final shape:", df.shape)
print(df.head())
