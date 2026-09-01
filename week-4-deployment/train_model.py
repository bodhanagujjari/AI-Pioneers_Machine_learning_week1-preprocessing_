"""
Week 4 Task - AI Project Deployment & Capstone
AI Pioneers Internship (Machine Learning)

train_model.py: trains the final model (using the best hyperparameters
found via GridSearchCV in Week 3) and serializes it with joblib so the
Flask app can load it without retraining every time.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ---------------------------------------------------------
# STEP 1: LOAD THE CLEANED DATASET (from Week 1)
# ---------------------------------------------------------
df = pd.read_csv("titanic_cleaned.csv")
X = df.drop(columns=["Survived"])
y = df["Survived"]

print("Features used:", list(X.columns))

# ---------------------------------------------------------
# STEP 2: TRAIN/TEST SPLIT
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------
# STEP 3: TRAIN FINAL MODEL
# (using the best hyperparameters found in Week 3's GridSearchCV)
# ---------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_split=5, random_state=42
)
model.fit(X_train, y_train)

# ---------------------------------------------------------
# STEP 4: EVALUATE
# ---------------------------------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------------------------------------------------
# STEP 5: SERIALIZE THE MODEL (joblib)
# ---------------------------------------------------------
joblib.dump(model, "titanic_model.joblib")
joblib.dump(list(X.columns), "model_columns.joblib")
print("\nModel saved as titanic_model.joblib")
print("Column order saved as model_columns.joblib")
