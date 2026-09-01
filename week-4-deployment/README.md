# Week 4 – AI Project Deployment & Capstone
### AI Pioneers Internship (Machine Learning)

## Overview
End-to-end deployment of the Titanic survival model as a Flask web application. Takes passenger details as input and returns a live survival prediction, either through a simple HTML form or a JSON API endpoint.

## Files
- `train_model.py` — trains the final Random Forest model (using the best hyperparameters found via GridSearchCV in Week 3) and serializes it with joblib
- `app.py` — Flask application with 3 routes: home page, form submission handler, and JSON API
- `templates/index.html` — the prediction form's front-end
- `titanic_cleaned.csv` — input dataset (from Week 1)
- `titanic_model.joblib` — the trained, serialized model
- `model_columns.joblib` — saved column order the model expects (keeps predictions consistent)

## How to run

```bash
pip install flask pandas scikit-learn joblib
python train_model.py      # trains and saves the model (only needed once)
python app.py               # starts the web server on http://localhost:5000
```

Then open `http://localhost:5000` in a browser to use the form, or call the API directly:

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass":3,"sex":"male","age":22,"sibsp":1,"parch":0,"fare":7.25,"embarked":"S"}'
```

Response:
```json
{"survived": 0, "label": "Did not survive", "probability": 0.3877}
```

## Result
Final model: Random Forest (n_estimators=300, max_depth=10, min_samples_split=5) — 79.3% test accuracy. Deployed as a working REST API + browser form, verified end-to-end with live predictions.
