"""
Week 4 Task - AI Project Deployment & Capstone
AI Pioneers Internship (Machine Learning)

app.py: Flask application serving the trained Titanic survival model.
- GET  /              -> simple HTML form to test predictions in a browser
- POST /predict       -> HTML form submission, renders the result on the page
- POST /api/predict   -> JSON API endpoint for programmatic use (Postman, curl, etc.)
"""

from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model and the exact column order it expects
model = joblib.load("titanic_model.joblib")
model_columns = joblib.load("model_columns.joblib")


def build_feature_row(data):
    """
    Takes a dict of raw form/JSON input and turns it into a single-row
    DataFrame with columns in the exact order the model was trained on.
    """
    pclass = int(data.get("pclass"))
    sex = 1 if str(data.get("sex")).lower() in ("male", "1") else 0
    age = float(data.get("age"))
    sibsp = int(data.get("sibsp"))
    parch = int(data.get("parch"))
    fare = float(data.get("fare"))
    embarked = str(data.get("embarked", "S")).upper()

    embarked_q = 1 if embarked == "Q" else 0
    embarked_s = 1 if embarked == "S" else 0

    row = {
        "Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
        "Parch": parch, "Fare": fare, "Embarked_Q": embarked_q,
        "Embarked_S": embarked_s,
    }
    return pd.DataFrame([row])[model_columns]


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", prediction=None)


@app.route("/predict", methods=["POST"])
def predict_form():
    """Handles the HTML form submission and re-renders the page with a result."""
    try:
        X_new = build_feature_row(request.form)
        pred = int(model.predict(X_new)[0])
        proba = float(model.predict_proba(X_new)[0][1])
        result = {
            "survived": pred,
            "label": "Survived" if pred == 1 else "Did not survive",
            "probability": round(proba * 100, 1),
        }
        return render_template("index.html", prediction=result)
    except Exception as e:
        return render_template("index.html", prediction=None, error=str(e))


@app.route("/api/predict", methods=["POST"])
def predict_api():
    """JSON API endpoint. Example body:
    {"pclass": 3, "sex": "male", "age": 22, "sibsp": 1,
     "parch": 0, "fare": 7.25, "embarked": "S"}
    """
    data = request.get_json(force=True)
    try:
        X_new = build_feature_row(data)
        pred = int(model.predict(X_new)[0])
        proba = float(model.predict_proba(X_new)[0][1])
        return jsonify({
            "survived": pred,
            "label": "Survived" if pred == 1 else "Did not survive",
            "probability": round(proba, 4),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
