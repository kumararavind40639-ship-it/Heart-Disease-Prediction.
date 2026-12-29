
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load the trained ML model
MODEL_PATH = "HEART_STROKE_MODEL.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# Features used during model training
FEATURES = [
    "Gender",
    "age",
    "education",
    "currentSmoker",
    "cigsPerDay",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get input values from HTML form
        patient_data = {
            "Gender": int(request.form["Gender"]),
            "age": float(request.form["age"]),
            "education": int(request.form["education"]),
            "currentSmoker": int(request.form["currentSmoker"]),
            "cigsPerDay": float(request.form["cigsPerDay"]),
            "BPMeds": int(request.form["BPMeds"]),
            "prevalentStroke": int(request.form["prevalentStroke"]),
            "prevalentHyp": int(request.form["prevalentHyp"]),
            "diabetes": int(request.form["diabetes"]),
            "totChol": float(request.form["totChol"]),
            "sysBP": float(request.form["sysBP"]),
            "diaBP": float(request.form["diaBP"]),
            "BMI": float(request.form["BMI"]),
            "heartRate": float(request.form["heartRate"]),
            "glucose": float(request.form["glucose"])
        }

        # Convert input into DataFrame
        input_data = pd.DataFrame(
            [patient_data],
            columns=FEATURES
        )

        # Match the original model feature order
        model_columns = getattr(
            model, "feature_names_in_", None
        )

        if model_columns is not None:
            if set(model_columns) != set(FEATURES):
                raise ValueError(
                    "Input features do not match model training features."
                )

            input_data = input_data[list(model_columns)]

        # Make prediction
        prediction_result = model.predict(input_data)[0]

        # Display result
        if prediction_result == 1:
            prediction = "Stroke Class Predicted"
        else:
            prediction = "Non-Stroke Class Predicted"

        return render_template(
            "index.html",
            prediction=prediction
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=f"Prediction Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
