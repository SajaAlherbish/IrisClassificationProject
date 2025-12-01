from flask import Flask, request, render_template
import numpy as np
import joblib
import os

app = Flask(__name__)

# Paths to the saved model and scaler (from Phase 1)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")

class_names = ['setosa', 'versicolor', 'virginica']


def _load_artifacts():
    """
    Load the model and scaler from disk.
    If they are missing, raise a clear error message.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        missing = []
        if not os.path.exists(MODEL_PATH):
            missing.append("model.pkl")
        if not os.path.exists(SCALER_PATH):
            missing.append("scaler.pkl")
        raise FileNotFoundError(
            f"Missing file(s): {', '.join(missing)}. "
            f"Please generate them using Student 1’s notebook."
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


# Try loading model and scaler at startup
try:
    model, scaler = _load_artifacts()
    startup_error = None
except Exception as e:
    model = None
    scaler = None
    startup_error = str(e)


def predict_species(features):
    """
    Takes a list of 4 numerical features and returns the predicted species name.
    """
    arr = np.array(features, dtype=np.float32).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    pred_idx = model.predict(arr_scaled)[0]
    return class_names[int(pred_idx)]


@app.route('/')
def home():
    # Pass any startup error to the template (optional to display)
    return render_template('index.html', error=startup_error)


@app.route('/predict', methods=['POST'])
def predict():
    # If model/scaler failed to load, show the error
    if startup_error:
        return render_template(
            'result.html',
            success=False,
            prediction_error=f"Error: {startup_error}" )
    # Read form inputs safely
    try:
        sepal_length = float(request.form.get('sepal_length', '').strip())
        sepal_width  = float(request.form.get('sepal_width', '').strip())
        petal_length = float(request.form.get('petal_length', '').strip())
        petal_width  = float(request.form.get('petal_width', '').strip())
        features = [sepal_length, sepal_width, petal_length, petal_width]
    except Exception as e:
        return render_template(
            'result.html',
            success=False,
            prediction_error=f"Invalid input: {e}" )
    # Make prediction
    try:
        prediction = predict_species(features)
    except Exception as e:
        return render_template(
            'result.html',
            success=False,
            prediction_error=f"Error during prediction: {e}" )

    return render_template(
        'result.html',
        success=True,
        prediction_text=f'The predicted Iris species is {prediction.capitalize()}')


if __name__ == '__main__':
    app.run(debug=True)
