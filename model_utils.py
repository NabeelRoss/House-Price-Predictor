import os
import joblib
import numpy as np

BEST_MODEL_PATH = os.path.join("models", "best_model.joblib")


def load_model():
    """Load the trained model and metadata."""
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {BEST_MODEL_PATH}")
    data = joblib.load(BEST_MODEL_PATH)
    return (
        data['pipeline'],
        data['features'],
        data['metrics'],
        data['best'],
    )


def make_feature_vector(form_data, features):
    """Convert form inputs into a feature vector for prediction."""
    values = []
    for f in features:
        val = form_data.get(f, 0)
        try:
            val = float(val)
        except ValueError:
            val = 0.0
        values.append(val)
    return np.array(values).reshape(1, -1)
