from flask import Flask, render_template, request, jsonify
from model_utils import load_model, make_feature_vector

app = Flask(__name__)


@app.route('/')
def index():
    # Load metrics for display
    try:
        _, features, metrics, best_name = load_model()
    except Exception:
        features, metrics, best_name = [], {}, None
    return render_template('index.html', features=features, metrics=metrics, best_name=best_name)


# ✅ Allow both GET (for testing) and POST (for actual predictions)
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        pipe, features, _, _ = load_model()
        x = make_feature_vector(request.form, features)
        y_pred = pipe.predict(x)[0]
        return jsonify({
            'pred_100k': round(float(y_pred), 3),
            'pred_dollars': round(float(y_pred) * 100000, 2)
        })
    else:
        # Just a simple response if someone visits /predict directly
        return jsonify({"message": "Send a POST request with form data to get predictions."})


# ✅ This will now return only the graphs snippet (not a full page)
@app.route('/visualize')
def visualize():
    return render_template('visualize.html')  # <-- This should contain only graphs, no full layout


if __name__ == '__main__':
    app.run(debug=True)
