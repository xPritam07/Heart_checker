from flask import render_template, request, redirect, url_for
from app import app
from tensorflow.keras.models import load_model
import joblib
import numpy as np


# Import your SQLAlchemy db and model
from models.model import db, Prediction  # Make sure correct path if different

@app.route('/', methods=['GET', 'POST'])
def home_page():
    if request.method == 'GET':
        return render_template('/home_page.html')
    else:
        # Load model and scaler
        model = load_model('heart_disease_prediction.h5')
        scaler = joblib.load('scaler.joblib')

        # Collect input
        raw_data = {
            'age': float(request.form['age']),
            'sex': float(request.form['sex']),
            'cp': float(request.form['cp']),
            'trestbps': float(request.form['trestbps']),
            'chol': float(request.form['chol']),
            'fbs': float(request.form['fbs']),
            'restecg': float(request.form['restecg']),
            'thalach': float(request.form['thalach']),
            'exang': float(request.form['exang']),
            'oldpeak': float(request.form['oldpeak']),
            'slope': float(request.form['slope']),
            'ca': float(request.form['ca']),
            'thal': float(request.form['thal'])
        }

        # Preprocessing
        scaling_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        passthrough_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

        scaled_values = scaler.transform([[raw_data[col] for col in scaling_cols]])
        passthrough_values = np.array([[raw_data[col] for col in passthrough_cols]])
        final_input = np.concatenate([scaled_values, passthrough_values], axis=1)

        # Prediction
        prediction = model.predict(final_input)

        # Round prediction to 2 decimal places
        rounded_prediction = round(float(prediction[0]), 2)  # if prediction is like [0.7345]
        percentage_prediction = round(float(prediction[0])*1000000,2)

        # Store in Database
        new_pred = Prediction(prediction=percentage_prediction)
        db.session.add(new_pred)
        db.session.commit()

        # Render result
        return redirect(url_for('result_page'))

@app.route('/back')
def go_back():
    return redirect(url_for('home_page'))

@app.route('/result')
def result_page():
    latest_prediction = Prediction.query.order_by(Prediction.id.desc()).first()
    return render_template('/result_page.html', prediction = latest_prediction)
