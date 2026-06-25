from flask import (
    Flask,
    request,
    jsonify,
    render_template
)

import joblib
import numpy as np

app = Flask(__name__)

# =====================================
# LOAD MODEL
# =====================================
model = joblib.load('model/diabetes_model.pkl')
scaler = joblib.load('model/scaler.pkl')
medians = joblib.load('model/medians.pkl')

# =====================================
# HALAMAN UTAMA
# =====================================
@app.route('/')
def home():
    return render_template('index.html')


# =====================================
# PREDIKSI
# =====================================
@app.route('/predict', methods=['POST'])
def predict():

    data = request.get_json()

    required_fields = [
        'Pregnancies',
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI',
        'DiabetesPedigreeFunction',
        'Age'
    ]

    # Validasi field
    for field in required_fields:
        if field not in data:
            return jsonify({
                'error': f'{field} wajib diisi'
            }), 400

    try:
        input_data = np.array([[
            float(data['Pregnancies']),
            float(data['Glucose']),
            float(data['BloodPressure']),
            float(data['SkinThickness']),
            float(data['Insulin']),
            float(data['BMI']),
            float(data['DiabetesPedigreeFunction']),
            float(data['Age'])
        ]])

    except ValueError:
        return jsonify({
            'error': 'Input harus berupa angka.'
        }), 400

    # =====================================
    # PREPROCESSING SAMA SEPERTI TRAINING
    # =====================================

    if input_data[0][1] == 0:
        input_data[0][1] = medians['Glucose']

    if input_data[0][2] == 0:
        input_data[0][2] = medians['BloodPressure']

    if input_data[0][3] == 0:
        input_data[0][3] = medians['SkinThickness']

    if input_data[0][4] == 0:
        input_data[0][4] = medians['Insulin']

    if input_data[0][5] == 0:
        input_data[0][5] = medians['BMI']

    # Standardisasi
    input_data = scaler.transform(input_data)

    # Prediksi
    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0]

    prob_diabetes = round(
        float(probability[1]) * 100,
        2
    )

    prob_tidak = round(
        float(probability[0]) * 100,
        2
    )

    return jsonify({
        "prediction": int(prediction),
        "status":
            "Berisiko Diabetes"
            if prediction == 1
            else "Tidak Berisiko Diabetes",

        "probability_diabetes":
            prob_diabetes,

        "probability_not_diabetes":
            prob_tidak
    })


# =====================================
# RUN
# =====================================
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)