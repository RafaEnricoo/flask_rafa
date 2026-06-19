from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Pastikan file model.pkl dan scaler.pkl berada di folder yang sama dengan app.py
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

model_names = ['Decision Tree', 'SVC']

@app.route('/')
def index():
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    # Menangkap seluruh data inputan dari form HTML
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'BloodPressure': int(request.form['blood_pressure']),
        'SkinThickness': int(request.form['skin_thickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['diabetes_pedigree_function']),
        'Age': int(request.form['age'])
    }
    
    # Konversi ke DataFrame dengan index=[0] untuk menghindari scalar error
    df = pd.DataFrame(data, index=[0])
    X_scaled = scaler.transform(df)
    
    # Menentukan model berdasarkan pilihan user di dropdown
    selected_model_name = request.form['model_name']
    model_idx = model_names.index(selected_model_name)
    clf = model[model_idx]
    
    # Melakukan prediksi menggunakan model pilihan
    y_pred = clf.predict(X_scaled)
    prediction = 'Diabetic' if int(y_pred[0]) == 1 else 'Non-Diabetic'
    
    return render_template('index.html', model_names=model_names, prediction=prediction, form_data=data, selected_model=selected_model_name)

if __name__ == '__main__':
    app.run(debug=True)