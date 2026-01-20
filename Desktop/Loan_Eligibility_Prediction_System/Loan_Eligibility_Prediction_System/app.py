from flask import Flask, request, render_template
import joblib
import pandas as pd
from src.config import MODEL_DIR

app = Flask(__name__)

MODEL_PATH = MODEL_DIR / "best_model_pipeline.joblib"
model = joblib.load(MODEL_PATH)

@app.route('/', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        # Get form data
        applicant_data = {
            'Loan_ID': request.form['loan_id'],
            'Gender': request.form['gender'],
            'Married': request.form['married'],
            'Dependents': request.form['dependents'],
            'Education': request.form['education'],
            'Self_Employed': request.form['self_employed'],
            'ApplicantIncome': float(request.form['applicant_income']),
            'CoapplicantIncome': float(request.form['coapplicant_income']),
            'LoanAmount': float(request.form['loan_amount']),
            'Loan_Amount_Term': float(request.form['loan_amount_term']),
            'Credit_History': int(request.form['credit_history']),
            'Property_Area': request.form['property_area']
        }

        # Make prediction
        X = pd.DataFrame([applicant_data])
        prediction = model.predict(X)[0]
        result = "Approved" if int(prediction) == 1 else "Not Approved"

        return render_template('result.html', prediction=result, data=applicant_data)

    return render_template('form.html')

if __name__ == '__main__':
    app.run(debug=True)
