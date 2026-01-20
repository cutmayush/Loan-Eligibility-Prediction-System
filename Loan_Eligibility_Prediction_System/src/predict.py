import joblib
import pandas as pd

from src.config import MODEL_DIR

MODEL_PATH = MODEL_DIR / "best_model_pipeline.joblib"


def predict_one(applicant_dict: dict) -> str:
    pipe = joblib.load(MODEL_PATH)
    X = pd.DataFrame([applicant_dict])
    pred = pipe.predict(X)[0]
    return "Approved" if int(pred) == 1 else "Not Approved"


if __name__ == "__main__":
    sample = {
        "Loan_ID": "LP001999",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 1500,
        "LoanAmount": 120,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Gender": "Male",
        "Education": "Graduate",
        "Married": "Yes",
        "Property_Area": "Urban",
        "Dependents": "0",
        "Self_Employed": "No",
    }

    print("Prediction:", predict_one(sample))
