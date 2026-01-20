# Loan Eligibility Prediction System

Beginner-friendly Machine Learning project that predicts whether a loan is **Approved** or **Not Approved** from applicant details.

## Project Structure
- `data/raw/loan_data.csv` → place your dataset here
- `src/train.py` → trains and saves the best model pipeline
- `src/predict.py` → predicts approval for one applicant record
- `models/` → saved model pipeline (`best_model_pipeline.joblib`)
- `outputs/` → metrics and confusion matrices

## Setup (VS Code)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Add Dataset
Place your CSV file at:
```
data/raw/loan_data.csv
```
Expected target column: `Loan_Status` (values `Y`/`N`).

## Train
```bash
python -m src.train
```

## Predict (single applicant)
```bash
python -m src.predict
```

## Notes
If your dataset column names differ from the common Kaggle loan dataset, update `TARGET_COL` in `src/config.py` and the sample input dict in `src/predict.py`.
