# Credit Card Fraud Detection (Beginner-Friendly)

This simple Python project walks through a complete, beginner-friendly pipeline for credit card fraud detection using `pandas`, `numpy`, `scikit-learn`, and `matplotlib`.

## Project Structure

```text
requirements.txt
dataset/
  fraudTrain.csv
src/
  data_cleaning.py
  eda.py
  train_model.py
  utils.py
outputs/
  eda/
  metrics/
  models/
```

## Steps Covered

- Data loading
- Data cleaning (drop duplicates, fill missing values)
- Exploratory Data Analysis (EDA) plots
- Handling class imbalance (via `class_weight='balanced'`)
- Model training (Logistic Regression and Random Forest)
- Evaluation (accuracy, precision, recall, F1-score, confusion matrix)

## Setup

1. Create and activate a Python environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Place the dataset file at `dataset/fraudTrain.csv` and run:

```bash
python -m src.train_model
```

## Outputs

- EDA figures saved under `outputs/eda`
- Confusion matrices saved under `outputs/metrics`
- Trained models saved under `outputs/models`

## Notes

- The script expects a binary target column named `is_fraud` (commonly found in `fraudTrain.csv`). If your dataset uses `Class` instead, the code will automatically detect it.
- Feature engineering is intentionally simple for clarity (e.g., `hour` from timestamp, `amount_log`).
