# Telco Customer Churn Prediction

End-to-end machine learning pipeline for predicting customer churn on the Telco Customer Churn dataset using `scikit-learn`.

## Project Overview

Customer churn represents a direct revenue loss for subscription and telecom businesses. This project builds a clean, reproducible training pipeline that preprocesses numerical and categorical features without data leakage, compares candidate classification models, inspects top churn drivers, and serializes the selected pipeline for reuse.

## Project Structure

```text
telco-customer-churn/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   └── churn_model.joblib
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Methodology & Pipeline

- **Data Cleaning & Target Mapping**: `TotalCharges` is coerced to numeric (handling blank entries as missing values), `customerID` is dropped, and `Churn` is mapped to binary (`Yes` -> `1`, `No` -> `0`).
- **Stratified Train / Test Split**: Splits data `80/20` (`test_size=0.2`, `random_state=42`, `stratify=y`) prior to fitting transformers or models to prevent data leakage.
- **Preprocessing (`ColumnTransformer`)**:
  - **Numerical (`tenure`, `MonthlyCharges`, `TotalCharges`)**: Median imputation (`SimpleImputer`) followed by feature scaling (`StandardScaler`).
  - **Categorical**: One-hot encoding (`OneHotEncoder(handle_unknown="ignore")`).

## Model Comparison (`threshold = 0.35`)

Evaluated across `LogisticRegression`, `RandomForestClassifier`, and `GradientBoostingClassifier` using a lower decision threshold (`0.35`) to prioritize recall on churners (`class 1`):

| Model | ROC-AUC | Precision (1) | Recall (1) | F1 (1) |
| :--- | :---: | :---: | :---: | :---: |
| `LogisticRegression` | 0.8414 | 0.4478 | 0.9064 | 0.5995 |
| `RandomForest` | 0.8208 | 0.4951 | 0.8048 | 0.6130 |
| `GradientBoosting` | **0.8434** | **0.5626** | 0.7086 | **0.6272** |

### Selected Model & Key Drivers

`GradientBoostingClassifier` is selected as the final pipeline (`models/churn_model.joblib`) because it achieves the highest **ROC-AUC (`0.8434`)** and **F1 (`0.6272`)** while maintaining stronger precision (`0.5626`) than the alternatives.

Top churn predictors from `GradientBoosting` feature importances:
- `Contract_Month-to-month` (strongest driver)
- `tenure`
- `InternetService_Fiber optic`, `TotalCharges`, `MonthlyCharges`
- `OnlineSecurity_No`, `PaymentMethod_Electronic check`, `TechSupport_No`

## Setup & Usage

1. Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the training and evaluation pipeline:

```bash
python src/train.py
```

