# Loan Default Prediction

End-to-end machine learning pipeline for predicting borrower default risk using loan applicant and credit data. The project covers data cleaning, exploratory analysis, feature engineering, class imbalance handling, model training, hyperparameter tuning, and interpretability with SHAP.

## Overview

Loan default prediction is a core credit risk modeling task in the financial industry. This project builds a full pipeline that:

- Explores and visualizes borrower and loan characteristics
- Cleans and preprocesses raw tabular data
- Engineers domain-specific risk features (loan-to-income, loan-to-value, credit score bands)
- Handles class imbalance with SMOTE
- Trains and compares multiple classifiers
- Tunes the best-performing model
- Explains predictions with SHAP

## Models

| Model | Description |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Random Forest | Bagged ensemble of decision trees |
| XGBoost | Gradient-boosted trees |
| LightGBM | Gradient-boosted trees, leaf-wise growth |
| XGBoost (Tuned) | Grid-search optimized final model |

## Project Structure

```
loan-default-prediction/
├── data/                          # Raw and processed data (not tracked in git)
├── notebooks/
│   └── loan_default_prediction.ipynb
├── models/                        # Saved model artifacts
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/loan-default-prediction.git
cd loan-default-prediction
pip install -r requirements.txt
```

## Usage

1. Place your loan dataset CSV file inside the `data/` directory.
2. Launch the notebook:

```bash
jupyter notebook notebooks/loan_default_prediction.ipynb
```

3. Run all cells sequentially to reproduce the full pipeline: EDA → preprocessing → feature engineering → model training → evaluation → interpretability.

## Methodology

- **Preprocessing:** missing value imputation, outlier capping at the 1st/99th percentiles, categorical encoding
- **Feature Engineering:** loan-to-income ratio, loan-to-value ratio, credit score banding
- **Imbalance Handling:** SMOTE oversampling on the training set
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC
- **Interpretability:** feature importance rankings and SHAP summary plots

## Results

The tuned XGBoost model achieved the strongest performance across ROC-AUC and PR-AUC among all evaluated models. Credit score, loan-to-value ratio, loan-to-income ratio, and interest rate were identified as the most influential predictors of default.

## Tech Stack

- Python 3.10
- pandas, NumPy
- scikit-learn
- XGBoost, LightGBM
- imbalanced-learn (SMOTE)
- SHAP
- matplotlib, seaborn

## Next Steps

- Cost-sensitive threshold optimization
- Probability calibration (Platt scaling / isotonic regression)
- Deployment as a REST scoring API

## License

This project is released under the MIT License.
