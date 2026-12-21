# Bank Credit Risk Prediction

Predicting customer credit risk from account, enquiry and demographic data.

## What this project does

- Loads customer account, credit-enquiry and demographic tables from MySQL
- Builds customer-level features, including:
  - account summary features and balance-to-credit ratio
  - enquiry counts and amounts over the last 90 and 365 days
  - most frequent enquiry purpose
- Cleans and merges the datasets, encodes categorical variables
- Handles class imbalance with SMOTE
- Trains and compares Random Forest and XGBoost classifiers
- Evaluates with ROC-AUC, Gini, classification metrics and decile analysis
- Examines feature importance, segments customers by predicted risk,
  and saves the final model with joblib

## Result

Holdout performance of the final XGBoost model: **0.614 ROC-AUC** and
**0.228 Gini**.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn,
matplotlib, seaborn, PyMySQL, joblib

## Running it

The notebook expects the source tables in a MySQL database. Database
credentials are not included in this repository. Set them as environment
variables before running:

```bash
export DB_HOST=...
export DB_USER=...
export DB_PASSWORD=...
export DB_NAME=...
```

Then open `bank_good_credit.ipynb` and run the cells in order.

> Note: notebook outputs were cleared before publishing so no customer
> data is shared.
