# Customer Churn Classifier

Logistic regression trained by full-batch gradient descent, implemented from
scratch with NumPy (no scikit-learn), including class weighting for the
imbalanced churn label and a from-scratch ROC-AUC (Mann-Whitney rank
statistic with tie handling).

## Approach

- **Data (synthetic):** 5,000 simulated telecom-style customers in
  `src/data.py`; churn follows a known logit (tenure and two-year contracts
  protect, support calls, late payments and month-to-month contracts raise
  risk) plus unobserved heterogeneity. **Not** real customer data.
  Test churn rate: 35.1%.
- **Features:** tenure, charges, support/late-payment counts, usage,
  contract and service flags, plus derived charges-per-GB,
  support-calls-per-year and new-customer interactions. Standardised using
  training statistics only; stratified split preserves the churn rate.
- **Class weighting:** balanced weights make each class contribute equally
  to the log loss, so the model does not learn to mostly predict "stay".
- **Threshold:** chosen by maximising F1 on training scores
  (threshold = 0.49), then applied to test.

## Results (held-out test, n=1249)

| Model | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| Class-weighted, chosen threshold | 0.8136 | 0.592 | 0.788 | 0.676 | 0.735 |
| Class-weighted, threshold 0.5 | 0.8136 | 0.599 | 0.776 | 0.676 | 0.739 |
| Unweighted, threshold 0.5 | 0.8138 | 0.687 | 0.571 | 0.623 | 0.758 |

Confusion counts at the chosen threshold: TP=345, FP=238,
TN=573, FN=93. Full detail in `results.json`.

Largest standardised coefficients (positive = more churn risk):

| Feature | Coefficient |
|---|---|
| tenure_months | -0.606 |
| monthly_charges | +0.562 |
| contract_month_to_month | +0.539 |
| support_calls | +0.476 |
| total_charges | -0.451 |
| late_payments | +0.427 |

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests     # unit tests
```

## Limitations

- Synthetic data with a logistic ground truth flatters logistic regression;
  real churn has non-linear effects, seasonality and label delay.
- The F1-optimal threshold treats false alarms and missed churners as
  equally costly; a retention campaign should set the threshold from
  intervention cost vs. saved revenue instead.
- No calibration check or temporal validation: in production, train on an
  earlier window and test on a later one to catch drift.
