# Homework 3: Survival Analysis (DS 223 Marketing Analytics)

Churn analysis of 1,000 telecom subscribers: parametric AFT models, Customer Lifetime Value and a retention budget.

## Files
- `survival_analysis.ipynb`: code, results and report
- `telco.csv`: data
- `clv_per_customer.csv`: CLV for every subscriber (created by the notebook)
- `requirements.txt`: Python packages

## Run
Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook survival_analysis.ipynb
```

## Main result
The final model is a Log-Normal AFT with age, years at address, marital status, voice, internet and customer category.
The suggested ceiling for the annual retention budget is about 133,000 AMD (assumptions are stated in the notebook).
