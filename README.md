# Churn Binary Classification End-to-End Project

This project provides a full binary classification workflow for customer churn:

- Data preparation and preprocessing (numeric + categorical)
- Multiple model training and comparison
- Performance analysis with saved visualizations
- Model artifact creation for deployment
- Flask deployment with both web UI and REST endpoints

## 1) Install dependencies

```bash
pip install -r requirements.txt
```

## 2) Train and evaluate models

### Option A: Notebook workflow (recommended for learning + visuals)

Open and run all cells in:

`churn_binary_classification_workflow.ipynb`

The notebook includes:

- preprocessing and data preparation
- model creation with multiple algorithms
- model comparison with charts
- model artifact creation for deployment

It generates the same deployment artifacts used by the Flask app.

### Option B: Script workflow (quick run)

```bash
python train_churn_models.py
```

This creates:

- `artifacts/churn_model.joblib` (best model pipeline)
- `artifacts/model_metadata.json` (schema and model details)
- `artifacts/model_metrics.csv` (comparison metrics)
- `artifacts/analysis_report.json` (binary classification concepts + summary)
- `artifacts/visuals/*.png` (class distribution, ROC, confusion matrix, etc.)

## 3) Start Flask app

```bash
python app.py
```

Open:

- Web UI: `http://127.0.0.1:5000/`
- Health: `GET /health`

## 4) REST endpoints

### Predict JSON

`POST /api/predict`

Sample body:

```json
{
  "age": 30,
  "city": "Hyderabad",
  "income_band": "Medium",
  "tenure_months": 12,
  "subscription_type": "Premium",
  "contract_type": "Monthly",
  "auto_renew_enabled": 1,
  "avg_monthly_spend": 2000,
  "total_spend": 24000,
  "number_of_transactions_last_3m": 3,
  "days_since_last_purchase": 50,
  "login_frequency_last_30d": 12,
  "avg_session_duration_minutes": 15,
  "support_tickets_count": 1,
  "avg_resolution_time": 24,
  "csat_score": 4.2,
  "refund_count": 0,
  "discount_usage_rate": 0.25,
  "spend_drop_percentage_3m": 10,
  "login_drop_percentage_3m": 12
}
```

Response includes:

- predicted class
- churn probability
- base64 probability chart

### Predict chart only

`POST /api/predict-plot` returns `image/png`.
