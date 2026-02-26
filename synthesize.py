import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime, timedelta

fake = Faker()
np.random.seed(42)

N = 100_000

# ---------------------------------------------------
# 1. Static Distributions
# ---------------------------------------------------

tier1 = ["Bangalore", "Chennai", "Mumbai", "Hyderabad"]
tier2 = ["Coimbatore", "Pune", "Ahmedabad", "Jaipur"]
tier3 = ["Madurai", "Vizag", "Surat", "Lucknow"]

city_choices = (
    np.random.choice(tier1, int(N * 0.45)).tolist() +
    np.random.choice(tier2, int(N * 0.35)).tolist() +
    np.random.choice(tier3, N - int(N * 0.8)).tolist()
)
np.random.shuffle(city_choices)

def income_by_city(city):
    if city in tier1:
        return np.random.choice(["Low", "Medium", "High"], p=[0.2, 0.5, 0.3])
    elif city in tier2:
        return np.random.choice(["Low", "Medium", "High"], p=[0.35, 0.5, 0.15])
    else:
        return np.random.choice(["Low", "Medium", "High"], p=[0.5, 0.4, 0.1])

# ---------------------------------------------------
# 2. Generate Core Fields
# ---------------------------------------------------

data = []
today = datetime.today()

for i in range(N):

    customer_id = f"CUST{i+1:06d}"
    age = np.random.choice(
        range(18, 60),
        p=np.concatenate([
            np.repeat(0.25/8, 8),   # 18-25
            np.repeat(0.35/10, 10), # 26-35
            np.repeat(0.25/10, 10), # 36-45
            np.repeat(0.15/14, 14)  # 46-59
        ])
    )

    city = city_choices[i]
    income_band = income_by_city(city)

    signup_days_ago = np.random.randint(30, 1500)
    signup_date = today - timedelta(days=int(signup_days_ago))
    tenure_months = signup_days_ago // 30

    # Subscription type correlated with income
    if income_band == "High":
        subscription_type = np.random.choice(["Basic", "Premium"], p=[0.3, 0.7])
    elif income_band == "Medium":
        subscription_type = np.random.choice(["Basic", "Premium"], p=[0.6, 0.4])
    else:
        subscription_type = np.random.choice(["Basic", "Premium"], p=[0.85, 0.15])

    contract_type = np.random.choice(["Monthly", "Annual"], p=[0.7, 0.3])
    auto_renew_enabled = np.random.choice([0, 1], p=[0.35, 0.65])

    # ---------------------------------------------------
    # Spend correlated with income + subscription
    # ---------------------------------------------------

    base_spend = {
        "Low": np.random.normal(800, 200),
        "Medium": np.random.normal(2000, 500),
        "High": np.random.normal(5000, 1000)
    }[income_band]

    if subscription_type == "Premium":
        base_spend *= 1.4

    avg_monthly_spend = max(300, base_spend)
    total_spend = avg_monthly_spend * tenure_months

    number_of_transactions_last_3m = max(
        1, int(np.random.normal(avg_monthly_spend / 700, 2))
    )

    days_since_last_purchase = np.random.randint(1, 180)

    # ---------------------------------------------------
    # Engagement
    # ---------------------------------------------------

    login_frequency_last_30d = max(
        0, int(np.random.normal(12 if subscription_type=="Premium" else 8, 4))
    )

    avg_session_duration_minutes = max(
        3, np.random.normal(10 + login_frequency_last_30d*0.5, 5)
    )

    # ---------------------------------------------------
    # Support Behavior
    # ---------------------------------------------------

    support_tickets_count = np.random.poisson(1.2)
    avg_resolution_time = max(1, np.random.normal(24 + support_tickets_count*4, 8))

    csat_score = np.clip(
        np.random.normal(4 - (support_tickets_count * 0.4), 0.8),
        1, 5
    )

    refund_count = np.random.binomial(3, 0.1 if income_band=="High" else 0.2)
    discount_usage_rate = np.clip(
        np.random.normal(0.2 if income_band=="High" else 0.4, 0.15),
        0, 1
    )

    # ---------------------------------------------------
    # Trend Simulation
    # ---------------------------------------------------

    spend_drop_percentage_3m = np.clip(
        np.random.normal(10 + refund_count*5, 15),
        -20, 80
    )

    login_drop_percentage_3m = np.clip(
        np.random.normal(5 + support_tickets_count*4, 20),
        -20, 80
    )

    # ---------------------------------------------------
    # Multi-Factor Churn Score
    # ---------------------------------------------------

    risk_score = 0

    risk_score += (spend_drop_percentage_3m > 30) * 1
    risk_score += (login_drop_percentage_3m > 40) * 1
    risk_score += (csat_score < 3) * 1
    risk_score += (support_tickets_count >= 3) * 1
    risk_score += (days_since_last_purchase > 90) * 1
    risk_score += (auto_renew_enabled == 0) * 1
    risk_score += (contract_type == "Monthly") * 1

    churn_probability = 1 / (1 + np.exp(-0.8 * (risk_score - 3)))

    churn_flag = np.random.binomial(1, churn_probability)

    data.append([
        customer_id, age, city, income_band, signup_date.date(),
        tenure_months, subscription_type, contract_type,
        auto_renew_enabled, avg_monthly_spend, total_spend,
        number_of_transactions_last_3m, days_since_last_purchase,
        login_frequency_last_30d, avg_session_duration_minutes,
        support_tickets_count, avg_resolution_time, csat_score,
        refund_count, discount_usage_rate,
        spend_drop_percentage_3m, login_drop_percentage_3m,
        churn_flag
    ])

# ---------------------------------------------------
# Create DataFrame
# ---------------------------------------------------

columns = [
    "customer_id","age","city","income_band","signup_date",
    "tenure_months","subscription_type","contract_type",
    "auto_renew_enabled","avg_monthly_spend","total_spend",
    "number_of_transactions_last_3m","days_since_last_purchase",
    "login_frequency_last_30d","avg_session_duration_minutes",
    "support_tickets_count","avg_resolution_time","csat_score",
    "refund_count","discount_usage_rate",
    "spend_drop_percentage_3m","login_drop_percentage_3m",
    "churn_flag"
]

df = pd.DataFrame(data, columns=columns)

print("Churn Rate:", df["churn_flag"].mean())
df.to_csv("realistic_churn_100k.csv", index=False)
