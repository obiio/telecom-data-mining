# create_models.py  ← Copy ALL of this
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
import pickle

print("Loading data...")
df = pd.read_csv("nigerian_data.csv")

print("Training Fraud Detection Model (Isolation Forest)...")
# Fraud model – anomaly detection
fraud_model = IsolationForest(
    contamination=0.05,      # ~5% fraud rate
    random_state=42
)
fraud_model.fit(df[['calls_per_day', 'call_duration', 'recharge_amount', 'data_usage_gb']])

# Save fraud model
with open("fraud_model.pkl", "wb") as f:
    pickle.dump(fraud_model, f)

print("Training Churn Prediction Model (Logistic Regression)...")
# Churn model
X = df[['recharge_amount', 'data_usage_gb', 'calls_per_day', 'call_duration']]
y = df['churn_risk']

churn_model = LogisticRegression(max_iter=1000, random_state=42)
churn_model.fit(X, y)

# Save churn model
with open("churn_model.pkl", "wb") as f:
    pickle.dump(churn_model, f)

print("")
print("Models created successfully!")
print("fraud_model.pkl  → saved")
print("churn_model.pkl  → saved")
print("")
print("Now run:  streamlit run app.py")
print("Your website will open automatically!")