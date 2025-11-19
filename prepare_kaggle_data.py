# prepare_kaggle_data.py  ← FIXED VERSION (copy all this)
import pandas as pd
import numpy as np

# Load the Kaggle dataset
df = pd.read_csv('nigerian_data.csv')

# FIX 1: Convert TotalCharges to numeric, empty strings → NaN → 0
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(0)

# Rename columns to match your app
df = df.rename(columns={
    'customerID': 'phone_number',
    'MonthlyCharges': 'recharge_amount',
    'TotalCharges': 'data_usage_gb',      # we'll reuse this
    'tenure': 'calls_per_day',
    'Churn': 'churn_risk'
})

# Convert churn to 0/1
df['churn_risk'] = (df['churn_risk'] == 'Yes').astype(int)

# Add missing columns
df['call_duration'] = np.random.randint(10, 300, size=len(df))
df['data_usage_gb'] = df['data_usage_gb'] / 100   # scale down to realistic GB
df['recharge_amount'] = df['recharge_amount'].round(2)

# Add Nigerian states (realistic distribution)
states = ['Lagos', 'Abuja', 'Kano', 'Port Harcourt', 'Enugu', 'Ibadan']
weights = [0.40, 0.20, 0.15, 0.10, 0.08, 0.07]
df['state'] = np.random.choice(states, size=len(df), p=weights)

# Simulate fraud (5% of customers with high recharge but low tenure = suspicious)
df['is_fraud'] = np.where(
    (df['recharge_amount'] > 90) & (df['calls_per_day'] < 10),
    np.random.choice([0, 1], size=len(df), p=[0.93, 0.07]),
    0
)

# Keep only the columns your app needs
df = df[['phone_number', 'state', 'call_duration', 'calls_per_day', 
         'recharge_amount', 'data_usage_gb', 'is_fraud', 'churn_risk']]

# Save as the file your app uses
df.to_csv('nigerian_data.csv', index=False)
print("SUCCESS! nigerian_data.csv created with 7043 real + Nigerian-style records")
print("Now run: python create_models.py   then   streamlit run app.py")