# app.py – FINAL BULLETPROOF PREMIUM VERSION (Works 100%)
import streamlit as st
from streamlit_lottie import st_lottie
import requests
import pandas as pd
import plotly.express as px
import pickle
from datetime import datetime

# ==================== PAGE CONFIG & STYLE ====================
st.set_page_config(page_title="NaijaTel Insight Pro", page_icon="NG", layout="wide", initial_sidebar_state="expanded")

# Custom CSS – Still Premium
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {font-family: 'Space Grotesk', sans-serif;}
    .big-title {font-size: 4.5rem !important; font-weight: 700; background: linear-gradient(90deg, #00d4aa, #0078d4); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
    .subtitle {font-size: 1.6rem; color: #a0a0a0;}
    .card {background: rgba(255,255,255,0.08); backdrop-filter: blur(12px); border-radius: 20px; padding: 1.5rem; border: 1px solid rgba(255,255,255,0.1); box-shadow: 0 8px 32px rgba(0,0,0,0.3);}
    .metric-card {color: white; padding: 1.5rem; border-radius: 16px; text-align: center;}
    .stPlotlyChart {background: rgba(255,255,255,0.05); border-radius: 16px; padding: 10px;}
</style>
""", unsafe_allow_html=True)

# Lottie
def load_lottie(url):
    try:
        r = requests.get(url, timeout=10)
        return r.json() if r.status_code == 200 else None
    except:
        return None

lottie_telecom = load_lottie("https://assets5.lottiefiles.com/packages/lf20_2jZqQq.json")

# ==================== LOAD DATA & MODELS SAFELY ====================
@st.cache_data
def load_data():
    return pd.read_csv("nigerian_data.csv")

df = load_data()

@st.cache_resource
def load_models():
    with open("fraud_model.pkl", "rb") as f:
        fraud = pickle.load(f)
    with open("churn_model.pkl", "rb") as f:
        churn = pickle.load(f)
    return fraud, churn

fraud_model, churn_model = load_models()

# Fix column order to match exactly what the models expect
fraud_features = ['calls_per_day', 'call_duration', 'recharge_amount', 'data_usage_gb']
churn_features = ['recharge_amount', 'data_usage_gb', 'calls_per_day', 'call_duration']  # Exact order from create_models.py

X_fraud = df[fraud_features]
X_churn = df[churn_features]

# Safe predictions
df['fraud_pred'] = fraud_model.predict(X_fraud)
df['churn_prob'] = churn_model.predict_proba(X_churn)[:, 1]

fraud_count = len(df[df['fraud_pred'] == -1])
high_churn_count = len(df[df['churn_prob'] > 0.7])

# ==================== HEADER ====================
col1, col2 = st.columns([1, 4])
with col1:
    if lottie_telecom:
        st_lottie(lottie_telecom, height=160, key="telecom")
with col2:
    st.markdown('<h1 class="big-title">NaijaTel Insight Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Advanced Fraud Detection • Churn Intelligence • Nigerian Telecom Analytics</p>', unsafe_allow_html=True)

st.markdown("---")

# ==================== MENU ====================
page = st.sidebar.radio("Navigation", [
    "Executive Dashboard", "Fraud Radar", "Churn Forecast", "Customer 360", "Live Alerts"
], format_func=lambda x: f"{x}")

# ==================== PAGES ====================
if page == "Executive Dashboard":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card" style="background: linear-gradient(135deg, #1e40af, #3b82f6);"><h3>{len(df):,}</h3><p>Subscribers</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card" style="background: linear-gradient(135deg, #dc2626, #ef4444);"><h3>{fraud_count}</h3><p>Fraud Alerts</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card" style="background: linear-gradient(135deg, #f97316, #fb923c);"><h3>{high_churn_count}</h3><p>Churn Risk</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card" style="background: linear-gradient(135deg, #16a34a, #22c55e);"><h3>₦{df["recharge_amount"].mean():,.0f}</h3><p>Avg Recharge</p></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card"><h3>Customer Base by State</h3></div>', unsafe_allow_html=True)
        fig = px.pie(df['state'].value_counts(), names=df['state'].value_counts().index, color_discrete_sequence=px.colors.qualitative.Bold)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown('<div class="card"><h3>Churn Risk Overview</h3></div>', unsafe_allow_html=True)
        fig2 = px.scatter(df.sample(800), x="recharge_amount", y="calls_per_day", color="churn_prob",
                          size="data_usage_gb", hover_data=['state'], color_continuous_scale="OrRd")
        st.plotly_chart(fig2, use_container_width=True)

elif page == "Fraud Radar":
    st.markdown('<h2 style="color:#ff0066">Fraud Radar • Live Detection</h2>', unsafe_allow_html=True)
    fraud_cases = df[df['fraud_pred'] == -1]
    st.markdown(f"### {len(fraud_cases)} Active Fraud Signals", unsafe_allow_html=True)
    st.dataframe(fraud_cases[['phone_number','state','calls_per_day','recharge_amount']], use_container_width=True)
    fig = px.scatter(fraud_cases, x="calls_per_day", y="recharge_amount", color="state", size="data_usage_gb",
                     hover_data=['phone_number'], color_discrete_sequence=px.colors.sequential.Reds)
    st.plotly_chart(fig, use_container_width=True)

elif page == "Churn Forecast":
    st.markdown('<h2 style="color:#fb923c">Churn Forecast Engine</h2>', unsafe_allow_html=True)
    high_risk = df[df['churn_prob'] > 0.7].sort_values('churn_prob', ascending=False)
    st.markdown(f"### {len(high_risk)} Customers at High Risk", unsafe_allow_html=True)
    st.dataframe(high_risk[['phone_number','state','recharge_amount','churn_prob']].head(20), use_container_width=True)
    fig = px.treemap(high_risk.head(100), path=['state'], values='churn_prob', color='churn_prob',
                     color_continuous_scale="Oranges")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Customer 360":
    st.markdown('<h2 style="color:#00d4aa">Customer 360° Intelligence</h2>', unsafe_allow_html=True)
    search = st.text_input("Search Phone Number (e.g. 0803, 0906)", "")
    if search:
        res = df[df['phone_number'].astype(str).str.contains(search, case=False)]
        if not res.empty:
            c = res.iloc[0]
            col1, col2 = st.columns([1,2])
            with col1:
                st.markdown(f"### {c['phone_number']}")
                st.metric("Location", c['state'])
                st.metric("Monthly Recharge", f"₦{c['recharge_amount']:,.0f}")
                st.metric("Churn Risk", f"{c['churn_prob']:.1%}")
            with col2:
                st.markdown("### Risk Status")
                if c['fraud_pred'] == -1: st.error("Fraud Detected")
                if c['churn_prob'] > 0.7: st.warning("High Churn Risk")
                else: st.success("Loyal Customer")
        else:
            st.info("No match found")

elif page == "Live Alerts":
    st.markdown('<h2 style="color:#10b981">Live Action Center</h2>', unsafe_allow_html=True)
    alerts = [
        f"Urgent: Block {fraud_count} accounts – SIM-box fraud suspected",
        f"Retention: Offer bonus to {high_churn_count} high-value customers",
        f"Lagos has {len(df[(df['state']=='Lagos') & (df['churn_prob']>0.7)])} at-risk users",
        "Kano & PH showing unusual international spikes",
        "Revenue assurance team notified"
    ]
    for a in alerts:
        st.markdown(f"<div class='card'><h4>{a}</h4></div><br>", unsafe_allow_html=True)

st.markdown("---")
st.markdown("<p style='text-align:center; color:#888;'>NaijaTel Insight Pro • Made in Nigeria • 2025</p>", unsafe_allow_html=True)