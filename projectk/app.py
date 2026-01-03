import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import shap
import matplotlib.pyplot as plt

# --- PAGE CONFIG ---
st.set_page_config(page_title="XAI Federated Fraud Detection", layout="wide")

st.title("🛡explainable AI-powered federated learning model for financial fraud detection:safe and open banking")
st.markdown("""
This dashboard simulates a **Global Fraud Model** trained via **Federated Learning** across multiple banks without sharing sensitive data.
""")

# --- 1. SIMULATE FEDERATED DATA & MODEL ---
@st.cache_resource
def train_global_model():
    def get_data():
        X = np.random.rand(1000, 4)
        y = (X[:, 0] > 0.75) & (X[:, 3] > 0.6) 
        return X, y.astype(int)

    X_bank_a, y_bank_a = get_data()
    X_bank_b, y_bank_b = get_data()
    
    model_a = RandomForestClassifier(n_estimators=5).fit(X_bank_a, y_bank_a)
    model_b = RandomForestClassifier(n_estimators=5).fit(X_bank_b, y_bank_b)
    
    global_rf = RandomForestClassifier(n_estimators=10)
    global_rf.estimators_ = list(model_a.estimators_) + list(model_b.estimators_)
    global_rf.n_outputs_ = 1
    global_rf.classes_ = np.array([0, 1])
    global_rf.n_classes_ = 2 
    
    return global_rf

# Call the function to create the variable
global_model = train_global_model()
# --- 2. SIDEBAR: INPUT TRANSACTION ---
st.sidebar.header("Input New Transaction")
amt = st.sidebar.slider("Transaction Amount (Normalized)", 0.0, 1.0, 0.85)
hour = st.sidebar.slider("Hour of Day (Normalized)", 0.0, 1.0, 0.2)
dist = st.sidebar.slider("Distance from Home", 0.0, 1.0, 0.1)
intl = st.sidebar.selectbox("International Transaction?", [0, 1], index=1)

input_data = np.array([[amt, hour, dist, intl]])
feature_names = ["Amount", "Hour", "Distance", "Is_International"]

# --- 3. MAIN PANEL: PREDICTION ---
col1, col2 = st.columns(2)

prediction = global_model.predict(input_data)[0]
prob = global_model.predict_proba(input_data)[0][1]

with col1:
    st.subheader("Transaction Status")
    if prediction == 1:
        st.error(f"🚩 FLAG AS FRAUD (Confidence: {prob:.2%})")
    else:
        st.success(f"✅ TRANSACTION SAFE (Confidence: {(1-prob):.2%})")
    
    st.metric("Risk Score", f"{prob*100:.1f}%")

# --- 4. EXPLAINABLE AI (SHAP) ---
with col2:
    st.subheader("XAI: Why was this flagged?")
    explainer = shap.TreeExplainer(global_model)
    shap_values = explainer.shap_values(input_data)

    # Create SHAP Bar Plot
    fig, ax = plt.subplots()
    # Note: shap_values[1] refers to the 'Fraud' class
    shap.bar_plot(shap_values[0][:, 1], feature_names=feature_names, show=False)
    st.pyplot(fig)

st.divider()

# --- 5. FEDERATED ARCHITECTURE VIEW ---
st.subheader("Federated Learning Network State")
nodes = pd.DataFrame({
    'Bank': ['Bank Alpha', 'Bank Beta', 'Global Aggregator'],
    'Status': ['Connected', 'Connected', 'Active'],
    'Data Localized': ['True', 'True', 'N/A']
})
st.table(nodes)
