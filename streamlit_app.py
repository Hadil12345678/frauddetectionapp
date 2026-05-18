import os
import streamlit as st
import requests

# ── CONFIG ─────────────────────────────
API_URL = os.environ.get("FRAUD_API_URL", "http://127.0.0.1:8000")
CONNECT_TIMEOUT = 10
READ_TIMEOUT = 120

st.set_page_config(page_title="Fraud Detection", layout="wide")

# ── CUSTOM CSS (ULTRA PRO WHITE UI) ─────────────────────────────
st.markdown("""
<style>
/* Background */
.main {
    background-color: #FFFFFF;
}

/* Cards */
.card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.05);
    border: 1px solid #E5E7EB;
}

/* Titles */
h1, h2, h3 {
    color: #111827;
}

/* Buttons */
.stButton>button {
    border-radius: 12px;
    background: linear-gradient(90deg, #4F46E5, #6366F1);
    color: white;
    border: none;
    padding: 10px;
    font-weight: bold;
}

/* Success / Error */
.success-box {
    padding: 15px;
    border-radius: 12px;
    background: #ECFDF5;
    color: #065F46;
    font-weight: bold;
}

.error-box {
    padding: 15px;
    border-radius: 12px;
    background: #FEF2F2;
    color: #991B1B;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ── HEADER ─────────────────────────────
st.markdown("<h1>🛡️ AI Fraud Detection Dashboard</h1>", unsafe_allow_html=True)
st.markdown("Modern ML + DL Fraud Detection System")

st.divider()

# ── MODE SELECT ─────────────────────────
mode = st.sidebar.radio(
    "Navigation",
    ["🏠 ML Analysis", "🧠 DL Analysis"]
)

# ───────────────────────────────────────
# 🟢 ML MODE
# ───────────────────────────────────────

if mode == "🏠 ML Analysis":

    st.subheader("💳 Transaction Analysis")

    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("Amount", value=250.0)
        transaction_hour = st.slider("Hour", 0, 23, 14)
        velocity_last_24h = st.number_input("Transactions (24h)", value=2)
        cardholder_age = st.number_input("Age", value=35)

    with col2:
        foreign_transaction = st.toggle("Foreign Transaction")
        location_mismatch = st.toggle("Location Mismatch")
        device_trust_score = st.slider("Device Trust Score", 0.0, 1.0, 0.75)

    if st.button("🚀 Analyze Transaction", use_container_width=True):

        payload = {
            "amount": amount,
            "transaction_hour": int(transaction_hour),
            "foreign_transaction": int(foreign_transaction),
            "location_mismatch": int(location_mismatch),
            "device_trust_score": float(device_trust_score),
            "velocity_last_24h": int(velocity_last_24h),
            "cardholder_age": int(cardholder_age)
        }

        with st.spinner("Analyzing transaction..."):
            try:
                res = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
                )
                result = res.json()

                st.divider()

                # KPI CARDS
                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Fraud Probability", f"{result.get('probability',0):.2%}")

                with col2:
                    st.metric("Decision", "🚨 FRAUD" if result.get("fraud") else "✅ SAFE")

                # RESULT BOX
                if result.get("fraud"):
                    st.markdown(
                        f"<div class='error-box'>🚨 HIGH RISK TRANSACTION</div>",
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"<div class='success-box'>✅ SAFE TRANSACTION</div>",
                        unsafe_allow_html=True
                    )

                st.progress(result.get("probability", 0))

            except Exception as e:
                st.error(f"Error: {e}")

# ───────────────────────────────────────
# 🔵 DL MODE
# ───────────────────────────────────────

if mode == "🧠 DL Analysis":

    st.subheader("📄 Invoice OCR Analysis")

    uploaded_file = st.file_uploader("Upload invoice", type=["jpg", "png"])

    if uploaded_file:
        st.image(uploaded_file, use_column_width=True)

        file_path = "temp.jpg"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        if st.button("🚀 Analyze Invoice", use_container_width=True):

            with st.spinner("Analyzing invoice..."):
                try:
                    res = requests.post(
                        f"{API_URL}/predict-dl",
                        params={"path": file_path},
                        timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
                    )

                    result = res.json()

                    st.divider()

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("DL Score", f"{result.get('score',0):.2f}")

                    with col2:
                        st.metric("Decision", "🚨 FRAUD" if result.get("fraud") else "✅ SAFE")

                    if result.get("fraud"):
                        st.markdown(
                            "<div class='error-box'>🚨 SUSPICIOUS INVOICE</div>",
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            "<div class='success-box'>✅ CLEAN INVOICE</div>",
                            unsafe_allow_html=True
                        )

                except Exception as e:
                    st.error(f"Error: {e}")

# ── SIDEBAR ────────────────────────────
with st.sidebar:
    st.markdown("## ℹ️ System Info")
    st.markdown("""
    **AI Fraud Detection**

    ✔ ML → Transactions  
    ✔ DL → Invoice OCR  

    Built with:
    - FastAPI  
    - Streamlit  
    - TensorFlow  
    """)