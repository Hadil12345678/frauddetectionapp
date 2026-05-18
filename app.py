from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_API_URL = os.environ.get("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/")
CONNECT_TIMEOUT = 5
READ_TIMEOUT = 60


@dataclass(frozen=True)
class ApiResult:
    ok: bool
    status_code: Optional[int] = None
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def _inject_css() -> None:
    st.markdown(
        """
<style>
  /* ----- Global ----- */
  .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px; }
  [data-testid="stSidebar"] { background: radial-gradient(1200px circle at 10% 10%, rgba(124,58,237,.20), rgba(2,6,23,0) 45%); }
  .muted { color: rgba(148,163,184,1); font-size: 0.92rem; }

  /* ----- Header ----- */
  .hero {
    border-radius: 18px;
    padding: 18px 20px;
    background: linear-gradient(135deg, rgba(37,99,235,.16), rgba(124,58,237,.16));
    border: 1px solid rgba(148,163,184,.18);
    box-shadow: 0 14px 36px rgba(2,6,23,.35);
  }
  .hero h1 { margin: 0; font-size: 1.55rem; letter-spacing: .2px; }
  .hero .sub { margin-top: 6px; color: rgba(226,232,240,.9); }

  /* ----- Cards ----- */
  .card {
    border-radius: 16px;
    padding: 14px 14px;
    background: rgba(15, 23, 42, .55);
    border: 1px solid rgba(148,163,184,.16);
    box-shadow: 0 10px 26px rgba(2,6,23,.25);
  }
  .kpi {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
  }
  .kpi .label { font-size: .9rem; color: rgba(148,163,184,1); margin-bottom: 6px; }
  .kpi .value { font-size: 1.55rem; font-weight: 700; letter-spacing: .2px; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 10px;
    border-radius: 999px;
    font-size: .85rem;
    font-weight: 600;
    border: 1px solid rgba(148,163,184,.18);
    background: rgba(2,6,23,.35);
    white-space: nowrap;
  }
  .pill.safe { border-color: rgba(34,197,94,.35); background: rgba(34,197,94,.12); }
  .pill.warn { border-color: rgba(249,115,22,.35); background: rgba(249,115,22,.12); }
  .pill.danger { border-color: rgba(239,68,68,.35); background: rgba(239,68,68,.12); }
  .pill.info { border-color: rgba(59,130,246,.35); background: rgba(59,130,246,.12); }

  /* ----- Section titles ----- */
  .section-title { font-size: 1.05rem; font-weight: 700; margin: 0 0 8px 0; }
  .section-sub { margin-top: -2px; margin-bottom: 10px; color: rgba(148,163,184,1); font-size: .92rem; }

  /* ----- Buttons ----- */
  div.stButton > button {
    border-radius: 14px !important;
    padding: 0.65rem 0.95rem !important;
    border: 1px solid rgba(148,163,184,.18) !important;
    background: linear-gradient(135deg, rgba(37,99,235,.85), rgba(124,58,237,.85)) !important;
    box-shadow: 0 10px 22px rgba(2,6,23,.25) !important;
  }
  div.stButton > button:hover { filter: brightness(1.05); transform: translateY(-1px); }

  /* ----- Inputs ----- */
  [data-baseweb="input"] > div,
  [data-baseweb="select"] > div,
  [data-baseweb="textarea"] > div {
    border-radius: 14px !important;
  }
</style>
        """,
        unsafe_allow_html=True,
    )


def _pill(text: str, variant: str = "info") -> str:
    return f'<span class="pill {variant}">{text}</span>'


def _risk_pill(risk_level: str) -> str:
    risk = (risk_level or "").upper()
    if risk in {"LOW"}:
        return _pill("LOW RISK", "safe")
    if risk in {"MEDIUM"}:
        return _pill("MEDIUM RISK", "warn")
    if risk in {"HIGH", "CRITICAL"}:
        return _pill(f"{risk} RISK", "danger")
    return _pill(risk or "UNKNOWN", "info")


def _fraud_pill(is_fraud: bool) -> str:
    return _pill("FRAUD DETECTED", "danger") if is_fraud else _pill("SAFE", "safe")


def api_health(api_url: str) -> ApiResult:
    try:
        r = requests.get(
            f"{api_url}/",
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
        if r.ok:
            return ApiResult(ok=True, status_code=r.status_code, data=r.json())
        return ApiResult(ok=False, status_code=r.status_code, error=r.text)
    except Exception as e:
        return ApiResult(ok=False, error=str(e))


def api_predict_ml(api_url: str, transaction: Dict[str, Any]) -> ApiResult:
    try:
        r = requests.post(
            f"{api_url}/predict",
            json=transaction,
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
        if r.ok:
            return ApiResult(ok=True, status_code=r.status_code, data=r.json())
        return ApiResult(ok=False, status_code=r.status_code, error=r.text)
    except Exception as e:
        return ApiResult(ok=False, error=str(e))


def api_predict_fusion(api_url: str, transaction: Dict[str, Any], image_path: str, alpha: float) -> ApiResult:
    try:
        r = requests.post(
            f"{api_url}/fusion",
            json={"transaction": transaction, "image_path": image_path, "alpha": alpha},
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
        if r.ok:
            return ApiResult(ok=True, status_code=r.status_code, data=r.json())
        return ApiResult(ok=False, status_code=r.status_code, error=r.text)
    except Exception as e:
        return ApiResult(ok=False, error=str(e))


def _init_state() -> None:
    st.session_state.setdefault("api_url", DEFAULT_API_URL)
    st.session_state.setdefault("history", [])  # list of dicts
    st.session_state.setdefault("last_score", None)
    st.session_state.setdefault("last_risk", None)
    st.session_state.setdefault("last_decision", None)


def _push_history(kind: str, score: float, fraud: bool, risk: str, meta: Optional[Dict[str, Any]] = None) -> None:
    st.session_state["history"].append(
        {
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "kind": kind,
            "score": float(score),
            "fraud": bool(fraud),
            "risk_level": risk,
            **(meta or {}),
        }
    )
    st.session_state["last_score"] = float(score)
    st.session_state["last_risk"] = risk
    st.session_state["last_decision"] = bool(fraud)


def _get_history_df() -> pd.DataFrame:
    rows = list(st.session_state.get("history", []))
    if not rows:
        return pd.DataFrame(columns=["ts", "kind", "score", "fraud", "risk_level"])
    return pd.DataFrame(rows)


def _tx_form(defaults: Optional[Dict[str, Any]] = None, key_prefix: str = "tx") -> Dict[str, Any]:
    d = defaults or {}

    col1, col2, col3 = st.columns([1.1, 1.0, 1.0])
    with col1:
        amount = st.number_input("Amount (USD)", min_value=0.0, value=float(d.get("amount", 250.0)), step=10.0, key=f"{key_prefix}_amount")
        velocity_last_24h = st.number_input("Velocity (tx last 24h)", min_value=0, value=int(d.get("velocity_last_24h", 2)), step=1, key=f"{key_prefix}_vel")
        cardholder_age = st.number_input("Cardholder age", min_value=18, max_value=100, value=int(d.get("cardholder_age", 35)), step=1, key=f"{key_prefix}_age")

    with col2:
        transaction_hour = st.slider("Transaction hour", 0, 23, int(d.get("transaction_hour", 14)), key=f"{key_prefix}_hour")
        device_trust_score = st.slider("Device trust score", 0.0, 1.0, float(d.get("device_trust_score", 0.75)), 0.01, key=f"{key_prefix}_trust")

    with col3:
        foreign_transaction = st.toggle("Foreign transaction", value=bool(d.get("foreign_transaction", 0)), key=f"{key_prefix}_foreign")
        location_mismatch = st.toggle("Location mismatch", value=bool(d.get("location_mismatch", 0)), key=f"{key_prefix}_mismatch")

    return {
        "amount": float(amount),
        "transaction_hour": int(transaction_hour),
        "foreign_transaction": int(bool(foreign_transaction)),
        "location_mismatch": int(bool(location_mismatch)),
        "device_trust_score": float(device_trust_score),
        "velocity_last_24h": int(velocity_last_24h),
        "cardholder_age": int(cardholder_age),
    }


def page_dashboard(api_url: str) -> None:
    st.markdown(
        """
<div class="hero">
  <h1>AI Fraud Detection System</h1>
  <div class="sub">ML (transactions) + DL (invoice image) + Fusion scoring</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    health = api_health(api_url)
    left, right = st.columns([1.3, 0.9])
    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">System status</div>', unsafe_allow_html=True)
        if health.ok:
            st.success(f"Backend reachable at {api_url}")
        else:
            st.warning(
                "Backend is not reachable. Start FastAPI first, then refresh.\n\n"
                f"Configured API URL: {api_url}\n\n"
                f"Details: {health.error}"
            )
        st.markdown('</div>', unsafe_allow_html=True)

    hist = _get_history_df()
    total = int(len(hist))
    last_score = st.session_state.get("last_score")
    last_risk = st.session_state.get("last_risk") or "—"
    last_decision = st.session_state.get("last_decision")

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown('<div class="card kpi">', unsafe_allow_html=True)
        st.markdown('<div><div class="label">Total predictions</div><div class="value">{}</div></div>'.format(total), unsafe_allow_html=True)
        st.markdown(_pill("SESSION", "info"), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="card kpi">', unsafe_allow_html=True)
        st.markdown('<div><div class="label">Last score</div><div class="value">{}</div></div>'.format("—" if last_score is None else f"{float(last_score):.3f}"), unsafe_allow_html=True)
        st.markdown(_risk_pill(str(last_risk)), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="card kpi">', unsafe_allow_html=True)
        st.markdown('<div><div class="label">Last decision</div><div class="value">{}</div></div>'.format("—" if last_decision is None else ("FRAUD" if last_decision else "SAFE")), unsafe_allow_html=True)
        st.markdown(_fraud_pill(bool(last_decision)) if last_decision is not None else _pill("NO DATA", "info"), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")

    c1, c2 = st.columns([1.2, 0.8])
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Fraud distribution (session)</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">This demo chart updates as you run predictions.</div>', unsafe_allow_html=True)

        if len(hist) == 0:
            st.info("Run a prediction to populate analytics.")
        else:
            counts = hist["fraud"].value_counts().rename({True: "Fraud", False: "Safe"}).reindex(["Safe", "Fraud"]).fillna(0).astype(int)
            chart_df = pd.DataFrame({"label": counts.index, "count": counts.values})
            st.bar_chart(chart_df.set_index("label"))

        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Recent activity</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Latest 8 runs</div>', unsafe_allow_html=True)
        if len(hist) == 0:
            st.caption("No runs yet.")
        else:
            st.dataframe(hist.tail(8)[["ts", "kind", "score", "risk_level", "fraud"]], use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)


def page_ml(api_url: str) -> None:
    st.markdown(
        """
<div class="hero">
  <h1>🤖 ML Prediction</h1>
  <div class="sub">Transaction-level fraud probability using the ML model</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Transaction inputs</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Use realistic values to simulate risk signals.</div>', unsafe_allow_html=True)
    tx = _tx_form(key_prefix="ml")

    run = st.button("Run ML Prediction", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if not run:
        return

    if tx["amount"] <= 0:
        st.error("Amount must be > 0.")
        return

    with st.spinner("Scoring transaction…"):
        res = api_predict_ml(api_url, tx)

    if not res.ok:
        st.error("API request failed. Please check the backend and API URL.")
        st.code(res.error or "Unknown error")
        return

    data = res.data or {}
    prob = float(data.get("probability", 0.0))
    fraud = bool(data.get("fraud", prob > 0.5))
    risk = str(data.get("risk_level", "HIGH" if prob > 0.5 else "LOW"))

    _push_history("ML", prob, fraud, risk, meta={"ml_score": prob})

    st.write("")
    a, b, c = st.columns([1.0, 1.0, 1.0])
    with a:
        st.metric("Fraud probability", f"{prob:.3f}", help="Model probability from predict_proba.")
    with b:
        st.metric("Decision", "FRAUD" if fraud else "SAFE")
    with c:
        st.metric("Risk level", risk.upper())

    st.markdown(
        f"""
<div class="card">
  <div class="kpi">
    <div>
      <div class="label">Result</div>
      <div class="value">{'🚨 Fraud detected' if fraud else '✅ Safe transaction'}</div>
      <div class="muted">Score: {prob:.3f}</div>
    </div>
    <div>
      {_risk_pill(risk)}
      <div style="height: 10px"></div>
      {_fraud_pill(fraud)}
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(max(prob, 0.0), 1.0))


def page_fusion(api_url: str) -> None:
    st.markdown(
        """
<div class="hero">
  <h1>🧠 Fusion (ML + DL)</h1>
  <div class="sub">Weighted fusion: final = α·ML + (1−α)·DL</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    left, right = st.columns([1.1, 0.9])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Transaction inputs</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Same inputs as ML, fused with an invoice image score.</div>', unsafe_allow_html=True)
        tx = _tx_form(key_prefix="fusion")
        alpha = st.slider("Fusion weight α (ML importance)", 0.0, 1.0, 0.6, 0.05)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Invoice image</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Upload an invoice/receipt image (JPG/PNG).</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Drag & drop or browse", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    run = st.button("Run Fusion Analysis", use_container_width=True, disabled=(uploaded is None))

    if uploaded is None:
        st.info("Upload an image to enable fusion scoring.")
        return

    st.image(uploaded, caption="Uploaded invoice preview", use_container_width=True)

    if not run:
        return

    if tx["amount"] <= 0:
        st.error("Amount must be > 0.")
        return

    # Save to a temp file that backend can read (local machine path).
    suffix = ".jpg"
    name = (uploaded.name or "").lower()
    if name.endswith(".png"):
        suffix = ".png"
    elif name.endswith(".jpeg"):
        suffix = ".jpeg"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    with st.spinner("Running ML + DL fusion…"):
        res = api_predict_fusion(api_url, tx, tmp_path, float(alpha))

    if not res.ok:
        st.error("Fusion request failed.")
        st.code(res.error or "Unknown error")
        return

    data = res.data or {}
    final_score = float(data.get("final_score", 0.0))
    ml_score = float(data.get("ml_score", 0.0))
    dl_score = float(data.get("dl_score", 0.0))
    fraud = bool(data.get("fraud", final_score > 0.5))
    risk = str(data.get("risk_level", "HIGH" if final_score > 0.5 else "LOW"))

    _push_history("FUSION", final_score, fraud, risk, meta={"ml_score": ml_score, "dl_score": dl_score, "alpha": float(alpha)})

    st.write("")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final score", f"{final_score:.3f}")
    m2.metric("ML score", f"{ml_score:.3f}")
    m3.metric("DL score", f"{dl_score:.3f}")
    m4.metric("Risk", risk.upper())

    st.markdown(
        f"""
<div class="card">
  <div class="kpi">
    <div>
      <div class="label">Fusion decision</div>
      <div class="value">{'🚨 Fraud detected' if fraud else '✅ Safe transaction'}</div>
      <div class="muted">α={float(alpha):.2f} • final={final_score:.3f} • ml={ml_score:.3f} • dl={dl_score:.3f}</div>
    </div>
    <div>
      {_risk_pill(risk)}
      <div style="height: 10px"></div>
      {_fraud_pill(fraud)}
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(final_score, 0.0), 1.0))


def page_analytics() -> None:
    st.markdown(
        """
<div class="hero">
  <h1>📊 Analytics</h1>
  <div class="sub">Session-based demo analytics for your presentation</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    hist = _get_history_df()
    if len(hist) == 0:
        st.info("No data yet. Run predictions to populate analytics.")
        return

    c1, c2 = st.columns([1.2, 0.8])
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Scores over time</div>', unsafe_allow_html=True)
        st.line_chart(hist[["score"]])
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">By mode</div>', unsafe_allow_html=True)
        mode_counts = hist["kind"].value_counts()
        st.bar_chart(mode_counts)
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">History</div>', unsafe_allow_html=True)
    st.dataframe(hist.sort_values("ts", ascending=False), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="AI Fraud Detection System",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()
    _init_state()

    with st.sidebar:
        st.markdown("### 🧭 Navigation")
        page = st.radio(
            "Go to",
            ["🏠 Dashboard", "🤖 ML Prediction", "🧠 Fusion (ML + DL)", "📊 Analytics"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### 🔌 API Connection")
        api_url = st.text_input("FastAPI URL", value=st.session_state["api_url"])
        st.session_state["api_url"] = (api_url or "").strip().rstrip("/")

        health = api_health(st.session_state["api_url"]) if st.session_state["api_url"] else ApiResult(ok=False, error="Empty URL")
        if health.ok:
            st.success("Backend: OK")
        else:
            st.warning("Backend: Offline")

        st.caption("Tip: if backend runs on 8001, set URL to `http://127.0.0.1:8001`.")

        st.markdown("---")
        st.markdown("### 🧹 Session")
        if st.button("Reset session stats", use_container_width=True):
            st.session_state["history"] = []
            st.session_state["last_score"] = None
            st.session_state["last_risk"] = None
            st.session_state["last_decision"] = None
            st.toast("Session reset.", icon="✅")

    api_url = st.session_state["api_url"]

    if page == "🏠 Dashboard":
        page_dashboard(api_url)
    elif page == "🤖 ML Prediction":
        page_ml(api_url)
    elif page == "🧠 Fusion (ML + DL)":
        page_fusion(api_url)
    else:
        page_analytics()


if __name__ == "__main__":
    main()

