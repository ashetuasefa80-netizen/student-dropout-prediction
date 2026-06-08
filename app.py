"""
Student Dropout Prediction System — Professional UI
Madda Walabu University · 2026
Authors: Mulisa Zenbaba & Ashetu Asefa
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from model import train, evaluate, FEATURES, TARGET, preprocess, load_data, select_features
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Dropout Prediction — Madda Walabu University",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Auto-train silently on first run ──────────────────────────────────────────
# Runs on Streamlit Cloud (no committed pkl) and locally on first use
if not os.path.exists('model.pkl') or not os.path.exists('outputs/confusion_matrix.png'):
    if not os.path.exists('student_dropout_dataset.csv'):
        import generate_dataset  # noqa
    from model import cross_validate, compare_models
    _m, _s, _Xt, _yt = train()
    evaluate(_m, _Xt, _yt)
    cross_validate()
    compare_models()

# ── Session state ─────────────────────────────────────────────────────────────
if 'page' not in st.session_state:
    st.session_state.page = 'home'

def go(p):
    st.session_state.page = p
    st.rerun()

# ── Cache model loading ───────────────────────────────────────────────────────
@st.cache_resource
def load_model_cached():
    if os.path.exists('model.pkl') and os.path.exists('scaler.pkl'):
        return joblib.load('model.pkl'), joblib.load('scaler.pkl')
    return None, None

@st.cache_data
def load_dataset_cached():
    if os.path.exists('student_dropout_dataset.csv'):
        return pd.read_csv('student_dropout_dataset.csv')
    return None

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Reset & Base ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stAppViewContainer"] { background: #0a0f2e; }
[data-testid="stVerticalBlock"] { gap: 0 !important; }
* { font-family: 'Inter', sans-serif; }

/* ── NAVBAR ── */
#navbar-row {
    background: #ffffff;
    border-bottom: 2px solid #e5e7eb;
    box-shadow: 0 2px 16px rgba(0,0,0,0.08);
    padding: 4px 0;
    margin: 0;
}
#navbar-row button {
    background: transparent !important;
    border: none !important;
    color: #374151 !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    padding: 14px 8px !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    width: 100% !important;
    border-bottom: 3px solid transparent !important;
    transition: all 0.2s !important;
    letter-spacing: 0.01em !important;
}
#navbar-row button:hover {
    color: #1a3c6e !important;
    background: #f1f5f9 !important;
    border-bottom: 3px solid #1a3c6e !important;
}
#navbar-row > div:last-child button {
    background: linear-gradient(135deg, #1a3c6e, #2563a8) !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    padding: 10px 16px !important;
    border-bottom: none !important;
    box-shadow: 0 3px 12px rgba(26,60,110,0.35) !important;
    margin: 6px 4px !important;
}
#navbar-row > div:last-child button:hover {
    background: linear-gradient(135deg, #2563a8, #3b82f6) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(26,60,110,0.4) !important;
}

/* ── HERO ── */
.hero {
    min-height: 88vh;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    text-align: center;
    padding: 80px 40px 60px;
    background:
        radial-gradient(ellipse 80% 60% at 50% 40%,
            rgba(59,130,246,0.22) 0%,
            rgba(99,102,241,0.10) 45%,
            transparent 70%),
        #0a0f2e;
    position: relative; overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: 15%; left: 50%;
    transform: translate(-50%, -50%);
    width: 600px; height: 350px;
    background: radial-gradient(ellipse, rgba(251,146,60,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.hero-badge {
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.35);
    color: #93c5fd; font-size: 0.78rem; font-weight: 700;
    padding: 8px 22px; border-radius: 30px;
    margin-bottom: 28px; letter-spacing: 0.06em;
    text-transform: uppercase;
}
.hero-title {
    font-size: 3.6rem; font-weight: 800;
    color: white; line-height: 1.15;
    margin: 0 0 22px 0;
    text-shadow: 0 0 80px rgba(59,130,246,0.35);
}
.hero-title span {
    background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    font-size: 1.05rem; color: rgba(255,255,255,0.58);
    max-width: 580px; line-height: 1.75; margin: 0 0 44px 0;
}
.hero-cta {
    display: inline-flex; align-items: center; gap: 10px;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    color: white; font-size: 0.95rem; font-weight: 700;
    padding: 15px 36px; border-radius: 50px;
    box-shadow: 0 8px 32px rgba(59,130,246,0.45);
    cursor: pointer; text-decoration: none;
}

/* ── STATS ROW ── */
.stats-row {
    display: flex; justify-content: center; gap: 0;
    background: rgba(255,255,255,0.025);
    border-top: 1px solid rgba(255,255,255,0.07);
    border-bottom: 1px solid rgba(255,255,255,0.07);
}
.stat-item {
    text-align: center;
    padding: 32px 48px;
    border-right: 1px solid rgba(255,255,255,0.07);
    flex: 1;
}
.stat-item:last-child { border-right: none; }
.stat-value { font-size: 2rem; font-weight: 800; color: white; }
.stat-label {
    font-size: 0.72rem; color: rgba(255,255,255,0.45);
    margin-top: 6px; letter-spacing: 0.07em; text-transform: uppercase;
}

/* ── SECTION HEADERS ── */
.section-header {
    text-align: center;
    padding: 64px 60px 40px;
    background: #080c24;
}
.section-header-light {
    text-align: center;
    padding: 64px 60px 40px;
    background: #0a0f2e;
}
.section-badge {
    display: inline-block;
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.3);
    color: #93c5fd; font-size: 0.72rem; font-weight: 700;
    padding: 6px 18px; border-radius: 20px;
    margin-bottom: 16px; letter-spacing: 0.06em; text-transform: uppercase;
}
.section-title {
    font-size: 2.1rem; font-weight: 800; color: white;
    margin: 0 0 10px 0;
}
.section-sub {
    font-size: 0.95rem; color: rgba(255,255,255,0.48);
    max-width: 520px; margin: 0 auto; line-height: 1.7;
}

/* ── CARDS ── */
.card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px; padding: 32px 28px;
    margin: 8px;
}
.card-icon { font-size: 2.2rem; margin-bottom: 16px; }
.card-num {
    font-size: 0.7rem; font-weight: 700; color: #60a5fa;
    letter-spacing: 0.15em; text-transform: uppercase; margin-bottom: 12px;
}
.card-title {
    font-size: 1rem; font-weight: 700; color: white; margin-bottom: 10px;
}
.card-desc { font-size: 0.85rem; color: rgba(255,255,255,0.5); line-height: 1.65; }

/* ── METRIC CARD ── */
.mcard {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px; padding: 28px 20px;
    text-align: center;
}
.mcard-val { font-size: 2.4rem; font-weight: 800; }
.mcard-lbl {
    font-size: 0.72rem; color: rgba(255,255,255,0.45);
    text-transform: uppercase; letter-spacing: 0.08em; margin-top: 8px;
}

/* ── RESULT CARDS ── */
.result-risk {
    background: linear-gradient(135deg, rgba(220,38,38,0.14), rgba(239,68,68,0.07));
    border: 1px solid rgba(220,38,38,0.38);
    border-radius: 16px; padding: 28px 32px; margin: 20px 0;
}
.result-safe {
    background: linear-gradient(135deg, rgba(22,163,74,0.14), rgba(34,197,94,0.07));
    border: 1px solid rgba(22,163,74,0.38);
    border-radius: 16px; padding: 28px 32px; margin: 20px 0;
}
.result-title { font-size: 1.45rem; font-weight: 800; color: white; margin: 0 0 8px 0; }
.result-desc { font-size: 0.88rem; color: rgba(255,255,255,0.62); margin: 0; }

/* ── FORM LABELS ── */
label { color: rgba(255,255,255,0.82) !important; font-size: 0.87rem !important; }
.stSlider > div > div > div { background: rgba(59,130,246,0.3) !important; }
.stSelectbox > div > div {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    color: white !important; border-radius: 10px !important;
}
div[data-testid="stMetricValue"] { color: white !important; font-size: 1.7rem !important; }
div[data-testid="stMetricLabel"] { color: rgba(255,255,255,0.48) !important; }

/* ── FOOTER ── */
.footer {
    text-align: center;
    padding: 48px 20px 36px;
    color: rgba(255,255,255,0.28);
    font-size: 0.82rem;
    border-top: 1px solid rgba(255,255,255,0.06);
    margin-top: 56px;
    line-height: 1.8;
}

/* ── PAGE WRAPPER ── */
.page-wrap {
    min-height: 100vh;
    background: #0a0f2e;
    padding: 56px 60px;
}
.page-header {
    text-align: center;
    margin-bottom: 56px;
}
</style>
""", unsafe_allow_html=True)

# ── NAVBAR ────────────────────────────────────────────────────────────────────
page = st.session_state.page

# Logo bar
st.markdown("""
<div style="background:#ffffff; padding:14px 36px 0 36px;
            display:flex; align-items:center; gap:14px; border-bottom:0;">
    <div style="width:40px; height:40px;
                background:linear-gradient(135deg,#1a3c6e,#2563a8);
                border-radius:10px; display:flex; align-items:center;
                justify-content:center; font-size:1.25rem; flex-shrink:0;">🎓</div>
    <div>
        <div style="font-size:0.98rem;font-weight:800;color:#0f172a;letter-spacing:-0.01em;">
            ML-Based Student Dropout Prediction</div>
        <div style="font-size:0.72rem;color:#64748b;margin-top:1px;">
            Madda Walabu University · 2026</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Nav buttons
with st.container():
    st.markdown('<div id="navbar-row">', unsafe_allow_html=True)
    _c0, n1, n2, n3, n4, n5, n6 = st.columns([0.6, 1, 1, 1, 1, 1, 1])
    with n1:
        if st.button("🏠  Home",     key="nav_home"):    go('home')
    with n2:
        if st.button("🔍  Predict",  key="nav_predict"): go('predict')
    with n3:
        if st.button("🛠  Services", key="nav_services"):go('services')
    with n4:
        if st.button("ℹ️  About",   key="nav_about"):   go('about')
    with n5:
        if st.button("📬  Contact",  key="nav_contact"): go('contact')
    with n6:
        if st.button("🔐  Sign In",  key="nav_signin"):  go('signin')
    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HOME PAGE
# ══════════════════════════════════════════════════════════════════════════════
if page == 'home':

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">✦ AI-Powered &nbsp;·&nbsp; Logistic Regression &nbsp;·&nbsp; 2026</div>
        <h1 class="hero-title">
            Machine Learning-Based<br>Early Prediction of
            <span>Student Dropout</span>
        </h1>
        <p class="hero-sub">
            An intelligent prediction system built on student academic and demographic data
            using Logistic Regression — developed at Madda Walabu University.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # CTA buttons below hero using Streamlit
    st.markdown("<div style='background:#0a0f2e;padding:0 0 32px;text-align:center;'>",
                unsafe_allow_html=True)
    _hc1, _hc2, _hc3 = st.columns([2, 1, 2])
    with _hc2:
        if st.button("🔍  Start Predicting", key="hero_cta", width='stretch'):
            go('predict')
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Stats row ─────────────────────────────────────────────────────────────
    _df_home = load_dataset_cached()
    _mo_home, _so_home = load_model_cached()

    n_rec  = len(_df_home) if _df_home is not None else 500
    d_rate = f"{_df_home['Dropout_Status'].mean():.0%}" if _df_home is not None else "~35%"

    acc_disp = "—"
    if _mo_home is not None and _df_home is not None:
        try:
            _d2 = preprocess(_df_home.copy())
            _X2, _y2 = select_features(_d2)
            _, _Xt2, _, _yt2 = train_test_split(
                _so_home.transform(_X2), _y2,
                test_size=0.2, random_state=42, stratify=_y2)
            acc_disp = f"{accuracy_score(_yt2, _mo_home.predict(_Xt2)):.0%}"
        except Exception:
            pass

    st.markdown(f"""
    <div class="stats-row">
        <div class="stat-item">
            <div class="stat-value">{n_rec}</div>
            <div class="stat-label">Student Records</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">7</div>
            <div class="stat-label">Input Features</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{acc_disp}</div>
            <div class="stat-label">Model Accuracy</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{d_rate}</div>
            <div class="stat-label">Dropout Rate</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">80/20</div>
            <div class="stat-label">Train / Test Split</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── How it Works ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header">
        <div class="section-badge">✦ Process</div>
        <div class="section-title">How It Works</div>
        <div class="section-sub">Three straightforward steps from input to prediction</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='background:#080c24;padding:0 52px 48px;'>", unsafe_allow_html=True)
    hw1, hw2, hw3 = st.columns(3)
    for col, num, icon, title, desc in [
        (hw1, "01", "📥", "Enter Student Data",
         "Provide academic info: GPA, attendance, assignment scores, previous failures, plus demographic details like gender, department and family income."),
        (hw2, "02", "🧠", "AI Analysis",
         "The Logistic Regression model processes the inputs using weights learned from 500 historical student records to compute a dropout probability."),
        (hw3, "03", "📊", "Get Prediction",
         "Receive an instant risk prediction with a probability score, risk level indicator (Low / Medium / High), and an early intervention recommendation."),
    ]:
        col.markdown(f"""
        <div class="card" style="text-align:center;min-height:260px;">
            <div class="card-num">{num}</div>
            <div class="card-icon">{icon}</div>
            <div class="card-title">{title}</div>
            <div class="card-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Model Performance ─────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header-light">
        <div class="section-badge" style="background:rgba(139,92,246,0.12);
             border-color:rgba(139,92,246,0.3);color:#c4b5fd;">✦ Evaluation</div>
        <div class="section-title">Model Performance</div>
        <div class="section-sub">Metrics evaluated on 20% held-out test data</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='background:#0a0f2e;padding:0 52px 32px;'>", unsafe_allow_html=True)
    if _mo_home is not None and _df_home is not None:
        try:
            _d3 = preprocess(_df_home.copy())
            _X3, _y3 = select_features(_d3)
            _, _Xt3, _, _yt3 = train_test_split(
                _so_home.transform(_X3), _y3,
                test_size=0.2, random_state=42, stratify=_y3)
            _yp3 = _mo_home.predict(_Xt3)
            metrics = {
                "Accuracy":  (accuracy_score(_yt3, _yp3),  "#3b82f6"),
                "Precision": (precision_score(_yt3, _yp3, zero_division=0), "#8b5cf6"),
                "Recall":    (recall_score(_yt3, _yp3, zero_division=0),    "#10b981"),
                "F1-Score":  (f1_score(_yt3, _yp3, zero_division=0),        "#f59e0b"),
            }
            mc1, mc2, mc3, mc4 = st.columns(4)
            for col, (name, (val, clr)) in zip([mc1, mc2, mc3, mc4], metrics.items()):
                col.markdown(f"""
                <div class="mcard" style="border-top:3px solid {clr};">
                    <div class="mcard-val" style="color:{clr};">{val:.1%}</div>
                    <div class="mcard-lbl">{name}</div>
                </div>""", unsafe_allow_html=True)
        except Exception:
            st.info("Train the model to view performance metrics.")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────────
    st.markdown("<div style='background:#0a0f2e;padding:16px 52px 48px;'>",
                unsafe_allow_html=True)
    img1, img2 = st.columns(2, gap="large")
    with img1:
        if os.path.exists('outputs/confusion_matrix.png'):
            st.markdown("<p style='color:rgba(255,255,255,0.55);font-weight:600;"
                        "font-size:0.88rem;margin-bottom:8px;text-align:center;'>"
                        "Confusion Matrix</p>", unsafe_allow_html=True)
            st.image('outputs/confusion_matrix.png', width='stretch')
    with img2:
        if os.path.exists('outputs/model_comparison.png'):
            st.markdown("<p style='color:rgba(255,255,255,0.55);font-weight:600;"
                        "font-size:0.88rem;margin-bottom:8px;text-align:center;'>"
                        "Model Comparison</p>", unsafe_allow_html=True)
            st.image('outputs/model_comparison.png', width='stretch')
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="footer">
        Madda Walabu University &nbsp;·&nbsp; College of Computing &nbsp;·&nbsp;
        Department of Computer Science<br>
        Mulisa Zenbaba (UGR/54247/16) &nbsp;&amp;&nbsp; Ashetu Asefa (UGR/54176/16)
        &nbsp;·&nbsp; Supervisor: Shume B. &nbsp;·&nbsp; 2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PREDICT PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'predict':

    st.markdown("""
    <div style="background:radial-gradient(ellipse 70% 50% at 50% 0%,
                rgba(59,130,246,0.14) 0%,transparent 60%),#0a0f2e;
                padding:48px 60px 24px;">
        <div style="font-size:2.1rem;font-weight:800;color:white;margin-bottom:8px;">
            🔍 Student Risk Prediction</div>
        <div style="font-size:0.95rem;color:rgba(255,255,255,0.48);margin-bottom:0;">
            Enter the student's information to receive an instant dropout risk assessment
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='background:#0a0f2e;padding:0 60px 48px;'>",
                unsafe_allow_html=True)
    form_col, result_col = st.columns([1, 1], gap="large")

    with form_col:
        # Academic section
        st.markdown("""
        <div style="background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.2);
                    border-radius:12px;padding:16px 20px 4px;margin-bottom:16px;">
            <div style="font-size:0.72rem;font-weight:700;color:#60a5fa;
                        letter-spacing:0.1em;text-transform:uppercase;">
                📚 Academic Information</div>
        </div>
        """, unsafe_allow_html=True)

        attendance = st.slider("Attendance Rate (%)", 0.0, 100.0, 75.0, 0.5)
        gpa        = st.slider("GPA (0.0 – 4.0)", 0.0, 4.0, 2.5, 0.01)
        assignment = st.slider("Assignment Score (0 – 100)", 0.0, 100.0, 65.0, 0.5)
        prev_fail  = st.selectbox("Previous Failures", [0, 1, 2, 3, 4])

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        # Demographic section
        st.markdown("""
        <div style="background:rgba(139,92,246,0.08);border:1px solid rgba(139,92,246,0.2);
                    border-radius:12px;padding:16px 20px 4px;margin-bottom:16px;">
            <div style="font-size:0.72rem;font-weight:700;color:#a78bfa;
                        letter-spacing:0.1em;text-transform:uppercase;">
                👤 Demographic Information</div>
        </div>
        """, unsafe_allow_html=True)

        gender     = st.selectbox("Gender", ["Female", "Male"])
        department = st.selectbox("Department", [
            "Business", "Computer Science", "Engineering",
            "Natural Science", "Social Science"
        ])
        income = st.selectbox("Family Income Level", ["High", "Low", "Medium"])

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        predict_btn = st.button("🔮  Predict Dropout Risk", width='stretch')

    with result_col:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.025);
                    border:1px solid rgba(255,255,255,0.09);
                    border-radius:16px;padding:28px 28px 24px;min-height:460px;">
            <div style="font-size:0.72rem;font-weight:700;color:#60a5fa;
                        letter-spacing:0.1em;text-transform:uppercase;margin-bottom:24px;">
                📊 Prediction Result</div>
        """, unsafe_allow_html=True)

        if predict_btn:
            from model import predict_student

            # Validation
            _warns = []
            if attendance < 10:
                _warns.append("⚠️ Attendance rate seems very low — please verify.")
            if gpa == 0.0 and assignment == 0.0:
                _warns.append("⚠️ GPA and Assignment Score are both 0 — please enter real values.")
            for w in _warns:
                st.warning(w)

            with st.spinner("Analyzing student profile..."):
                _gender_enc = 0 if gender == "Female" else 1
                _dept_map   = {"Business": 0, "Computer Science": 1, "Engineering": 2,
                               "Natural Science": 3, "Social Science": 4}
                _income_map = {"High": 0, "Low": 1, "Medium": 2}

                _student = {
                    'Attendance_Rate':   attendance,
                    'GPA':               gpa,
                    'Assignment_Score':  assignment,
                    'Previous_Failures': prev_fail,
                    'Family_Income':     _income_map[income],
                    'Gender':            _gender_enc,
                    'Department':        _dept_map[department]
                }
                _result   = predict_student(_student)
                prob_pct  = _result['dropout_probability'] * 100
                is_risk   = _result['prediction'] == "At Risk"
                risk_lvl  = ("High 🔴" if prob_pct > 66
                             else ("Medium 🟡" if prob_pct > 33 else "Low 🟢"))

            if is_risk:
                st.markdown(f"""
                <div class="result-risk">
                    <div class="result-title">⚠️ At Risk of Dropout</div>
                    <div class="result-desc">
                        This student shows significant dropout risk factors.
                        Early academic intervention is strongly recommended.
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                    <div class="result-title">✅ Not At Risk</div>
                    <div class="result-desc">
                        This student is likely to continue their academic program.
                        Continue monitoring for any changes in performance.
                    </div>
                </div>""", unsafe_allow_html=True)

            # Probability gauge bar
            fig, ax = plt.subplots(figsize=(6, 1.0))
            fig.patch.set_facecolor('#0d1235')
            ax.set_facecolor('#0d1235')
            bar_clr = '#dc2626' if is_risk else '#16a34a'
            ax.barh([''], [prob_pct], color=bar_clr, height=0.5, zorder=3)
            ax.barh([''], [100 - prob_pct], left=[prob_pct],
                    color=(1, 1, 1, 0.07), height=0.5, zorder=2)
            ax.axvline(50, color=(1, 1, 1, 0.25), linestyle='--',
                       linewidth=1.2, zorder=4)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Dropout Probability (%)", color='#94a3b8', fontsize=8)
            ax.tick_params(colors='#94a3b8', labelsize=7, left=False, labelleft=False)
            for sp in ax.spines.values():
                sp.set_color((1, 1, 1, 0.08))
            _tx = min(prob_pct / 2, 44)
            ax.text(_tx, 0, f"{prob_pct:.1f}%",
                    ha='center', va='center', color='white',
                    fontweight='bold', fontsize=11)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Mini metrics
            r1, r2, r3 = st.columns(3)
            r1.metric("Probability", f"{prob_pct:.1f}%")
            r2.metric("Risk Level",  risk_lvl)
            r3.metric("Decision",    _result['prediction'])

        else:
            st.markdown("""
            <div style="text-align:center;padding:100px 20px 80px;
                        color:rgba(255,255,255,0.2);font-size:0.9rem;line-height:1.8;">
                <div style="font-size:2.5rem;margin-bottom:16px;opacity:0.4;">🎯</div>
                Fill in the student form<br>and click<br>
                <strong style="color:rgba(255,255,255,0.35);">Predict Dropout Risk</strong>
                <br>to see results here
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Retrain section
    st.markdown("""
    <div style="background:#080c24;padding:24px 60px 40px;
                border-top:1px solid rgba(255,255,255,0.06);">
        <div style="font-size:0.78rem;color:rgba(255,255,255,0.35);
                    text-align:center;margin-bottom:12px;">
            Model trained on synthetic data · 500 records · 80/20 split
        </div>
    </div>
    """, unsafe_allow_html=True)
    _, _btn_col, _ = st.columns([2.5, 1, 2.5])
    with _btn_col:
        if st.button("🔄  Retrain Model", width='stretch'):
            with st.spinner("Training model..."):
                _m2, _s2, _Xt2, _yt2 = train()
                evaluate(_m2, _Xt2, _yt2)
                load_model_cached.clear()
            st.success("✅ Model retrained successfully!")
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# SERVICES PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'services':

    st.markdown("""
    <div class="page-wrap">
        <div class="page-header">
            <div class="section-badge">✦ What We Offer</div>
            <div class="section-title">Our Services</div>
            <div class="section-sub">
                Intelligent tools designed to help educational institutions
                identify and support at-risk students early.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='background:#0a0f2e;padding:0 52px 16px;'>",
                unsafe_allow_html=True)

    # Row 1
    sv1, sv2, sv3 = st.columns(3)
    for col, icon, title, desc, color in [
        (sv1, "🔮", "Dropout Prediction",
         "Enter a student's academic and demographic data to instantly predict dropout risk using our trained Logistic Regression model.",
         "#3b82f6"),
        (sv2, "📊", "Model Evaluation",
         "View detailed performance metrics including Accuracy, Precision, Recall, F1-Score, and Confusion Matrix for the trained model.",
         "#8b5cf6"),
        (sv3, "📁", "Dataset Analysis",
         "Explore the student dataset with visual charts showing dropout distribution, GPA analysis, and attendance patterns.",
         "#10b981"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.09);
                    border-top:3px solid {color};border-radius:16px;
                    padding:36px 28px;margin:8px;text-align:center;min-height:260px;">
            <div style="font-size:2.4rem;margin-bottom:16px;">{icon}</div>
            <div style="font-size:1.02rem;font-weight:700;color:white;margin-bottom:10px;">{title}</div>
            <div style="font-size:0.86rem;color:rgba(255,255,255,0.52);line-height:1.68;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Row 2
    sv4, sv5, sv6 = st.columns(3)
    for col, icon, title, desc, color in [
        (sv4, "🧠", "Logistic Regression",
         "Uses Logistic Regression trained on 500 student records with 7 key features to deliver accurate, interpretable predictions.",
         "#f59e0b"),
        (sv5, "💾", "Model Serialization",
         "Trained model and scaler are saved using Joblib (model.pkl, scaler.pkl) for fast loading without retraining each session.",
         "#ef4444"),
        (sv6, "📈", "Performance Benchmarking",
         "Compare results against minimum targets (≥75% accuracy) and good performance benchmarks (≥85% accuracy) with visual charts.",
         "#06b6d4"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.09);
                    border-top:3px solid {color};border-radius:16px;
                    padding:36px 28px;margin:8px;text-align:center;min-height:260px;">
            <div style="font-size:2.4rem;margin-bottom:16px;">{icon}</div>
            <div style="font-size:1.02rem;font-weight:700;color:white;margin-bottom:10px;">{title}</div>
            <div style="font-size:0.86rem;color:rgba(255,255,255,0.52);line-height:1.68;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Live Analytics ────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:#080c24;padding:48px 0 20px;">
        <div class="section-badge" style="display:block;text-align:center;
             margin-bottom:12px;">✦ Analytics</div>
        <div class="section-title" style="text-align:center;">Live Analytics</div>
        <div class="section-sub" style="text-align:center;padding:0 60px;">
            Generated from the trained model and dataset
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='background:#080c24;padding:24px 52px 48px;'>",
                unsafe_allow_html=True)
    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        st.markdown("<p style='color:rgba(255,255,255,0.65);font-weight:700;"
                    "font-size:0.95rem;margin-bottom:10px;'>🔍 Confusion Matrix</p>",
                    unsafe_allow_html=True)
        if os.path.exists('outputs/confusion_matrix.png'):
            st.image('outputs/confusion_matrix.png', width='stretch')

        st.markdown("<p style='color:rgba(255,255,255,0.65);font-weight:700;"
                    "font-size:0.95rem;margin-top:28px;margin-bottom:10px;'>"
                    "🏆 Feature Importance</p>", unsafe_allow_html=True)
        if os.path.exists('outputs/feature_importance.png'):
            st.image('outputs/feature_importance.png', width='stretch')

    with ch2:
        st.markdown("<p style='color:rgba(255,255,255,0.65);font-weight:700;"
                    "font-size:0.95rem;margin-bottom:10px;'>⚖️ Model Comparison</p>",
                    unsafe_allow_html=True)
        if os.path.exists('outputs/model_comparison.png'):
            st.image('outputs/model_comparison.png', width='stretch')

        st.markdown("<p style='color:rgba(255,255,255,0.65);font-weight:700;"
                    "font-size:0.95rem;margin-top:28px;margin-bottom:12px;'>"
                    "🔄 5-Fold Cross-Validation</p>", unsafe_allow_html=True)
        if os.path.exists('outputs/cv_scores.npy'):
            cv_scores = np.load('outputs/cv_scores.npy')
            cv_df = pd.DataFrame({
                'Fold':     [f'Fold {i+1}' for i in range(len(cv_scores))],
                'Accuracy': [f'{s:.2%}' for s in cv_scores],
            })
            st.table(cv_df)
            st.markdown(
                f"<div style='background:rgba(59,130,246,0.12);"
                f"border:1px solid rgba(59,130,246,0.28);border-radius:10px;"
                f"padding:14px 20px;color:#93c5fd;font-size:0.92rem;margin-top:8px;'>"
                f"<strong>Mean Accuracy: {cv_scores.mean():.2%}</strong>"
                f"&nbsp; ± &nbsp;{cv_scores.std():.2%}</div>",
                unsafe_allow_html=True)
        else:
            st.info("Run `python model.py` to generate cross-validation results.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        Madda Walabu University &nbsp;·&nbsp; College of Computing &nbsp;·&nbsp; 2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# ABOUT PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'about':

    st.markdown("""
    <div class="page-wrap">
        <div class="page-header">
            <div class="section-badge" style="background:rgba(139,92,246,0.12);
                 border-color:rgba(139,92,246,0.3);color:#c4b5fd;">✦ Our Story</div>
            <div class="section-title">About This Project</div>
            <div class="section-sub">
                A final-year Computer Science project at Madda Walabu University
                applying machine learning to a real educational challenge.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='background:#0a0f2e;padding:0 52px 32px;'>",
                unsafe_allow_html=True)
    ab1, ab2 = st.columns([3, 2], gap="large")

    with ab1:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.09);
                    border-radius:16px;padding:40px;">
            <div style="font-size:0.72rem;font-weight:700;color:#60a5fa;
                        letter-spacing:0.12em;text-transform:uppercase;margin-bottom:20px;">
                📖 Project Overview
            </div>
            <p style="font-size:0.97rem;color:rgba(255,255,255,0.78);line-height:1.82;margin-bottom:18px;">
                Student dropout is a significant challenge for educational institutions worldwide.
                When students leave academic programs before completion, it negatively affects
                institutional performance, educational planning, and student career development.
            </p>
            <p style="font-size:0.97rem;color:rgba(255,255,255,0.78);line-height:1.82;margin-bottom:18px;">
                This project builds a
                <strong style="color:#60a5fa;">Machine Learning-Based Early Prediction
                of Student Dropout</strong> system using Logistic Regression. The system
                analyzes student attendance, GPA, assignment scores, previous failures, and
                demographic characteristics to identify at-risk students before it's too late.
            </p>
            <p style="font-size:0.97rem;color:rgba(255,255,255,0.78);line-height:1.82;">
                By enabling early identification, institutions can shift from reactive approaches
                to <strong style="color:#a78bfa;">proactive support strategies</strong> that
                improve student retention and academic outcomes.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with ab2:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.09);
                    border-radius:16px;padding:36px;margin-bottom:16px;">
            <div style="font-size:0.72rem;font-weight:700;color:#a78bfa;
                        letter-spacing:0.12em;text-transform:uppercase;margin-bottom:20px;">
                👥 Project Team
            </div>
            <div style="display:flex;align-items:center;gap:14px;margin-bottom:20px;
                        padding-bottom:20px;border-bottom:1px solid rgba(255,255,255,0.07);">
                <div style="width:44px;height:44px;background:linear-gradient(135deg,#3b82f6,#6366f1);
                            border-radius:50%;display:flex;align-items:center;
                            justify-content:center;font-size:1.1rem;flex-shrink:0;">👤</div>
                <div>
                    <div style="font-size:0.98rem;font-weight:700;color:white;">Mulisa Zenbaba</div>
                    <div style="font-size:0.8rem;color:rgba(255,255,255,0.45);">UGR/54247/16</div>
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:14px;">
                <div style="width:44px;height:44px;background:linear-gradient(135deg,#8b5cf6,#a78bfa);
                            border-radius:50%;display:flex;align-items:center;
                            justify-content:center;font-size:1.1rem;flex-shrink:0;">👤</div>
                <div>
                    <div style="font-size:0.98rem;font-weight:700;color:white;">Ashetu Asefa</div>
                    <div style="font-size:0.8rem;color:rgba(255,255,255,0.45);">UGR/54176/16</div>
                </div>
            </div>
        </div>
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.09);
                    border-radius:16px;padding:36px;">
            <div style="font-size:0.72rem;font-weight:700;color:#10b981;
                        letter-spacing:0.12em;text-transform:uppercase;margin-bottom:20px;">
                🏫 Institution
            </div>
            <div style="font-size:1rem;font-weight:700;color:white;margin-bottom:8px;">
                Madda Walabu University</div>
            <div style="font-size:0.86rem;color:rgba(255,255,255,0.52);line-height:1.75;">
                College of Computing<br>
                Department of Computer Science<br>
                Supervisor: <span style="color:rgba(255,255,255,0.72);">Shume B.</span><br>
                Academic Year: 2026
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Tech stack
    st.markdown("""
    <div style="background:#080c24;padding:40px 0 16px;text-align:center;">
        <div style="font-size:0.72rem;font-weight:700;color:#60a5fa;
                    letter-spacing:0.1em;text-transform:uppercase;margin-bottom:12px;">
            🛠 Technology Stack</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='background:#080c24;padding:0 52px 48px;'>",
                unsafe_allow_html=True)
    t1, t2, t3, t4 = st.columns(4)
    for col, icon, label, val in [
        (t1, "🐍", "Language",   "Python 3.9+"),
        (t2, "🤖", "Algorithm",  "Logistic Regression"),
        (t3, "🌐", "Interface",  "Streamlit"),
        (t4, "💾", "Serializer", "Joblib"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.09);
                    border-radius:12px;padding:28px 20px;
                    text-align:center;margin:4px;">
            <div style="font-size:2rem;margin-bottom:12px;">{icon}</div>
            <div style="font-size:0.7rem;color:rgba(255,255,255,0.38);
                        text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">{label}</div>
            <div style="font-size:0.92rem;font-weight:700;color:white;">{val}</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        Madda Walabu University &nbsp;·&nbsp; College of Computing &nbsp;·&nbsp; 2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# CONTACT PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'contact':

    st.markdown("""
    <div class="page-wrap">
        <div class="page-header">
            <div class="section-badge" style="background:rgba(16,185,129,0.12);
                 border-color:rgba(16,185,129,0.3);color:#6ee7b7;">✦ Reach Us</div>
            <div class="section-title">Contact Us</div>
            <div class="section-sub">
                Have questions about the project? Get in touch with the development team.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='background:#0a0f2e;padding:0 52px 48px;'>",
                unsafe_allow_html=True)
    cc1, cc2, cc3 = st.columns(3)
    for col, icon, label, value, color, hint in [
        (cc1, "📞", "Phone",    "0949923519",            "#3b82f6", "Call or WhatsApp"),
        (cc2, "✉️", "Email",   "aasmzm@80gmail.com",    "#8b5cf6", "We reply within 24h"),
        (cc3, "📍", "Location", "Robe, Oromia, Ethiopia", "#10b981", "Madda Walabu University"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.09);
                    border-top:3px solid {color};
                    border-radius:16px;padding:44px 24px;
                    text-align:center;margin:8px;">
            <div style="font-size:2.6rem;margin-bottom:18px;">{icon}</div>
            <div style="font-size:0.7rem;font-weight:700;color:{color};
                        letter-spacing:0.12em;text-transform:uppercase;
                        margin-bottom:12px;">{label}</div>
            <div style="font-size:1.05rem;font-weight:700;color:white;
                        margin-bottom:8px;">{value}</div>
            <div style="font-size:0.78rem;color:rgba(255,255,255,0.35);">{hint}</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        Madda Walabu University &nbsp;·&nbsp; College of Computing &nbsp;·&nbsp; 2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIGN IN PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'signin':

    st.markdown("""
    <div style="min-height:100vh;
                background:radial-gradient(ellipse 70% 50% at 50% 0%,
                rgba(59,130,246,0.14) 0%,transparent 60%),#0a0f2e;
                padding:80px 20px 40px;">
    </div>
    """, unsafe_allow_html=True)

    _, si_col, _ = st.columns([1, 1.1, 1])
    with si_col:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.05);
                    border:1px solid rgba(255,255,255,0.11);
                    border-radius:20px;padding:48px 44px 40px;text-align:center;
                    box-shadow:0 24px 80px rgba(0,0,0,0.4);">
            <div style="width:64px;height:64px;
                        background:linear-gradient(135deg,#1a3c6e,#3b82f6);
                        border-radius:16px;margin:0 auto 18px;
                        display:flex;align-items:center;
                        justify-content:center;font-size:1.8rem;">🎓</div>
            <div style="font-size:1.55rem;font-weight:800;color:white;margin-bottom:8px;">
                Welcome Back</div>
            <div style="font-size:0.88rem;color:rgba(255,255,255,0.45);margin-bottom:36px;">
                Sign in to your MWU Dropout AI account
            </div>
        </div>
        """, unsafe_allow_html=True)

        email    = st.text_input("📧  Email Address", placeholder="you@example.com")
        password = st.text_input("🔒  Password", placeholder="Enter your password",
                                 type="password")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        if st.button("Sign In →", width='stretch'):
            if email and password:
                st.success("✅ Signed in successfully! Welcome.")
                st.balloons()
            else:
                st.error("Please enter both email and password.")

        st.markdown("""
        <div style="text-align:center;margin-top:24px;
                    font-size:0.83rem;color:rgba(255,255,255,0.38);">
            Don't have an account? &nbsp;
            <span style="color:#60a5fa;cursor:pointer;">Contact your administrator</span>
        </div>
        """, unsafe_allow_html=True)
