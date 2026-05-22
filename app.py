"""
Student Dropout Prediction System — Dark Blue Hero UI
Madda Walabu University · 2026
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
import os

from model import train, evaluate, FEATURES, TARGET, preprocess, load_data, select_features
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Machine Learning-Based Early Prediction of Student Dropout",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Auto-train silently on first run ──────────────────────────────────────────
if not os.path.exists('model.pkl'):
    if not os.path.exists('student_dropout_dataset.csv'):
        import generate_dataset  # noqa
    m, s, Xt, yt = train()
    evaluate(m, Xt, yt)

# ── Session state for page routing ───────────────────────────────────────────
if 'page' not in st.session_state:
    st.session_state.page = 'home'

def go(p):
    st.session_state.page = p
    st.rerun()

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

/* Hide streamlit default elements */
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding: 0 !important; max-width: 100% !important;}
[data-testid="stAppViewContainer"] {background: #0a0f2e;}
[data-testid="stVerticalBlock"] {gap: 0 !important;}

* {font-family: 'Inter', sans-serif;}

/* ── NAVBAR ── */
.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 48px;
    background: #ffffff;
    border-bottom: 1px solid #e5e7eb;
    position: sticky; top: 0; z-index: 999;
    box-shadow: 0 1px 8px rgba(0,0,0,0.06);
}
.nav-left {
    display: flex; align-items: center; gap: 12px;
    flex-shrink: 0;
}
.nav-icon {
    width: 40px; height: 40px;
    background: #1a3c6e;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; flex-shrink: 0;
}
.nav-logo {
    font-size: 0.95rem; font-weight: 800;
    color: #111827; letter-spacing: -0.01em;
    white-space: nowrap;
}
.nav-links {
    display: flex; gap: 36px;
    align-items: center;
}
.nav-link {
    color: #374151;
    font-size: 0.92rem; font-weight: 500;
    cursor: pointer; text-decoration: none;
    white-space: nowrap;
    transition: color 0.2s;
}
.nav-link:hover { color: #1a3c6e; }
.nav-signin {
    background: #1a3c6e;
    color: white; font-size: 0.9rem; font-weight: 700;
    padding: 10px 26px; border-radius: 10px;
    cursor: pointer; white-space: nowrap;
    box-shadow: 0 2px 8px rgba(26,60,110,0.3);
    flex-shrink: 0;
}

/* ── HERO ── */
.hero {
    min-height: 88vh;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    text-align: center;
    padding: 60px 40px;
    background: radial-gradient(ellipse 80% 60% at 50% 40%,
        rgba(59,130,246,0.25) 0%,
        rgba(99,102,241,0.12) 40%,
        transparent 70%),
        #0a0f2e;
    position: relative; overflow: hidden;
}
.hero::before {
    content:'';
    position:absolute; top:20%; left:50%;
    transform:translate(-50%,-50%);
    width:500px; height:300px;
    background: radial-gradient(ellipse, rgba(251,146,60,0.18) 0%, transparent 70%);
    pointer-events:none;
}
.hero-badge {
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(59,130,246,0.15);
    border: 1px solid rgba(59,130,246,0.4);
    color: #93c5fd; font-size: 0.8rem; font-weight: 600;
    padding: 8px 20px; border-radius: 30px;
    margin-bottom: 28px; letter-spacing: 0.04em;
}
.hero-title {
    font-size: 3.8rem; font-weight: 800;
    color: white; line-height: 1.15;
    margin: 0 0 20px 0;
    text-shadow: 0 0 60px rgba(59,130,246,0.4);
}
.hero-title span {
    background: linear-gradient(135deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-size: 1.05rem; color: rgba(255,255,255,0.6);
    max-width: 560px; line-height: 1.7; margin: 0 0 40px 0;
}
.hero-buttons {display:flex; gap:16px; justify-content:center; flex-wrap:wrap;}
.btn-primary {
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    color: white; font-size: 0.95rem; font-weight: 600;
    padding: 14px 32px; border-radius: 50px;
    border: none; cursor: pointer;
    box-shadow: 0 8px 32px rgba(59,130,246,0.4);
    transition: transform 0.2s, box-shadow 0.2s;
    text-decoration: none; display: inline-block;
}
.btn-primary:hover {transform:translateY(-2px); box-shadow:0 12px 40px rgba(59,130,246,0.5);}
.btn-secondary {
    background: transparent;
    color: white; font-size: 0.95rem; font-weight: 600;
    padding: 13px 32px; border-radius: 50px;
    border: 1px solid rgba(255,255,255,0.3); cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    text-decoration: none; display: inline-block;
}
.btn-secondary:hover {border-color:white; background:rgba(255,255,255,0.05);}

/* ── STATS ROW ── */
.stats-row {
    display: flex; justify-content: center; gap: 48px;
    padding: 32px 60px;
    background: rgba(255,255,255,0.03);
    border-top: 1px solid rgba(255,255,255,0.06);
    border-bottom: 1px solid rgba(255,255,255,0.06);
}
.stat-item {text-align:center;}
.stat-value {font-size:2rem; font-weight:800; color:white;}
.stat-label {font-size:0.8rem; color:rgba(255,255,255,0.5); margin-top:4px; letter-spacing:0.05em;}

/* ── SECTION ── */
.section {padding: 64px 60px; background: #0a0f2e;}
.section-dark {padding: 64px 60px; background: #080c24;}
.section-title {
    font-size: 2rem; font-weight: 800; color: white;
    text-align: center; margin-bottom: 8px;
}
.section-sub {
    font-size: 0.95rem; color: rgba(255,255,255,0.5);
    text-align: center; margin-bottom: 48px;
}

/* ── PREDICT PAGE ── */
.predict-page {
    min-height: 100vh;
    background: radial-gradient(ellipse 70% 50% at 50% 0%,
        rgba(59,130,246,0.15) 0%, transparent 60%), #0a0f2e;
    padding: 48px 60px;
}
.predict-title {
    font-size: 2.2rem; font-weight: 800; color: white;
    margin-bottom: 8px;
}
.predict-sub {font-size:0.95rem; color:rgba(255,255,255,0.5); margin-bottom:40px;}

/* ── FORM CARD ── */
.form-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px; padding: 32px;
    backdrop-filter: blur(10px);
}
.form-section-title {
    font-size: 0.8rem; font-weight: 700;
    color: #60a5fa; letter-spacing: 0.1em;
    text-transform: uppercase; margin-bottom: 20px;
}

/* ── RESULT CARD ── */
.result-risk {
    background: linear-gradient(135deg, rgba(220,38,38,0.15), rgba(239,68,68,0.08));
    border: 1px solid rgba(220,38,38,0.4);
    border-radius: 16px; padding: 28px 32px; margin: 24px 0;
}
.result-safe {
    background: linear-gradient(135deg, rgba(22,163,74,0.15), rgba(34,197,94,0.08));
    border: 1px solid rgba(22,163,74,0.4);
    border-radius: 16px; padding: 28px 32px; margin: 24px 0;
}
.result-title {font-size:1.5rem; font-weight:800; color:white; margin:0 0 8px 0;}
.result-desc {font-size:0.9rem; color:rgba(255,255,255,0.65); margin:0;}

/* ── METRIC CARD ── */
.mcard {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px; padding: 24px 20px;
    text-align: center;
}
.mcard-val {font-size:2.2rem; font-weight:800; color:white;}
.mcard-lbl {font-size:0.75rem; color:rgba(255,255,255,0.45);
            text-transform:uppercase; letter-spacing:0.08em; margin-top:6px;}

/* ── STREAMLIT OVERRIDES ── */
.stSlider > div > div > div {background: rgba(59,130,246,0.3) !important;}
.stSelectbox > div > div {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    color: white !important; border-radius: 10px !important;
}
label {color: rgba(255,255,255,0.8) !important; font-size:0.88rem !important;}
div[data-testid="stMetricValue"] {color: white !important; font-size:1.8rem !important;}
div[data-testid="stMetricLabel"] {color: rgba(255,255,255,0.5) !important;}
</style>
""", unsafe_allow_html=True)

# ── NAVBAR ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Navbar wrapper */
#navbar-row {
    background: #ffffff;
    border-bottom: 2px solid #e5e7eb;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    padding: 0;
    margin: 0;
}
/* Override ALL stButton inside navbar only */
#navbar-row button {
    background: transparent !important;
    border: none !important;
    color: #1e293b !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    padding: 16px 10px !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    width: 100% !important;
    border-bottom: 3px solid transparent !important;
    transition: all 0.2s !important;
}
#navbar-row button:hover {
    color: #1a3c6e !important;
    background: #f8fafc !important;
    border-bottom: 3px solid #1a3c6e !important;
}
/* Sign In — last button */
#navbar-row > div:last-child button {
    background: #1a3c6e !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    padding: 12px 20px !important;
    border-bottom: none !important;
    box-shadow: 0 3px 10px rgba(26,60,110,0.4) !important;
    margin: 6px 0 !important;
}
#navbar-row > div:last-child button:hover {
    background: #2563a8 !important;
    transform: translateY(-1px) !important;
}
</style>
""", unsafe_allow_html=True)

# Logo
st.markdown("""
<div style="background:#ffffff;padding:14px 32px 0 32px;
            display:flex;align-items:center;gap:14px;
            border-bottom:0;">
    <div style="width:42px;height:42px;background:linear-gradient(135deg,#1a3c6e,#2563a8);
                border-radius:10px;display:flex;align-items:center;
                justify-content:center;font-size:1.3rem;flex-shrink:0;">🎓</div>
    <div style="font-size:1rem;font-weight:800;color:#0f172a;letter-spacing:-0.01em;">
        ML-Based Student Dropout Prediction</div>
</div>
""", unsafe_allow_html=True)

# Nav buttons row — use unique container
with st.container():
    st.markdown('<div id="navbar-row">', unsafe_allow_html=True)
    n0,n1,n2,n3,n4,n5,n6 = st.columns([0.8, 1, 1, 1, 1, 1, 1])
    with n1:
        if st.button("🏠  Home",      key="nav_home"):     go('home')
    with n2:
        if st.button("🔍  Predict",   key="nav_predict"):  go('predict')
    with n3:
        if st.button("🛠  Services",  key="nav_services"): go('services')
    with n4:
        if st.button("ℹ️  About",    key="nav_about"):    go('about')
    with n5:
        if st.button("📬  Contact",   key="nav_contact"):  go('contact')
    with n6:
        if st.button("🔐  Sign In",   key="nav_signin"):   go('signin')
    st.markdown('</div>', unsafe_allow_html=True)

page = st.session_state.page

# ══════════════════════════════════════════════════════════════════════════════
# HOME PAGE
# ══════════════════════════════════════════════════════════════════════════════
if page == 'home':

    # Hero
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">✦ AI-Powered · Logistic Regression</div>
        <h1 class="hero-title">Machine Learning-Based Early<br>Prediction of <span>Student Dropout</span></h1>
        <p class="hero-sub">
            A machine learning system built on student academic and demographic data
            using Logistic Regression — developed at Madda Walabu University, 2026.
        </p>
        <div class="hero-buttons">
            <span style="font-size:0.85rem;color:rgba(255,255,255,0.5)">
                ↑ Click "Predict" above to get started
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Stats row
    if os.path.exists('student_dropout_dataset.csv'):
        data_s = pd.read_csv('student_dropout_dataset.csv')
        n_rec   = len(data_s)
        d_rate  = f"{data_s['Dropout_Status'].mean():.0%}"
    else:
        n_rec, d_rate = 500, "~35%"

    acc_disp = "—"
    if os.path.exists('model.pkl') and os.path.exists('student_dropout_dataset.csv'):
        try:
            mo = joblib.load('model.pkl')
            so = joblib.load('scaler.pkl')
            d2 = preprocess(pd.read_csv('student_dropout_dataset.csv'))
            X2, y2 = select_features(d2)
            _, Xt2, _, yt2 = train_test_split(so.transform(X2), y2,
                                               test_size=0.2, random_state=42, stratify=y2)
            acc_disp = f"{accuracy_score(yt2, mo.predict(Xt2)):.0%}"
        except Exception:
            pass

    st.markdown(f"""
    <div class="stats-row">
        <div class="stat-item">
            <div class="stat-value">{n_rec}</div>
            <div class="stat-label">STUDENT RECORDS</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">7</div>
            <div class="stat-label">INPUT FEATURES</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{acc_disp}</div>
            <div class="stat-label">MODEL ACCURACY</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{d_rate}</div>
            <div class="stat-label">DROPOUT RATE</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">80/20</div>
            <div class="stat-label">TRAIN/TEST SPLIT</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # How it works
    st.markdown("""
    <div class="section-dark">
        <div class="section-title">How It Works</div>
        <div class="section-sub">Three simple steps to predict student dropout risk</div>
    </div>
    """, unsafe_allow_html=True)

    hw1, hw2, hw3 = st.columns(3)
    for col, num, icon, title, desc in [
        (hw1, "01", "📥", "Enter Student Data",
         "Input academic info: GPA, attendance, assignment scores, previous failures, and demographic details."),
        (hw2, "02", "🧠", "AI Analysis",
         "The Logistic Regression model analyzes the data using learned patterns from 500 historical student records."),
        (hw3, "03", "📊", "Get Prediction",
         "Receive an instant dropout risk prediction with probability score and risk level indicator."),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                    border-radius:16px;padding:32px 28px;margin:8px;text-align:center;">
            <div style="font-size:0.75rem;font-weight:700;color:#60a5fa;
                        letter-spacing:0.15em;margin-bottom:16px;">{num}</div>
            <div style="font-size:2rem;margin-bottom:14px;">{icon}</div>
            <div style="font-size:1rem;font-weight:700;color:white;margin-bottom:10px;">{title}</div>
            <div style="font-size:0.85rem;color:rgba(255,255,255,0.5);line-height:1.6;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    # Model performance
    st.markdown("""
    <div class="section">
        <div class="section-title">Model Performance</div>
        <div class="section-sub">Evaluated on 20% held-out test data</div>
    </div>
    """, unsafe_allow_html=True)

    if os.path.exists('model.pkl') and os.path.exists('student_dropout_dataset.csv'):
        try:
            mo  = joblib.load('model.pkl')
            so  = joblib.load('scaler.pkl')
            d3  = preprocess(pd.read_csv('student_dropout_dataset.csv'))
            X3, y3 = select_features(d3)
            _, Xt3, _, yt3 = train_test_split(so.transform(X3), y3,
                                               test_size=0.2, random_state=42, stratify=y3)
            yp3 = mo.predict(Xt3)
            metrics = {
                "Accuracy":  accuracy_score(yt3, yp3),
                "Precision": precision_score(yt3, yp3, zero_division=0),
                "Recall":    recall_score(yt3, yp3, zero_division=0),
                "F1-Score":  f1_score(yt3, yp3, zero_division=0),
            }
            colors = ["#3b82f6", "#8b5cf6", "#10b981", "#f59e0b"]
            mc1, mc2, mc3, mc4 = st.columns(4)
            for col, (name, val), clr in zip([mc1,mc2,mc3,mc4], metrics.items(), colors):
                col.markdown(f"""
                <div class="mcard" style="border-top:3px solid {clr};">
                    <div class="mcard-val" style="color:{clr};">{val:.1%}</div>
                    <div class="mcard-lbl">{name}</div>
                </div>""", unsafe_allow_html=True)
        except Exception:
            st.info("Train the model to see metrics.")

    # Confusion matrix + Model comparison
    st.markdown("<div style='height:32px'></div>", unsafe_allow_html=True)
    img1, img2 = st.columns(2)
    with img1:
        if os.path.exists('outputs/confusion_matrix.png'):
            st.markdown("<p style='color:rgba(255,255,255,0.5);text-align:center;"
                        "font-size:0.85rem;margin-bottom:8px;'>Confusion Matrix</p>",
                        unsafe_allow_html=True)
            st.image('outputs/confusion_matrix.png', use_container_width=True)
    with img2:
        if os.path.exists('outputs/model_comparison.png'):
            st.markdown("<p style='color:rgba(255,255,255,0.5);text-align:center;"
                        "font-size:0.85rem;margin-bottom:8px;'>Model Comparison</p>",
                        unsafe_allow_html=True)
            st.image('outputs/model_comparison.png', use_container_width=True)

    # Contact Section
    st.markdown("""
    <div class="section-dark" id="contact">
        <div class="section-title">📬 Contact Us</div>
        <div class="section-sub">Get in touch with the project team</div>
    </div>
    """, unsafe_allow_html=True)

    ct1, ct2, ct3 = st.columns(3)
    for col, icon, label, value in [
        (ct1, "📞", "Phone",    "0949923519"),
        (ct2, "✉️", "Email",   "aasmzm@80gmail.com"),
        (ct3, "📍", "Location", "Robe, Oromia, Ethiopia"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.1);
                    border-radius:16px;padding:32px 24px;
                    text-align:center;margin:8px;">
            <div style="font-size:2.2rem;margin-bottom:14px;">{icon}</div>
            <div style="font-size:0.75rem;font-weight:700;color:#60a5fa;
                        letter-spacing:0.12em;text-transform:uppercase;
                        margin-bottom:10px;">{label}</div>
            <div style="font-size:1rem;font-weight:600;color:white;">{value}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:32px'></div>", unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div style="text-align:center;padding:48px 20px 32px;
                color:rgba(255,255,255,0.3);font-size:0.82rem;
                border-top:1px solid rgba(255,255,255,0.06);margin-top:48px;">
        Madda Walabu University &nbsp;·&nbsp; College of Computing &nbsp;·&nbsp;
        Mulisa Zenbaba &amp; Ashetu Asefa &nbsp;·&nbsp; 2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PREDICT PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'predict':

    st.markdown("""
    <div class="predict-page">
        <div class="predict-title">🔍 Student Risk Prediction</div>
        <div class="predict-sub">
            Enter the student's academic and demographic information below
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    form_col, result_col = st.columns([1, 1], gap="large")

    with form_col:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                    border-radius:16px;padding:28px 28px 8px 28px;">
            <div style="font-size:0.75rem;font-weight:700;color:#60a5fa;
                        letter-spacing:0.1em;text-transform:uppercase;
                        margin-bottom:20px;">📚 Academic Information</div>
        </div>
        """, unsafe_allow_html=True)

        attendance = st.slider("Attendance Rate (%)", 0.0, 100.0, 75.0, 0.5)
        gpa        = st.slider("GPA (0.0 – 4.0)", 0.0, 4.0, 2.5, 0.01)
        assignment = st.slider("Assignment Score (0 – 100)", 0.0, 100.0, 65.0, 0.5)
        prev_fail  = st.selectbox("Previous Failures", [0, 1, 2, 3, 4])

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.75rem;font-weight:700;color:#a78bfa;
                    letter-spacing:0.1em;text-transform:uppercase;
                    margin-bottom:12px;">👤 Demographic Information</div>
        """, unsafe_allow_html=True)

        gender     = st.selectbox("Gender", ["Female", "Male"])
        department = st.selectbox("Department", [
            "Business", "Computer Science", "Engineering",
            "Natural Science", "Social Science"
        ])
        income = st.selectbox("Family Income Level", ["High", "Low", "Medium"])

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        predict_btn = st.button("🔮 Predict Dropout Risk", use_container_width=True)

    with result_col:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.08);
                    border-radius:16px;padding:28px;min-height:420px;">
            <div style="font-size:0.75rem;font-weight:700;color:#60a5fa;
                        letter-spacing:0.1em;text-transform:uppercase;
                        margin-bottom:20px;">📊 Prediction Result</div>
        """, unsafe_allow_html=True)

        if predict_btn:
            from model import predict_student
            # Input validation
            warnings = []
            if attendance < 10:
                warnings.append("⚠️ Attendance rate seems too low — please verify.")
            if gpa == 0.0 and assignment == 0.0:
                warnings.append("⚠️ GPA and Assignment Score are both 0 — please enter real values.")
            for w in warnings:
                st.warning(w)

            with st.spinner("Analyzing student data..."):
                gender_enc = 0 if gender == "Female" else 1
                dept_map   = {"Business": 0, "Computer Science": 1, "Engineering": 2,
                              "Natural Science": 3, "Social Science": 4}
                income_map = {"High": 0, "Low": 1, "Medium": 2}

                student = {
                    'Attendance_Rate':   attendance,
                    'GPA':               gpa,
                    'Assignment_Score':  assignment,
                    'Previous_Failures': prev_fail,
                    'Family_Income':     income_map[income],
                    'Gender':            gender_enc,
                    'Department':        dept_map[department]
                }

                result   = predict_student(student)
                prob_pct = result['dropout_probability'] * 100
                is_risk  = result['prediction'] == "At Risk"
                risk_lvl = "High 🔴" if prob_pct > 66 else ("Medium 🟡" if prob_pct > 33 else "Low 🟢")

            if is_risk:
                st.markdown(f"""
                <div class="result-risk">
                    <div class="result-title">⚠️ At Risk of Dropout</div>
                    <div class="result-desc">Early intervention is strongly recommended
                    for this student.</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                    <div class="result-title">✅ Not At Risk</div>
                    <div class="result-desc">This student is likely to continue
                    their academic program.</div>
                </div>""", unsafe_allow_html=True)

            # Probability gauge
            fig, ax = plt.subplots(figsize=(6, 1.2))
            fig.patch.set_facecolor('#0d1235')
            ax.set_facecolor('#0d1235')
            bar_clr = '#dc2626' if is_risk else '#16a34a'
            ax.barh([''], [prob_pct], color=bar_clr, height=0.55, zorder=3)
            ax.barh([''], [100-prob_pct], left=[prob_pct],
                    color=(1, 1, 1, 0.08), height=0.55, zorder=2)
            ax.axvline(50, color=(1, 1, 1, 0.3),
                       linestyle='--', linewidth=1, zorder=4)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Dropout Probability (%)", color='white', fontsize=8)
            ax.tick_params(colors='white', labelsize=8, left=False, labelleft=False)
            for spine in ax.spines.values():
                spine.set_color((1, 1, 1, 0.1))
            ax.text(min(prob_pct/2, 45), 0, f"{prob_pct:.1f}%",
                    ha='center', va='center', color='white',
                    fontweight='bold', fontsize=12)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Mini metrics
            r1, r2, r3 = st.columns(3)
            r1.metric("Probability", f"{prob_pct:.1f}%")
            r2.metric("Risk Level",  risk_lvl)
            r3.metric("Decision",    result['prediction'])

        else:
            st.markdown("""
            <div style="text-align:center;padding:80px 20px;
                        color:rgba(255,255,255,0.25);font-size:0.9rem;">
                Fill in the form and click<br>
                <strong style="color:rgba(255,255,255,0.4)">Predict Dropout Risk</strong>
                <br>to see results here
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # Retrain button at bottom
    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([2, 1, 2])
    with btn_col:
        if st.button("🔄 Retrain Model", use_container_width=True):
            with st.spinner("Training..."):
                m, s, Xt, yt = train()
                evaluate(m, Xt, yt)
            st.success("✅ Model retrained!")
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# SERVICES PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'services':
    st.markdown("""
    <div style="min-height:100vh;background:#0a0f2e;padding:64px 60px;">
        <div style="text-align:center;margin-bottom:56px;">
            <div style="display:inline-block;background:rgba(59,130,246,0.15);
                        border:1px solid rgba(59,130,246,0.4);color:#93c5fd;
                        font-size:0.8rem;font-weight:600;padding:8px 20px;
                        border-radius:30px;margin-bottom:20px;letter-spacing:0.04em;">
                ✦ What We Offer
            </div>
            <div style="font-size:2.4rem;font-weight:800;color:white;margin-bottom:12px;">
                Our Services
            </div>
            <div style="font-size:1rem;color:rgba(255,255,255,0.5);max-width:520px;
                        margin:0 auto;line-height:1.7;">
                Intelligent tools designed to help educational institutions
                identify and support at-risk students early.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    for col, icon, title, desc, color in [
        (s1, "🔮", "Dropout Prediction",
         "Enter a student's academic and demographic data to instantly predict their dropout risk using our trained Logistic Regression model.",
         "#3b82f6"),
        (s2, "📊", "Model Evaluation",
         "View detailed performance metrics including Accuracy, Precision, Recall, F1-Score, and Confusion Matrix for the trained model.",
         "#8b5cf6"),
        (s3, "📁", "Dataset Analysis",
         "Explore the student dataset with visual charts showing dropout distribution, GPA analysis, and attendance patterns.",
         "#10b981"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                    border-top:3px solid {color};border-radius:16px;
                    padding:36px 28px;margin:8px;text-align:center;min-height:280px;">
            <div style="font-size:2.5rem;margin-bottom:18px;">{icon}</div>
            <div style="font-size:1.05rem;font-weight:700;color:white;margin-bottom:12px;">{title}</div>
            <div style="font-size:0.88rem;color:rgba(255,255,255,0.55);line-height:1.7;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:32px'></div>", unsafe_allow_html=True)
    s4, s5, s6 = st.columns(3)
    for col, icon, title, desc, color in [
        (s4, "🧠", "AI-Powered Analysis",
         "Uses Logistic Regression trained on 500 student records with 7 key features to deliver accurate, interpretable predictions.",
         "#f59e0b"),
        (s5, "💾", "Model Serialization",
         "Trained model and scaler are saved using Joblib (model.pkl, scaler.pkl) for fast loading without retraining.",
         "#ef4444"),
        (s6, "📈", "Performance Benchmarking",
         "Compare model results against minimum targets (≥75% accuracy) and good performance benchmarks (≥85% accuracy).",
         "#06b6d4"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                    border-top:3px solid {color};border-radius:16px;
                    padding:36px 28px;margin:8px;text-align:center;min-height:280px;">
            <div style="font-size:2.5rem;margin-bottom:18px;">{icon}</div>
            <div style="font-size:1.05rem;font-weight:700;color:white;margin-bottom:12px;">{title}</div>
            <div style="font-size:0.88rem;color:rgba(255,255,255,0.55);line-height:1.7;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Analytics Charts ──────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:#080c24;padding:40px 0 16px 0;margin-top:32px;">
        <div style="font-size:1.6rem;font-weight:800;color:white;
                    text-align:center;margin-bottom:8px;">📊 Live Analytics</div>
        <div style="font-size:0.9rem;color:rgba(255,255,255,0.45);
                    text-align:center;margin-bottom:32px;">
            Generated from the trained model and dataset
        </div>
    </div>
    """, unsafe_allow_html=True)

    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        st.markdown("<p style='color:rgba(255,255,255,0.7);font-weight:700;"
                    "font-size:1rem;margin-bottom:8px;'>🔍 Confusion Matrix</p>",
                    unsafe_allow_html=True)
        if os.path.exists('outputs/confusion_matrix.png'):
            st.image('outputs/confusion_matrix.png', use_container_width=True)

        st.markdown("<p style='color:rgba(255,255,255,0.7);font-weight:700;"
                    "font-size:1rem;margin-top:28px;margin-bottom:8px;'>"
                    "🏆 Feature Importance</p>",
                    unsafe_allow_html=True)
        if os.path.exists('outputs/feature_importance.png'):
            st.image('outputs/feature_importance.png', use_container_width=True)

    with ch2:
        st.markdown("<p style='color:rgba(255,255,255,0.7);font-weight:700;"
                    "font-size:1rem;margin-bottom:8px;'>⚖️ Model Comparison</p>",
                    unsafe_allow_html=True)
        if os.path.exists('outputs/model_comparison.png'):
            st.image('outputs/model_comparison.png', use_container_width=True)

        st.markdown("<p style='color:rgba(255,255,255,0.7);font-weight:700;"
                    "font-size:1rem;margin-top:28px;margin-bottom:12px;'>"
                    "🔄 5-Fold Cross-Validation</p>",
                    unsafe_allow_html=True)
        if os.path.exists('outputs/cv_scores.npy'):
            cv_scores = np.load('outputs/cv_scores.npy')
            cv_df = pd.DataFrame({
                'Fold':     [f'Fold {i+1}' for i in range(len(cv_scores))],
                'Accuracy': [f'{s:.2%}' for s in cv_scores],
            })
            st.table(cv_df)
            st.markdown(
                f"<div style='background:rgba(59,130,246,0.15);"
                f"border:1px solid rgba(59,130,246,0.3);border-radius:10px;"
                f"padding:14px 20px;color:#93c5fd;font-size:0.95rem;'>"
                f"<strong>Mean Accuracy: {cv_scores.mean():.2%}</strong>"
                f" &nbsp;±&nbsp; {cv_scores.std():.2%}</div>",
                unsafe_allow_html=True)
        else:
            st.info("Run python model.py to generate cross-validation results.")

    st.markdown("""
    <div style="text-align:center;padding:48px 20px 32px;
                color:rgba(255,255,255,0.3);font-size:0.82rem;
                border-top:1px solid rgba(255,255,255,0.06);margin-top:48px;">
        Madda Walabu University &nbsp;·&nbsp; College of Computing &nbsp;·&nbsp; 2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# ABOUT PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'about':
    st.markdown("""
    <div style="min-height:100vh;background:#0a0f2e;padding:64px 60px;">
        <div style="text-align:center;margin-bottom:56px;">
            <div style="display:inline-block;background:rgba(139,92,246,0.15);
                        border:1px solid rgba(139,92,246,0.4);color:#c4b5fd;
                        font-size:0.8rem;font-weight:600;padding:8px 20px;
                        border-radius:30px;margin-bottom:20px;">
                ✦ Our Story
            </div>
            <div style="font-size:2.4rem;font-weight:800;color:white;margin-bottom:12px;">
                About This Project
            </div>
            <div style="font-size:1rem;color:rgba(255,255,255,0.5);max-width:600px;
                        margin:0 auto;line-height:1.7;">
                A final-year Computer Science project at Madda Walabu University
                applying machine learning to solve a real educational challenge.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    ab1, ab2 = st.columns([3, 2], gap="large")
    with ab1:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                    border-radius:16px;padding:40px;">
            <div style="font-size:0.75rem;font-weight:700;color:#60a5fa;
                        letter-spacing:0.12em;text-transform:uppercase;margin-bottom:20px;">
                📖 Project Overview
            </div>
            <div style="font-size:1rem;color:rgba(255,255,255,0.8);line-height:1.8;margin-bottom:20px;">
                Student dropout is a significant challenge for educational institutions worldwide.
                When students leave their academic programs before completion, it negatively affects
                institutional performance, educational planning, and student career development.
            </div>
            <div style="font-size:1rem;color:rgba(255,255,255,0.8);line-height:1.8;margin-bottom:20px;">
                This project proposes a <strong style="color:#60a5fa;">Machine Learning-Based Early
                Prediction of Student Dropout</strong> system using Logistic Regression. The system
                analyzes student data such as attendance, GPA, assignment scores, previous failures,
                and demographic characteristics to identify at-risk students early.
            </div>
            <div style="font-size:1rem;color:rgba(255,255,255,0.8);line-height:1.8;">
                By enabling early intervention, institutions can move from reactive approaches
                to <strong style="color:#a78bfa;">proactive support strategies</strong> that
                improve student retention and academic outcomes.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with ab2:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                    border-radius:16px;padding:40px;margin-bottom:16px;">
            <div style="font-size:0.75rem;font-weight:700;color:#a78bfa;
                        letter-spacing:0.12em;text-transform:uppercase;margin-bottom:20px;">
                👥 Project Team
            </div>
            <div style="margin-bottom:20px;">
                <div style="font-size:1rem;font-weight:700;color:white;">Mulisa Zenbaba</div>
                <div style="font-size:0.85rem;color:rgba(255,255,255,0.5);">UGR/54247/16</div>
            </div>
            <div>
                <div style="font-size:1rem;font-weight:700;color:white;">Ashetu Asefa</div>
                <div style="font-size:0.85rem;color:rgba(255,255,255,0.5);">UGR/54176/16</div>
            </div>
        </div>
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                    border-radius:16px;padding:40px;">
            <div style="font-size:0.75rem;font-weight:700;color:#10b981;
                        letter-spacing:0.12em;text-transform:uppercase;margin-bottom:20px;">
                🏫 Institution
            </div>
            <div style="font-size:1rem;font-weight:700;color:white;margin-bottom:6px;">
                Madda Walabu University
            </div>
            <div style="font-size:0.88rem;color:rgba(255,255,255,0.55);line-height:1.6;">
                College of Computing<br>
                Department of Computer Science<br>
                Supervisor: Shume B.<br>
                Year: 2026
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:32px'></div>", unsafe_allow_html=True)
    t1, t2, t3, t4 = st.columns(4)
    for col, icon, label, val in [
        (t1, "🐍", "Language",   "Python 3.9+"),
        (t2, "🤖", "Algorithm",  "Logistic Regression"),
        (t3, "🌐", "Interface",  "Streamlit"),
        (t4, "💾", "Serializer", "Joblib"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                    border-radius:12px;padding:24px;text-align:center;margin:4px;">
            <div style="font-size:1.8rem;margin-bottom:10px;">{icon}</div>
            <div style="font-size:0.72rem;color:rgba(255,255,255,0.4);
                        text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px;">{label}</div>
            <div style="font-size:0.95rem;font-weight:700;color:white;">{val}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center;padding:48px 20px 32px;
                color:rgba(255,255,255,0.3);font-size:0.82rem;
                border-top:1px solid rgba(255,255,255,0.06);margin-top:48px;">
        Madda Walabu University &nbsp;·&nbsp; College of Computing &nbsp;·&nbsp; 2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# CONTACT PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'contact':
    st.markdown("""
    <div style="min-height:100vh;background:#0a0f2e;padding:64px 60px;">
        <div style="text-align:center;margin-bottom:56px;">
            <div style="display:inline-block;background:rgba(16,185,129,0.15);
                        border:1px solid rgba(16,185,129,0.4);color:#6ee7b7;
                        font-size:0.8rem;font-weight:600;padding:8px 20px;
                        border-radius:30px;margin-bottom:20px;">✦ Reach Us</div>
            <div style="font-size:2.4rem;font-weight:800;color:white;margin-bottom:12px;">
                Contact Us</div>
            <div style="font-size:1rem;color:rgba(255,255,255,0.5);max-width:480px;
                        margin:0 auto;line-height:1.7;">
                Have questions about the project? Get in touch with the team.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    cc1, cc2, cc3 = st.columns(3)
    for col, icon, label, value, color in [
        (cc1, "📞", "Phone",    "0949923519",           "#3b82f6"),
        (cc2, "✉️", "Email",   "aasmzm@80gmail.com",   "#8b5cf6"),
        (cc3, "📍", "Location", "Robe, Oromia, Ethiopia","#10b981"),
    ]:
        col.markdown(f"""
        <div style="background:rgba(255,255,255,0.04);
                    border:1px solid rgba(255,255,255,0.1);
                    border-top:3px solid {color};
                    border-radius:16px;padding:40px 24px;
                    text-align:center;margin:8px;">
            <div style="font-size:2.5rem;margin-bottom:16px;">{icon}</div>
            <div style="font-size:0.72rem;font-weight:700;color:{color};
                        letter-spacing:0.12em;text-transform:uppercase;
                        margin-bottom:12px;">{label}</div>
            <div style="font-size:1.05rem;font-weight:600;color:white;">{value}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center;padding:48px 20px 32px;
                color:rgba(255,255,255,0.3);font-size:0.82rem;
                border-top:1px solid rgba(255,255,255,0.06);margin-top:48px;">
        Madda Walabu University &nbsp;·&nbsp; College of Computing &nbsp;·&nbsp; 2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIGN IN PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'signin':
    st.markdown("""
    <div style="min-height:100vh;background:radial-gradient(ellipse 70% 50% at 50% 0%,
                rgba(59,130,246,0.15) 0%,transparent 60%),#0a0f2e;
                display:flex;align-items:center;justify-content:center;padding:64px 20px;">
    </div>
    """, unsafe_allow_html=True)

    _, signin_col, _ = st.columns([1, 1.2, 1])
    with signin_col:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);
                    border-radius:20px;padding:48px 40px;text-align:center;">
            <div style="font-size:2.5rem;margin-bottom:12px;">🎓</div>
            <div style="font-size:1.6rem;font-weight:800;color:white;margin-bottom:8px;">
                Welcome Back
            </div>
            <div style="font-size:0.9rem;color:rgba(255,255,255,0.5);margin-bottom:36px;">
                Sign in to your MWU Dropout AI account
            </div>
        </div>
        """, unsafe_allow_html=True)

        email    = st.text_input("📧 Email Address",    placeholder="you@example.com")
        password = st.text_input("🔒 Password",         placeholder="Enter your password",
                                 type="password")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        if st.button("Sign In →", use_container_width=True):
            if email and password:
                st.success("✅ Signed in successfully! Welcome.")
                st.balloons()
            else:
                st.error("Please enter both email and password.")

        st.markdown("""
        <div style="text-align:center;margin-top:24px;
                    font-size:0.85rem;color:rgba(255,255,255,0.4);">
            Don't have an account?
            <span style="color:#60a5fa;cursor:pointer;"> Contact your administrator</span>
        </div>
        """, unsafe_allow_html=True)
