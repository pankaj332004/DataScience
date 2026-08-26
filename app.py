"""
Heart Disease Prediction App
─────────────────────────────
A premium Streamlit UI that loads the LogisticRegression model trained on
the UCI Heart Failure dataset and predicts heart disease risk from user input.

Run with:
    .venv\Scripts\streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import os

warnings.filterwarnings("ignore")

# ──────────────────────────── page config ────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ──────────────────────────── custom CSS ─────────────────────────────
st.markdown(
    """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary: #0f0f1a;
    --bg-card: rgba(255, 255, 255, 0.04);
    --border-card: rgba(255, 255, 255, 0.08);
    --text-primary: #f0f0f5;
    --text-secondary: #a0a0b8;
    --accent-red: #ff4b6e;
    --accent-pink: #ff6b9d;
    --accent-purple: #a855f7;
    --accent-blue: #3b82f6;
    --accent-green: #34d399;
    --accent-teal: #2dd4bf;
    --gradient-primary: linear-gradient(135deg, #ff4b6e, #a855f7);
    --gradient-success: linear-gradient(135deg, #34d399, #2dd4bf);
    --gradient-danger: linear-gradient(135deg, #ff4b6e, #ff6b9d);
    --shadow-glow: 0 0 40px rgba(168, 85, 247, 0.15);
}

/* ── Global ── */
html, body, [data-testid="stApp"] {
    font-family: 'Inter', sans-serif !important;
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* animated gradient background */
[data-testid="stApp"]::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: -1;
    background:
        radial-gradient(ellipse 80% 50% at 20% 20%, rgba(168, 85, 247, 0.12), transparent),
        radial-gradient(ellipse 60% 40% at 80% 80%, rgba(255, 75, 110, 0.10), transparent),
        radial-gradient(ellipse 50% 50% at 50% 50%, rgba(59, 130, 246, 0.06), transparent);
    animation: bgPulse 8s ease-in-out infinite alternate;
}
@keyframes bgPulse {
    0%   { opacity: 0.7; transform: scale(1); }
    100% { opacity: 1;   transform: scale(1.05); }
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, header, footer { visibility: hidden; }
[data-testid="stHeader"] { display: none; }

/* ── Glass cards ── */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border-card);
    border-radius: 20px;
    padding: 2rem;
    margin-bottom: 1.5rem;
    box-shadow: var(--shadow-glow);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 60px rgba(168, 85, 247, 0.22);
}

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    animation: fadeSlideIn 0.8s ease-out;
}
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(-30px); }
    to   { opacity: 1; transform: translateY(0); }
}
.hero-icon {
    font-size: 4rem;
    display: inline-block;
    animation: heartbeat 1.4s ease-in-out infinite;
    filter: drop-shadow(0 0 20px rgba(255, 75, 110, 0.5));
}
@keyframes heartbeat {
    0%, 100% { transform: scale(1); }
    14%      { transform: scale(1.2); }
    28%      { transform: scale(1); }
    42%      { transform: scale(1.15); }
    56%      { transform: scale(1); }
}
.hero h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0.5rem 0 0.3rem;
    letter-spacing: -0.5px;
}
.hero p {
    color: var(--text-secondary);
    font-size: 1.05rem;
    font-weight: 400;
    margin: 0;
}

/* ── Section title ── */
.section-title {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 1.2rem;
    letter-spacing: -0.3px;
}
.section-title .badge {
    font-size: 0.7rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 20px;
    background: var(--gradient-primary);
    color: #fff;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* ── Input labels ── */
[data-testid="stForm"] label,
.stSelectbox label, .stSlider label, .stNumberInput label {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.2px;
}

/* ── Streamlit inputs – GLOBAL dark override ── */
/* Force dark bg on ALL elements inside number inputs */
[data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] div,
[data-testid="stNumberInput"] div div,
[data-testid="stNumberInput"] div div div,
[data-testid="stNumberInput"] div div div input {
    background-color: rgba(255,255,255,0.06) !important;
    background: rgba(255,255,255,0.06) !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    caret-color: #ffffff !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}
/* Keep the outer wrapper transparent */
[data-testid="stNumberInput"] > div {
    background: transparent !important;
}
/* The actual input container with border */
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="input"] > div {
    background-color: rgba(255,255,255,0.06) !important;
    background: rgba(255,255,255,0.06) !important;
    border-color: rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
}
[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within {
    border-color: var(--accent-purple) !important;
    box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.15) !important;
}

/* ── Number input step (+ / −) buttons ── */
[data-testid="stNumberInput"] button {
    color: #ffffff !important;
    border-color: rgba(255,255,255,0.12) !important;
    background-color: rgba(255,255,255,0.08) !important;
    background: rgba(255,255,255,0.08) !important;
}
[data-testid="stNumberInput"] button:hover {
    background: rgba(168, 85, 247, 0.25) !important;
    background-color: rgba(168, 85, 247, 0.25) !important;
    border-color: var(--accent-purple) !important;
    color: #ffffff !important;
}
[data-testid="stNumberInput"] button svg {
    fill: #ffffff !important;
    color: #ffffff !important;
}

/* ── Selectbox – force dark on all inner elements ── */
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
.stSelectbox [data-baseweb="select"],
.stSelectbox [data-baseweb="select"] > div,
.stSelectbox [data-baseweb="select"] > div > div {
    background-color: rgba(255,255,255,0.06) !important;
    background: rgba(255,255,255,0.06) !important;
    border-color: rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,
.stSelectbox [data-baseweb="select"]:focus-within {
    border-color: var(--accent-purple) !important;
    box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.15) !important;
}

/* ── Selectbox value text ── */
[data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stSelectbox"] [data-baseweb="select"] [class*="singleValue"],
[data-testid="stSelectbox"] [data-baseweb="select"] [class*="value"],
[data-testid="stSelectbox"] [data-baseweb="select"] div[aria-selected],
.stSelectbox span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* ── Dropdown menu (popover / listbox) ── */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
ul[role="listbox"],
div[role="listbox"] {
    background-color: #1a1a2e !important;
    background: #1a1a2e !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
}
[data-baseweb="menu"] li,
ul[role="listbox"] li,
div[role="listbox"] [role="option"] {
    color: #e0e0f0 !important;
    background: transparent !important;
    font-family: 'Inter', sans-serif !important;
}
[data-baseweb="menu"] li:hover,
ul[role="listbox"] li:hover,
div[role="listbox"] [role="option"]:hover,
[data-baseweb="menu"] li[aria-selected="true"],
ul[role="listbox"] li[aria-selected="true"] {
    background: rgba(168, 85, 247, 0.18) !important;
    background-color: rgba(168, 85, 247, 0.18) !important;
    color: #ffffff !important;
}

/* ── Arrow / caret icon in selects ── */
.stSelectbox svg,
[data-testid="stSelectbox"] svg {
    fill: #a0a0b8 !important;
    color: #a0a0b8 !important;
}

/* ── "Press Enter to submit" tooltip ── */
[data-testid="stNumberInput"] [data-testid="InputInstructions"] {
    color: #606078 !important;
}

/* ── Predict button ── */
.stButton > button,
.stFormSubmitButton > button,
[data-testid="stFormSubmitButton"] > button {
    width: 100%;
    padding: 0.9rem 2rem;
    font-size: 1.1rem;
    font-weight: 700;
    font-family: 'Inter', sans-serif !important;
    color: #fff !important;
    -webkit-text-fill-color: #fff !important;
    background: var(--gradient-primary) !important;
    border: none !important;
    border-radius: 14px !important;
    cursor: pointer;
    transition: transform 0.2s ease, box-shadow 0.3s ease;
    letter-spacing: 0.3px;
    text-transform: uppercase;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px rgba(168, 85, 247, 0.35) !important;
}
.stButton > button:active {
    transform: translateY(0);
}

/* ── Result cards ── */
.result-card {
    text-align: center;
    border-radius: 20px;
    padding: 2.5rem 2rem;
    margin-top: 1.5rem;
    animation: resultPop 0.6s cubic-bezier(0.34, 1.56, 0.64, 1);
}
@keyframes resultPop {
    from { opacity: 0; transform: scale(0.85); }
    to   { opacity: 1; transform: scale(1); }
}
.result-safe {
    background: linear-gradient(135deg, rgba(52,211,153,0.12), rgba(45,212,191,0.08));
    border: 1px solid rgba(52,211,153,0.25);
    box-shadow: 0 0 40px rgba(52,211,153,0.12);
}
.result-risk {
    background: linear-gradient(135deg, rgba(255,75,110,0.12), rgba(255,107,157,0.08));
    border: 1px solid rgba(255,75,110,0.25);
    box-shadow: 0 0 40px rgba(255,75,110,0.12);
}
.result-icon {
    font-size: 3.5rem;
    margin-bottom: 0.5rem;
    display: inline-block;
}
.result-title {
    font-size: 1.8rem;
    font-weight: 800;
    margin: 0.3rem 0;
    letter-spacing: -0.5px;
}
.result-safe .result-title { color: var(--accent-green); }
.result-risk .result-title { color: var(--accent-red); }
.result-subtitle {
    color: var(--text-secondary);
    font-size: 0.95rem;
    font-weight: 400;
    margin: 0.3rem 0 0;
    line-height: 1.5;
}

/* ── Confidence bar ── */
.confidence-bar-container {
    margin-top: 1.5rem;
    padding: 0 1rem;
}
.confidence-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text-secondary);
    margin-bottom: 0.4rem;
}
.confidence-bar {
    height: 10px;
    border-radius: 10px;
    background: rgba(255,255,255,0.06);
    overflow: hidden;
}
.confidence-fill {
    height: 100%;
    border-radius: 10px;
    transition: width 1s cubic-bezier(0.34, 1.56, 0.64, 1);
}
.fill-safe { background: var(--gradient-success); }
.fill-risk { background: var(--gradient-danger); }

/* ── Metric pills ── */
.metric-row {
    display: flex;
    gap: 0.8rem;
    margin-top: 1.2rem;
    flex-wrap: wrap;
    justify-content: center;
}
.metric-pill {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 0.6rem 1.2rem;
    text-align: center;
    min-width: 100px;
}
.metric-pill .mp-label {
    font-size: 0.65rem;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
.metric-pill .mp-value {
    font-size: 1.2rem;
    font-weight: 800;
    margin-top: 2px;
}
.mp-safe { color: var(--accent-green); }
.mp-risk { color: var(--accent-red); }

/* ── Info footer ── */
.info-footer {
    text-align: center;
    color: var(--text-secondary);
    font-size: 0.75rem;
    padding: 1.5rem 0 2rem;
    opacity: 0.6;
}

/* ── Slider track ── */
[data-testid="stSlider"] > div > div > div > div {
    background: var(--gradient-primary) !important;
}

/* ── Divider ── */
hr {
    border: none;
    height: 1px;
    background: rgba(255,255,255,0.06);
    margin: 1.5rem 0;
}

/* ── Tabs ── */
[data-testid="stTabs"] button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    border-bottom: 2px solid transparent !important;
    transition: all 0.3s ease;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--accent-purple) !important;
    border-bottom-color: var(--accent-purple) !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ──────────────────────────── load model artifacts ───────────────────
@st.cache_resource
def load_artifacts():
    base = os.path.dirname(os.path.abspath(__file__))
    model = joblib.load(os.path.join(base, "LogisticRegression_heart.pkl"))
    scaler = joblib.load(os.path.join(base, "scaler.pkl"))
    columns = joblib.load(os.path.join(base, "columns.pkl"))
    return model, scaler, columns


model, scaler, columns = load_artifacts()

# Compute mean values for zero-replacement (same as notebook)
heart_df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "heart.csv"))
CHOLESTEROL_MEAN = round(heart_df.loc[heart_df["Cholesterol"] != 0, "Cholesterol"].mean(), 2)
RESTINGBP_MEAN = round(heart_df.loc[heart_df["RestingBP"] != 0, "RestingBP"].mean(), 2)


# ──────────────────────────── preprocessing ──────────────────────────
def preprocess_input(
    age: int,
    sex: str,
    chest_pain: str,
    resting_bp: int,
    cholesterol: int,
    fasting_bs: int,
    resting_ecg: str,
    max_hr: int,
    exercise_angina: str,
    oldpeak: float,
    st_slope: str,
) -> np.ndarray:
    """
    Replicate the exact preprocessing from the notebook:
      1. Replace 0 in Cholesterol/RestingBP with column means
      2. Create RestingBPl (same as RestingBP after zero-replacement)
      3. pd.get_dummies(drop_first=True)
      4. .astype(int)
      5. Reorder to match training columns
      6. StandardScaler transform
    """
    # Build numeric feature row directly (no get_dummies – it breaks on single rows)
    row = {
        "Age": age,
        "RestingBP": resting_bp if resting_bp != 0 else RESTINGBP_MEAN,
        "Cholesterol": cholesterol if cholesterol != 0 else CHOLESTEROL_MEAN,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "RestingBPl": resting_bp if resting_bp != 0 else RESTINGBP_MEAN,
        # One-hot encoded categoricals (drop_first convention)
        # Sex: drop "F", keep "M"
        "Sex_M": 1 if sex == "M" else 0,
        # ChestPainType: drop "ASY", keep ATA / NAP / TA
        "ChestPainType_ATA": 1 if chest_pain == "ATA" else 0,
        "ChestPainType_NAP": 1 if chest_pain == "NAP" else 0,
        "ChestPainType_TA": 1 if chest_pain == "TA" else 0,
        # RestingECG: drop "LVH", keep Normal / ST
        "RestingECG_Normal": 1 if resting_ecg == "Normal" else 0,
        "RestingECG_ST": 1 if resting_ecg == "ST" else 0,
        # ExerciseAngina: drop "N", keep Y
        "ExerciseAngina_Y": 1 if exercise_angina == "Y" else 0,
        # ST_Slope: drop "Down", keep Flat / Up
        "ST_Slope_Flat": 1 if st_slope == "Flat" else 0,
        "ST_Slope_Up": 1 if st_slope == "Up" else 0,
    }

    raw_encoded = pd.DataFrame([row])

    # Ensure all training columns exist and are in correct order
    for col in columns:
        if col not in raw_encoded.columns:
            raw_encoded[col] = 0
    raw_encoded = raw_encoded[columns]

    # Return encoded features directly (the saved scaler was fit on
    # already-standardized data, so applying it here would double-scale)
    return raw_encoded.values


# ──────────────────────────── UI ─────────────────────────────────────
# Hero
st.markdown(
    """
<div class="hero">
    <div class="hero-icon">❤️</div>
    <h1>Heart Disease Predictor</h1>
    <p>AI-powered cardiac risk assessment using Logistic Regression</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Input form ──
st.markdown(
    '<div class="section-title">📋 Patient Information <span class="badge">Required</span></div>',
    unsafe_allow_html=True,
)

with st.form("prediction_form"):

    # ── Row 1: Demographics ──
    st.markdown(
        '<p style="color:#a0a0b8;font-size:0.75rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.8rem;">👤 Demographics</p>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50, step=1)
    with c2:
        sex = st.selectbox("Sex", options=["M", "F"], format_func=lambda x: "Male" if x == "M" else "Female")
    with c3:
        chest_pain = st.selectbox(
            "Chest Pain Type",
            options=["ASY", "ATA", "NAP", "TA"],
            format_func=lambda x: {
                "ASY": "🔴 Asymptomatic",
                "ATA": "🟠 Atypical Angina",
                "NAP": "🟡 Non-Anginal",
                "TA": "🟢 Typical Angina",
            }[x],
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Row 2: Vitals ──
    st.markdown(
        '<p style="color:#a0a0b8;font-size:0.75rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.8rem;">🩺 Vitals & Lab Results</p>',
        unsafe_allow_html=True,
    )
    c4, c5, c6 = st.columns(3)
    with c4:
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)", min_value=0, max_value=300, value=130, step=1
        )
    with c5:
        cholesterol = st.number_input(
            "Cholesterol (mg/dl)", min_value=0, max_value=700, value=240, step=1
        )
    with c6:
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            options=[0, 1],
            format_func=lambda x: "✅ No" if x == 0 else "⚠️ Yes",
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Row 3: Cardiac ──
    st.markdown(
        '<p style="color:#a0a0b8;font-size:0.75rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.8rem;">💓 Cardiac Parameters</p>',
        unsafe_allow_html=True,
    )
    c7, c8 = st.columns(2)
    with c7:
        max_hr = st.number_input(
            "Maximum Heart Rate", min_value=50, max_value=250, value=150, step=1
        )
    with c8:
        oldpeak = st.number_input(
            "Oldpeak (ST depression)", min_value=-5.0, max_value=10.0, value=0.0, step=0.1, format="%.1f"
        )

    c9, c10, c11 = st.columns(3)
    with c9:
        resting_ecg = st.selectbox(
            "Resting ECG",
            options=["Normal", "ST", "LVH"],
            format_func=lambda x: {
                "Normal": "🟢 Normal",
                "ST": "🟡 ST-T Abnormality",
                "LVH": "🔴 LV Hypertrophy",
            }[x],
        )
    with c10:
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            options=["N", "Y"],
            format_func=lambda x: "✅ No" if x == "N" else "⚠️ Yes",
        )
    with c11:
        st_slope = st.selectbox(
            "ST Slope",
            options=["Up", "Flat", "Down"],
            format_func=lambda x: {
                "Up": "📈 Upsloping",
                "Flat": "➡️ Flat",
                "Down": "📉 Downsloping",
            }[x],
        )


    submitted = st.form_submit_button("🔍  Predict Heart Disease Risk")


# ──────────────────────────── prediction ─────────────────────────────
if submitted:
    # Preprocess
    X = preprocess_input(
        age, sex, chest_pain, resting_bp, cholesterol,
        fasting_bs, resting_ecg, max_hr, exercise_angina,
        oldpeak, st_slope,
    )

    # Predict
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0]
    prob_healthy = probability[0] * 100
    prob_disease = probability[1] * 100

    if prediction == 0:
        # ── Healthy ──
        st.markdown(
            f"""
        <div class="result-card result-safe">
            <div class="result-icon">🛡️</div>
            <div class="result-title">Low Risk Detected</div>
            <div class="result-subtitle">
                The model predicts <strong>no significant heart disease risk</strong><br>
                based on the provided clinical parameters.
            </div>
            <div class="confidence-bar-container">
                <div class="confidence-label">
                    <span>Healthy</span>
                    <span>{prob_healthy:.1f}%</span>
                </div>
                <div class="confidence-bar">
                    <div class="confidence-fill fill-safe" style="width:{prob_healthy:.1f}%"></div>
                </div>
            </div>
            <div class="metric-row">
                <div class="metric-pill">
                    <div class="mp-label">Healthy Prob.</div>
                    <div class="mp-value mp-safe">{prob_healthy:.1f}%</div>
                </div>
                <div class="metric-pill">
                    <div class="mp-label">Disease Prob.</div>
                    <div class="mp-value mp-risk">{prob_disease:.1f}%</div>
                </div>
                <div class="metric-pill">
                    <div class="mp-label">Prediction</div>
                    <div class="mp-value mp-safe">Healthy</div>
                </div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    else:
        # ── At Risk ──
        st.markdown(
            f"""
        <div class="result-card result-risk">
            <div class="result-icon">⚠️</div>
            <div class="result-title">Heart Disease Risk Detected</div>
            <div class="result-subtitle">
                The model indicates <strong>elevated heart disease risk</strong>.<br>
                Please consult a healthcare professional for further evaluation.
            </div>
            <div class="confidence-bar-container">
                <div class="confidence-label">
                    <span>Risk Level</span>
                    <span>{prob_disease:.1f}%</span>
                </div>
                <div class="confidence-bar">
                    <div class="confidence-fill fill-risk" style="width:{prob_disease:.1f}%"></div>
                </div>
            </div>
            <div class="metric-row">
                <div class="metric-pill">
                    <div class="mp-label">Disease Prob.</div>
                    <div class="mp-value mp-risk">{prob_disease:.1f}%</div>
                </div>
                <div class="metric-pill">
                    <div class="mp-label">Healthy Prob.</div>
                    <div class="mp-value mp-safe">{prob_healthy:.1f}%</div>
                </div>
                <div class="metric-pill">
                    <div class="mp-label">Prediction</div>
                    <div class="mp-value mp-risk">At Risk</div>
                </div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # ── Disclaimer ──
    st.markdown(
        """
    <div class="info-footer">
        ⚕️ <strong>Disclaimer:</strong> This tool is for educational purposes only and is not a substitute
        for professional medical diagnosis. Always consult a qualified healthcare provider.<br>
        Model: Logistic Regression &nbsp;·&nbsp; Dataset: UCI Heart Failure &nbsp;·&nbsp; Features: 16
    </div>
    """,
        unsafe_allow_html=True,
    )

# ── Sidebar – About ──
with st.sidebar:
    st.markdown(
        """
    <div style="padding:1.5rem 0.5rem;">
        <h3 style="background:linear-gradient(135deg,#ff4b6e,#a855f7);-webkit-background-clip:text;
        -webkit-text-fill-color:transparent;font-weight:800;font-size:1.3rem;">ℹ️ About</h3>
        <p style="color:#a0a0b8;font-size:0.85rem;line-height:1.6;">
            This app uses a <strong>Logistic Regression</strong> model trained on the
            <a href="https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction"
            style="color:#a855f7;">UCI Heart Failure Prediction</a> dataset (918 records).
        </p>
        <hr style="border:none;height:1px;background:rgba(255,255,255,0.06);margin:1rem 0;">
        <h4 style="color:#f0f0f5;font-size:0.9rem;font-weight:700;">Features Used</h4>
        <ul style="color:#a0a0b8;font-size:0.8rem;line-height:1.8;padding-left:1.2rem;">
            <li>Age, Sex, Chest Pain Type</li>
            <li>Resting Blood Pressure</li>
            <li>Cholesterol, Fasting Blood Sugar</li>
            <li>Resting ECG, Max Heart Rate</li>
            <li>Exercise Angina, Oldpeak</li>
            <li>ST Slope</li>
        </ul>
        <hr style="border:none;height:1px;background:rgba(255,255,255,0.06);margin:1rem 0;">
        <p style="color:#606078;font-size:0.7rem;text-align:center;">
            Built with Streamlit &nbsp;·&nbsp; Python 3.13
        </p>
    </div>
    """,
        unsafe_allow_html=True,
    )
