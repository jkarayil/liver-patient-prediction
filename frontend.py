import os

import streamlit as st
import pandas as pd
import joblib

# ---------------------------------
# PAGE CONFIG
# ---------------------------------

st.set_page_config(
    page_title="Liver Health Predictor",
    page_icon="🩺",
    layout="centered"
)

# ---------------------------------
# THEME (sea-blue medical, Inter typeface)
# ---------------------------------

st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-deep: #0b2436;
            --bg-mid: #123449;
            --card-bg: rgba(15, 45, 61, 0.65);
            --accent-1: #0ea5e9;
            --accent-2: #06b6d4;
            --text-main: #eef7fb;
            --text-dim: #93b4c9;
            --risk: #ef4444;
            --safe: #0284c7;
            --good: #10b981;
            --warning: #f59e0b;
            --baseline: #3a5b70;
        }

        html, body, [data-testid="stAppViewContainer"] {
            font-family: 'Inter', sans-serif;
            background: radial-gradient(circle at top right, var(--bg-mid), var(--bg-deep)) !important;
            color: var(--text-main);
        }

        [data-testid="stHeader"] { background: transparent; }

        .block-container {
            max-width: 780px;
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            padding: 40px !important;
            border-radius: 24px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
            margin-top: 24px;
        }

        .hero-title {
            text-align: center;
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 4px;
            background: linear-gradient(to right, var(--accent-1), var(--accent-2));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            text-align: center;
            color: var(--text-dim);
            margin-bottom: 28px;
            font-size: 0.95rem;
        }

        [data-testid="stWidgetLabel"] p {
            font-size: 0.8rem;
            color: var(--text-dim);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] > div > div {
            background: rgba(11, 36, 54, 0.6) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 12px !important;
            color: var(--text-main) !important;
        }

        [data-testid="stNumberInput"] input:focus {
            outline: none;
            border-color: var(--accent-1) !important;
            box-shadow: 0 0 0 4px rgba(14, 165, 233, 0.25) !important;
        }

        [data-testid="stNumberInput"] button {
            background: rgba(11, 36, 54, 0.6) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            color: var(--text-dim) !important;
        }

        [data-testid="stNumberInput"] button:hover {
            color: var(--accent-1) !important;
            border-color: var(--accent-1) !important;
        }

        .flag-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 12px;
            border-radius: 10px;
            background: rgba(245, 158, 11, 0.1);
            border: 1px solid var(--warning);
            font-size: 0.85rem;
            margin-bottom: 6px;
        }

        .flag-row .flag-name { color: var(--text-main); font-weight: 600; }
        .flag-row .flag-detail { color: var(--text-dim); }

        .section-title {
            margin-top: 24px;
            margin-bottom: 10px;
            font-size: 1rem;
            font-weight: 600;
            color: var(--text-main);
        }

        [data-testid="stFormSubmitButton"] button {
            width: 100%;
            margin-top: 8px;
            padding: 14px;
            background: linear-gradient(135deg, var(--accent-1) 0%, var(--accent-2) 100%);
            color: white;
            border: none;
            border-radius: 14px;
            font-weight: 600;
            font-size: 1rem;
            transition: transform 0.2s, box-shadow 0.2s;
        }

        [data-testid="stFormSubmitButton"] button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 15px -3px rgba(14, 165, 233, 0.4);
            color: white;
            border: none;
        }

        .result-card {
            margin-top: 28px;
            padding: 24px;
            border-radius: 16px;
            text-align: center;
            animation: slideUp 0.5s ease-out;
        }

        .result-card.risk {
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid var(--risk);
        }

        .result-card.safe {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid var(--good);
        }

        .result-headline {
            font-size: 1.6rem;
            font-weight: 700;
            display: block;
        }

        .result-sub {
            color: var(--text-dim);
            font-size: 0.9rem;
            margin-top: 4px;
        }

        .contrib-title {
            margin-top: 28px;
            margin-bottom: 4px;
            font-size: 1rem;
            font-weight: 600;
            color: var(--text-main);
        }

        .contrib-caption {
            color: var(--text-dim);
            font-size: 0.8rem;
            margin-bottom: 14px;
        }

        .contrib-row {
            display: grid;
            grid-template-columns: 130px 1fr 60px;
            align-items: center;
            gap: 10px;
            margin-bottom: 8px;
            font-size: 0.85rem;
        }

        .contrib-label { color: var(--text-dim); }

        .contrib-track {
            position: relative;
            height: 12px;
            background: transparent;
        }

        .contrib-baseline {
            position: absolute;
            left: 50%;
            top: -3px;
            bottom: -3px;
            width: 1px;
            background: var(--baseline);
        }

        .contrib-fill {
            position: absolute;
            top: 0;
            height: 12px;
        }

        .contrib-fill.pos {
            left: 50%;
            border-radius: 0 6px 6px 0;
            background: var(--risk);
        }

        .contrib-fill.neg {
            right: 50%;
            border-radius: 6px 0 0 6px;
            background: var(--safe);
        }

        .contrib-value {
            text-align: right;
            color: var(--text-dim);
            font-variant-numeric: tabular-nums;
        }

        .contrib-legend {
            display: flex;
            gap: 18px;
            font-size: 0.78rem;
            color: var(--text-dim);
            margin-top: 10px;
        }

        .legend-dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 6px;
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------
# LOAD MODEL
# ---------------------------------

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "liver_model.pkl")
model = joblib.load(MODEL_PATH)

# Column order must match liverpatient_training.py's
# X = df.drop("is_patient", axis=1) exactly.
FEATURE_ORDER = [
    "age", "gender", "tot_bilirubin", "direct_bilirubin", "alkphos",
    "sgpt", "sgot", "tot_proteins", "albumin", "ag_ratio"
]

FEATURE_DISPLAY = {
    "age": "Age",
    "gender": "Gender",
    "tot_bilirubin": "Total Bilirubin",
    "direct_bilirubin": "Direct Bilirubin",
    "alkphos": "Alkaline Phosphatase (ALP)",
    "sgpt": "SGPT (ALT)",
    "sgot": "SGOT (AST)",
    "tot_proteins": "Total Proteins",
    "albumin": "Albumin",
    "ag_ratio": "A/G Ratio",
}

# Standard clinical reference ranges, used to flag abnormal values on
# the entered patient. Distinct from the model's own input bounds
# below, which allow the wider range seen in diseased patients.
NORMAL_RANGES = {
    "tot_bilirubin": (0.2, 1.2, "mg/dL"),
    "direct_bilirubin": (0.0, 0.3, "mg/dL"),
    "alkphos": (44, 147, "IU/L"),
    "sgpt": (7, 56, "IU/L"),
    "sgot": (10, 40, "IU/L"),
    "tot_proteins": (6.0, 8.3, "g/dL"),
    "albumin": (3.5, 5.0, "g/dL"),
    "ag_ratio": (1.0, 2.2, ""),
}


def field_label(feature):
    unit = NORMAL_RANGES.get(feature, (None, None, ""))[2]
    return f"{FEATURE_DISPLAY[feature]} ({unit})" if unit else FEATURE_DISPLAY[feature]


def normal_range_help(feature):
    low, high, unit = NORMAL_RANGES[feature]
    range_text = f"{low}–{high} {unit}".strip()
    return f"Normal range: {range_text}"

# ---------------------------------
# HEADER
# ---------------------------------

st.markdown('<div class="hero-title">🩺 Liver Health Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Enter a patient\'s blood test values to screen for liver disease</div>',
    unsafe_allow_html=True
)

# ---------------------------------
# INPUT FORM
# ---------------------------------

with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=100, value=40, step=1)
        gender = st.selectbox("Gender", ["Female", "Male"], index=1)
        tot_bilirubin = st.number_input(
            field_label("tot_bilirubin"), min_value=0.1, max_value=80.0, value=0.7, step=0.1,
            help=normal_range_help("tot_bilirubin")
        )
        direct_bilirubin = st.number_input(
            field_label("direct_bilirubin"), min_value=0.0, max_value=25.0, value=0.15, step=0.05,
            help=normal_range_help("direct_bilirubin")
        )
        alkphos = st.number_input(
            field_label("alkphos"), min_value=20.0, max_value=2200.0, value=95.0, step=1.0,
            help=normal_range_help("alkphos")
        )

    with col2:
        sgpt = st.number_input(
            field_label("sgpt"), min_value=1.0, max_value=2100.0, value=30.0, step=1.0,
            help=normal_range_help("sgpt")
        )
        sgot = st.number_input(
            field_label("sgot"), min_value=1.0, max_value=5000.0, value=25.0, step=1.0,
            help=normal_range_help("sgot")
        )
        tot_proteins = st.number_input(
            field_label("tot_proteins"), min_value=1.0, max_value=11.0, value=7.0, step=0.1,
            help=normal_range_help("tot_proteins")
        )
        albumin = st.number_input(
            field_label("albumin"), min_value=0.3, max_value=6.0, value=4.2, step=0.1,
            help=normal_range_help("albumin")
        )
        ag_ratio = st.number_input(
            field_label("ag_ratio"), min_value=0.1, max_value=3.5, value=1.5, step=0.1,
            help=normal_range_help("ag_ratio")
        )

    submitted = st.form_submit_button("Analyze Patient")

# ---------------------------------
# PREDICT + EXPLAIN
# ---------------------------------

if submitted:
    try:
        gender_value = 1 if gender == "Male" else 0

        input_values = {
            "age": age,
            "gender": gender_value,
            "tot_bilirubin": tot_bilirubin,
            "direct_bilirubin": direct_bilirubin,
            "tot_proteins": tot_proteins,
            "albumin": albumin,
            "ag_ratio": ag_ratio,
            "sgpt": sgpt,
            "sgot": sgot,
            "alkphos": alkphos,
        }

        new_data = pd.DataFrame([input_values])[FEATURE_ORDER]

        # -----------------------------
        # Flag values outside the normal clinical range
        # -----------------------------
        flags_html = ""
        for feature, (low, high, unit) in NORMAL_RANGES.items():
            value = input_values[feature]
            if value < low or value > high:
                direction = "above" if value > high else "below"
                range_text = f"{low}–{high} {unit}".strip()
                flags_html += f"""
                <div class="flag-row">
                    <span class="flag-name">{FEATURE_DISPLAY[feature]}</span>
                    <span class="flag-detail">{value:g} {unit} is {direction} normal ({range_text})</span>
                </div>
                """

        if flags_html:
            st.markdown('<div class="section-title">⚠ Abnormal lab values</div>', unsafe_allow_html=True)
            st.markdown(flags_html, unsafe_allow_html=True)

        prediction = model.predict(new_data)[0]
        probability = model.predict_proba(new_data)[0][1]

        # 1 = Liver Patient, 0 = Not Liver Patient
        if prediction == 1:
            st.markdown(
                f"""
                <div class="result-card risk">
                    <span class="result-headline">⚠ Liver Patient Detected</span>
                    <span class="result-sub">Model confidence: {probability * 100:.1f}%</span>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class="result-card safe">
                    <span class="result-headline">✔ Not a Liver Patient</span>
                    <span class="result-sub">Model confidence: {(1 - probability) * 100:.1f}%</span>
                </div>
                """,
                unsafe_allow_html=True
            )

        # -----------------------------
        # What contributed to this result
        # -----------------------------
        # For a linear model on standardized features, each feature's
        # contribution to this specific prediction is its scaled value
        # times its trained coefficient - the same relationship reported
        # by liverpatient_training.py's feature-importance printout,
        # applied here to one patient's actual inputs.
        scaler = model.named_steps["scaler"]
        clf = model.named_steps["clf"]

        scaled_input = scaler.transform(new_data)[0]
        contributions = scaled_input * clf.coef_[0]

        top = sorted(
            zip(FEATURE_ORDER, contributions),
            key=lambda t: -abs(t[1])
        )[:5]
        max_abs = max(abs(c) for _, c in top) or 1.0

        rows_html = ""
        for feature, value in top:
            pct = (abs(value) / max_abs) * 50  # each side of the baseline is 50% of the track
            side_class = "pos" if value > 0 else "neg"
            rows_html += f"""
            <div class="contrib-row">
                <div class="contrib-label">{FEATURE_DISPLAY[feature]}</div>
                <div class="contrib-track">
                    <div class="contrib-baseline"></div>
                    <div class="contrib-fill {side_class}" style="width:{pct:.1f}%;"></div>
                </div>
                <div class="contrib-value">{value:+.2f}</div>
            </div>
            """

        st.markdown('<div class="contrib-title">What contributed to this result</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="contrib-caption">Top 5 factors for this patient\'s values, ranked by influence on the prediction.</div>',
            unsafe_allow_html=True
        )
        st.markdown(rows_html, unsafe_allow_html=True)
        st.markdown(
            """
            <div class="contrib-legend">
                <span><span class="legend-dot" style="background:var(--risk);"></span>Pushes toward liver disease</span>
                <span><span class="legend-dot" style="background:var(--safe);"></span>Pushes away from liver disease</span>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.caption(
            "Several of these markers (total proteins, albumin, A/G ratio) are mathematically "
            "related, so individual weights should be read as tendencies, not isolated causes."
        )

    except Exception as e:
        st.error(str(e))
