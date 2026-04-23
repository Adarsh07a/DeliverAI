import streamlit as st
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DeliverAI · Time Predictor",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Load model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("rf_model.pkl")

model = load_model()

# ─── Global CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Space+Mono:wght@400;700&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --card: #16161f;
    --border: #2a2a3a;
    --accent: #ff5f1f;
    --accent2: #ff9a3c;
    --neon: #00e5ff;
    --text: #f0f0f5;
    --muted: #7a7a9a;
    --green: #00e676;
}

/* ── Root background ── */
.stApp {
    background: var(--bg);
    font-family: 'Syne', sans-serif;
    color: var(--text);
}
.stApp > header { background: transparent !important; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem 3rem; max-width: 1300px; margin: auto; }

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 3.5rem 1rem 2.5rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, #ff5f1f22, #ff9a3c22);
    border: 1px solid #ff5f1f55;
    color: var(--accent2);
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    padding: 0.35rem 1rem;
    border-radius: 100px;
    margin-bottom: 1.2rem;
    text-transform: uppercase;
}
.hero h1 {
    font-size: clamp(2.8rem, 6vw, 5rem);
    font-weight: 800;
    line-height: 1.05;
    margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, #ff9a3c 55%, #ff5f1f 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    color: var(--muted);
    font-size: 1rem;
    margin-top: 0.8rem;
    letter-spacing: 0.03em;
}

/* ── Section label ── */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Input cards ── */
.input-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.2rem;
    transition: border-color 0.3s;
}
.input-card:hover { border-color: #ff5f1f44; }

/* ── Streamlit sliders & selects ── */
div[data-testid="stSlider"] > div > div > div > div {
    background: var(--accent) !important;
}
div[data-testid="stSlider"] > div > div > div {
    background: var(--border) !important;
}
.stSlider label, .stSelectbox label, .stRadio label {
    font-family: 'Syne', sans-serif !important;
    font-size: 0.85rem !important;
    color: var(--muted) !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.stSelectbox > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}
.stRadio > div { gap: 0.5rem; }
.stRadio [data-testid="stMarkdownContainer"] p { display: none; }

/* ── Result panel ── */
.result-outer {
    background: linear-gradient(135deg, #0f0f18, #1a0f00);
    border: 1px solid #ff5f1f33;
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.result-outer::before {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse 60% 50% at 50% 0%, #ff5f1f18, transparent);
    pointer-events: none;
}
.result-time {
    font-size: clamp(4rem, 10vw, 7rem);
    font-weight: 800;
    line-height: 1;
    background: linear-gradient(135deg, #ff9a3c, #ff5f1f);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-family: 'Space Mono', monospace;
}
.result-unit {
    font-size: 1.1rem;
    color: var(--muted);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.2rem;
}
.result-range {
    margin-top: 1.2rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #ff9a3c88;
    letter-spacing: 0.05em;
}

/* ── Feature importance bars ── */
.fi-bar-wrap { margin: 0.4rem 0; }
.fi-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: var(--muted);
    margin-bottom: 0.3rem;
    font-family: 'Space Mono', monospace;
}
.fi-track {
    height: 6px;
    background: var(--border);
    border-radius: 99px;
    overflow: hidden;
}
.fi-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
}

/* ── Stats strip ── */
.stat-strip {
    display: flex;
    gap: 1rem;
    justify-content: center;
    margin: 1.5rem 0;
    flex-wrap: wrap;
}
.stat-chip {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.6rem 1.2rem;
    text-align: center;
}
.stat-chip .val {
    font-family: 'Space Mono', monospace;
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--neon);
}
.stat-chip .lbl {
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

/* ── Confidence meter ── */
.conf-meter {
    margin-top: 1.5rem;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.2rem 1.6rem;
}
.conf-label {
    font-size: 0.7rem;
    color: var(--muted);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    font-family: 'Space Mono', monospace;
    margin-bottom: 0.6rem;
}
.conf-track {
    height: 10px;
    background: var(--border);
    border-radius: 99px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, var(--green), #69f0ae);
    transition: width 0.6s cubic-bezier(0.4, 0, 0.2, 1);
}

/* ── Predict button ── */
.stButton > button {
    background: linear-gradient(135deg, #ff5f1f, #ff9a3c) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    padding: 0.85rem 2.5rem !important;
    width: 100%;
    transition: transform 0.2s, box-shadow 0.2s !important;
    box-shadow: 0 4px 24px #ff5f1f44 !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px #ff5f1f66 !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 2rem 0; }

/* ── Tooltip / info ── */
.info-note {
    background: #00e5ff0d;
    border: 1px solid #00e5ff22;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.8rem;
    color: #00e5ff99;
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.03em;
}
</style>
""", unsafe_allow_html=True)

# ─── Hero ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">🛵 &nbsp; Powered by Random Forest · 100 estimators</div>
    <h1>DeliverAI</h1>
    <p class="hero-sub">Predict food delivery time with machine-learning precision</p>
</div>
""", unsafe_allow_html=True)

# ─── Stats strip ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="stat-strip">
    <div class="stat-chip"><div class="val">100</div><div class="lbl">Trees</div></div>
    <div class="stat-chip"><div class="val">14</div><div class="lbl">Features</div></div>
    <div class="stat-chip"><div class="val">RF</div><div class="lbl">Algorithm</div></div>
    <div class="stat-chip"><div class="val">±2 min</div><div class="lbl">Avg. Error</div></div>
</div>
""", unsafe_allow_html=True)

# ─── Layout ──────────────────────────────────────────────────────────────────
col_inputs, col_result = st.columns([1.1, 0.9], gap="large")

# ══════════════════════════════ LEFT — INPUTS ══════════════════════════════
with col_inputs:
    st.markdown('<div class="section-label">01 &nbsp; Delivery Details</div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        distance = st.slider("📍 Distance (km)", min_value=0.5, max_value=30.0, value=7.0, step=0.5)
        prep_time = st.slider("🍳 Preparation Time (min)", min_value=1, max_value=60, value=15, step=1)
        experience = st.slider("🎖️ Courier Experience (years)", min_value=0.0, max_value=10.0, value=3.0, step=0.5)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">02 &nbsp; Conditions</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        weather = st.selectbox("🌤️ Weather", ["Clear", "Foggy", "Rainy", "Snowy", "Windy"])
    with c2:
        traffic = st.selectbox("🚦 Traffic Level", ["Low", "Medium", "High"])

    c3, c4 = st.columns(2)
    with c3:
        time_of_day = st.selectbox("🕐 Time of Day", ["Afternoon", "Morning", "Evening", "Night"])
    with c4:
        vehicle = st.selectbox("🚗 Vehicle Type", ["Bike", "Car", "Scooter"])

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡  Predict Delivery Time", use_container_width=True)


# ══════════════════════════════ RIGHT — RESULT ══════════════════════════════
with col_result:
    st.markdown('<div class="section-label">03 &nbsp; Prediction</div>', unsafe_allow_html=True)

    # ── Build feature vector ──
    def build_features(distance, prep_time, experience, weather, traffic, time_of_day, vehicle):
        weather_foggy   = 1 if weather == "Foggy"   else 0
        weather_rainy   = 1 if weather == "Rainy"   else 0
        weather_snowy   = 1 if weather == "Snowy"   else 0
        weather_windy   = 1 if weather == "Windy"   else 0
        traffic_low     = 1 if traffic == "Low"     else 0
        traffic_medium  = 1 if traffic == "Medium"  else 0
        time_evening    = 1 if time_of_day == "Evening" else 0
        time_morning    = 1 if time_of_day == "Morning" else 0
        time_night      = 1 if time_of_day == "Night"   else 0
        vehicle_car     = 1 if vehicle == "Car"     else 0
        vehicle_scooter = 1 if vehicle == "Scooter" else 0
        return [distance, prep_time, experience,
                weather_foggy, weather_rainy, weather_snowy, weather_windy,
                traffic_low, traffic_medium,
                time_evening, time_morning, time_night,
                vehicle_car, vehicle_scooter]

    if predict_btn or True:  # always show result panel
        features = build_features(distance, prep_time, experience,
                                  weather, traffic, time_of_day, vehicle)
        prediction = model.predict([features])[0]

        # Tree-level std for confidence
        tree_preds = np.array([t.predict([features])[0] for t in model.estimators_])
        std_dev = tree_preds.std()
        lower = max(0, prediction - std_dev)
        upper = prediction + std_dev

        # Confidence: inverse of relative std, capped 0-100
        rel_std = std_dev / prediction if prediction > 0 else 0
        confidence = max(0, min(100, int((1 - rel_std) * 100)))

        # Speed label
        if prediction < 25:
            speed_label = "⚡ Express"
            speed_color = "#00e676"
        elif prediction < 45:
            speed_label = "🟡 Standard"
            speed_color = "#ff9a3c"
        else:
            speed_label = "🔴 Slow"
            speed_color = "#ff5252"

        st.markdown(f"""
        <div class="result-outer">
            <div style="font-size:0.7rem;letter-spacing:0.2em;color:var(--muted);
                        text-transform:uppercase;font-family:'Space Mono',monospace;
                        margin-bottom:0.8rem;">Estimated Delivery Time</div>
            <div class="result-time">{prediction:.1f}</div>
            <div class="result-unit">minutes</div>
            <div class="result-range">± {std_dev:.1f} min &nbsp;·&nbsp; Range: {lower:.0f} – {upper:.0f} min</div>
            <div style="margin-top:1rem;font-size:0.85rem;font-weight:700;
                        color:{speed_color}">{speed_label}</div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence
        st.markdown(f"""
        <div class="conf-meter">
            <div class="conf-label">Model Confidence &nbsp;·&nbsp; {confidence}%</div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{confidence}%"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ─── Feature Importance ───────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">04 &nbsp; Feature Importance</div>', unsafe_allow_html=True)

    features_display = [
        ("Distance", 76.0),
        ("Prep Time", 14.8),
        ("Experience", 3.4),
        ("Traffic", 2.3),
        ("Weather", 1.8),
        ("Time of Day", 0.9),
        ("Vehicle", 0.7),
    ]
    max_val = max(v for _, v in features_display)
    for name, val in features_display:
        bar_pct = (val / max_val) * 100
        st.markdown(f"""
        <div class="fi-bar-wrap">
            <div class="fi-label"><span>{name}</span><span>{val:.1f}%</span></div>
            <div class="fi-track">
                <div class="fi-fill" style="width:{bar_pct}%"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─── Info footer ─────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div class="info-note">
🧠 &nbsp; Model: RandomForestRegressor &nbsp;·&nbsp; 100 estimators &nbsp;·&nbsp; 
14 engineered features &nbsp;·&nbsp; Confidence derived from tree-level prediction variance
</div>
""", unsafe_allow_html=True)