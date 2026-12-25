from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Risk Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Embedded CSS Styling (Cards, Shadows, Hover Effects) ---
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(155deg, #f3f6fc 0%, #e6edf8 100%);
        }

        .hero-card {
            background: linear-gradient(135deg, #111827 0%, #1d4ed8 100%);
            color: #ffffff;
            padding: 1.75rem 2rem;
            border-radius: 18px;
            box-shadow: 0 14px 32px rgba(17, 24, 39, 0.20);
            margin-bottom: 1.5rem;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .hero-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 20px 40px rgba(17, 24, 39, 0.26);
        }
        .hero-card h1 {
            margin: 0 0 0.4rem 0;
            font-size: 2rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-card p {
            margin: 0;
            color: #dbeafe;
            font-size: 1rem;
        }

        .panel-card {
            background: #ffffff;
            padding: 1.5rem 1.75rem;
            border-radius: 16px;
            border: 1px solid rgba(15, 23, 42, 0.06);
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
            transition: box-shadow 0.2s ease;
            margin-bottom: 1.25rem;
        }
        .panel-card:hover {
            box-shadow: 0 14px 34px rgba(15, 23, 42, 0.12);
        }

        .result-card {
            background: #ffffff;
            padding: 1.75rem;
            border-radius: 18px;
            border-left: 6px solid #2563eb;
            box-shadow: 0 14px 32px rgba(37, 99, 235, 0.14);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            margin-bottom: 1rem;
        }
        .result-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 40px rgba(37, 99, 235, 0.20);
        }
        .result-card.safe {
            border-left-color: #16a34a;
            box-shadow: 0 14px 32px rgba(22, 163, 74, 0.14);
        }
        .result-card.at-risk {
            border-left-color: #d97706;
            box-shadow: 0 14px 32px rgba(217, 119, 6, 0.14);
        }
        .result-card.high-risk {
            border-left-color: #dc2626;
            box-shadow: 0 14px 32px rgba(220, 38, 38, 0.15);
        }

        .result-label {
            font-size: 0.88rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .result-value {
            font-size: 2.2rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.15;
        }
        .result-sub {
            margin-top: 0.5rem;
            color: #475569;
            font-size: 0.95rem;
        }

        div.stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
            color: #ffffff;
            border: none;
            border-radius: 12px;
            padding: 0.78rem 1.25rem;
            font-size: 1rem;
            font-weight: 600;
            box-shadow: 0 8px 20px rgba(37, 99, 235, 0.28);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 26px rgba(37, 99, 235, 0.38);
            color: #ffffff;
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            box-shadow: 4px 0 22px rgba(15, 23, 42, 0.06);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = Path(__file__).parent / "logistic.pkl"

FEATURE_NAMES = [
    "attendance",
    "study_hours",
    "past_failures",
    "assignments_completed_pct",
    "parental_education",
    "family_income",
    "extracurricular",
    "internet_access",
    "previous_grade",
    "final_score",
]


@st.cache_resource
def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --- Header ---
st.markdown(
    """
    <div class="hero-card">
        <h1>🎓 Student Risk Classifier</h1>
        <p>Predict whether a student is <strong>Safe</strong>, <strong>At-Risk</strong>, or <strong>High-Risk</strong> using <code>logistic.pkl</code>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Model Info")
    st.write("**File:** `logistic.pkl`")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Classes:** `At-Risk`, `High-Risk`, `Safe`")
    st.write("**Features:** 10")
    st.caption(
        "Categorical inputs below use numeric encodings (0/1 or ordinal levels). "
        "Adjust ranges if your training data used different codes."
    )

# --- Load Model ---
if not MODEL_PATH.exists():
    st.error(f"Could not find `{MODEL_PATH.name}` in `{MODEL_PATH.parent}`. Place `logistic.pkl` next to `app.py`.")
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load `logistic.pkl`: {exc}")
    st.stop()

# --- Main Layout ---
left_col, right_col = st.columns([1.35, 1], gap="large")

with left_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Student Metrics")

    c1, c2 = st.columns(2)
    with c1:
        attendance = st.slider("Attendance (%)", min_value=0.0, max_value=100.0, value=85.0, step=1.0)
        study_hours = st.number_input("Study Hours / Week", min_value=0.0, max_value=80.0, value=12.0, step=0.5)
        past_failures = st.number_input("Past Failures", min_value=0, max_value=15, value=0, step=1)
        assignments_completed_pct = st.slider(
            "Assignments Completed (%)", min_value=0.0, max_value=100.0, value=80.0, step=1.0
        )
        parental_education = st.number_input(
            "Parental Education (encoded)", min_value=0, max_value=10, value=2, step=1
        )

    with c2:
        family_income = st.number_input("Family Income (encoded)", min_value=0, max_value=10, value=2, step=1)
        extracurricular = st.selectbox("Extracurricular (0 = No, 1 = Yes)", options=[0, 1], index=1)
        internet_access = st.selectbox("Internet Access (0 = No, 1 = Yes)", options=[0, 1], index=1)
        previous_grade = st.number_input("Previous Grade", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
        final_score = st.number_input("Final Score", min_value=0.0, max_value=100.0, value=78.0, step=1.0)

    predict_clicked = st.button("Predict Student Status")
    st.markdown("</div>", unsafe_allow_html=True)

input_df = pd.DataFrame(
    [
        {
            "attendance": attendance,
            "study_hours": study_hours,
            "past_failures": past_failures,
            "assignments_completed_pct": assignments_completed_pct,
            "parental_education": parental_education,
            "family_income": family_income,
            "extracurricular": extracurricular,
            "internet_access": internet_access,
            "previous_grade": previous_grade,
            "final_score": final_score,
        }
    ],
    columns=getattr(model, "feature_names_in_", FEATURE_NAMES),
)

with right_col:
    if predict_clicked:
        pred_label = str(model.predict(input_df)[0])
        badge_class = {
            "Safe": "safe",
            "At-Risk": "at-risk",
            "High-Risk": "high-risk",
        }.get(pred_label, "")

        confidence_text = ""
        prob_df = None
        if hasattr(model, "predict_proba"):
            probs = np.ravel(model.predict_proba(input_df))
            classes = [str(c) for c in getattr(model, "classes_", ["At-Risk", "High-Risk", "Safe"])]
            prob_df = pd.DataFrame({"Class": classes, "Probability": probs}).sort_values(
                "Probability", ascending=False
            )
            top_prob = float(prob_df.iloc[0]["Probability"]) * 100
            confidence_text = f"Confidence: <strong>{top_prob:.1f}%</strong>"

        st.markdown(
            f"""
            <div class="result-card {badge_class}">
                <div class="result-label">Predicted Status</div>
                <div class="result-value">{pred_label}</div>
                <div class="result-sub">{confidence_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if prob_df is not None:
            st.markdown('<div class="panel-card">', unsafe_allow_html=True)
            st.subheader("Class Probabilities")
            for _, row in prob_df.iterrows():
                pct = float(row["Probability"]) * 100
                st.write(f"**{row['Class']}** — {pct:.1f}%")
                st.progress(min(max(float(row["Probability"]), 0.0), 1.0))
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div class="result-card">
                <div class="result-label">Ready to Classify</div>
                <div class="result-value">—</div>
                <div class="result-sub">Set student metrics on the left and click <strong>Predict Student Status</strong>.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("View Feature Snapshot"):
        st.dataframe(input_df, use_container_width=True, hide_index=True)
