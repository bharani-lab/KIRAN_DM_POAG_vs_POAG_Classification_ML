import sys
import importlib.util
import streamlit as st

st.write("Python version:", sys.version)
st.write("Joblib module:", importlib.util.find_spec("joblib"))

import joblib
import json
from pathlib import Path
import pandas as pd

from preprocessing.feature_engineering import build_model_input

# ---------------------------------------------------------------------
# Paths and page configuration
# ---------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "LASSO_RandomForest_External_Validated.joblib"
INPUT_FEATURES_PATH = APP_DIR / "model" / "input_features.json"
SELECTED_FEATURES_PATH = APP_DIR / "model" / "selected_features.json"
HEADER_IMAGE = APP_DIR / "assets" / "poag_diabetes_header.png"

st.set_page_config(
    page_title="POAG Detection in Diabetic Patients | AMRF",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
      /* Page layout */
      .block-container {
          padding-top: 1.0rem;
          padding-bottom: 2rem;
          max-width: 1550px;
      }

      /* Global typography: applies to all users and all app sections */
      html, body, [class*="css"] {
          font-size: 18px !important;
      }
      .stApp, .stApp p, .stApp li, .stApp label,
      .stApp [data-testid="stMarkdownContainer"] p {
          font-size: 18px !important;
          line-height: 1.5 !important;
      }
      .stApp h1 {font-size: 2.35rem !important; line-height: 1.18 !important;}
      .stApp h2 {font-size: 1.85rem !important; line-height: 1.25 !important;}
      .stApp h3 {font-size: 1.45rem !important; line-height: 1.3 !important;}

      /* Sidebar */
      [data-testid="stSidebar"] {background: #f1f5f9;}
      [data-testid="stSidebar"] .block-container {padding-top: 1.2rem;}
      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] li,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
          font-size: 18px !important;
          line-height: 1.5 !important;
      }
      [data-testid="stSidebar"] h1,
      [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3 {
          font-size: 1.35rem !important;
      }
      [data-testid="stMetricLabel"] {
          font-size: 15px !important;
      }
      [data-testid="stMetricValue"] {
          font-size: 2rem !important;
      }

      /* Main title banner */
      .hero {
          background: linear-gradient(115deg, #092b45 0%, #075b70 60%, #117d83 100%);
          padding: 1.25rem 1.5rem;
          border-radius: 17px;
          color: white;
          border: 1px solid #174c65;
          margin-bottom: .75rem;
      }
      .hero-kicker {
          color: #b8e3e7;
          font-size: 1rem;
          letter-spacing: .07em;
          font-weight: 750;
          text-transform: uppercase;
          margin-top: .65rem;
      }
      .hero h1 {
          color: #fff;
          font-size: clamp(1.55rem, 2.4vw, 2.6rem) !important;
          line-height: 1.15;
          margin: .05rem 0 .45rem 0;
          font-weight: 800;
          white-space: nowrap;
      }
      .hero p {color: #e0f0f2; margin: 0; font-size: 1.15rem !important;}

      /* Form controls and clinical labels */
      .stApp input, .stApp textarea, .stApp select,
      .stApp [data-baseweb="select"] *,
      .stApp [data-testid="stNumberInput"] input {
          font-size: 17px !important;
      }
      .stApp [data-testid="stWidgetLabel"] p,
      .stApp [data-testid="stWidgetLabel"] label {
          font-size: 17px !important;
          font-weight: 600 !important;
      }
      .stApp [data-testid="stCaptionContainer"] p {
          font-size: 15px !important;
      }

      /* Expanders, tables, buttons */
      div[data-testid="stExpander"] summary p {
          font-size: 17px !important;
          font-weight: 650 !important;
      }
      .stApp [data-testid="stDataFrame"] *,
      .stApp table, .stApp th, .stApp td {
          font-size: 17px !important;
      }
      [data-testid="stSidebar"] code,
      [data-testid="stSidebar"] li code,
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] code {
          font-size: 17px !important;
          font-weight: 650 !important;
          color: #155e48 !important;
      }
      .stApp [data-testid="stDataFrame"] div[role="gridcell"],
      .stApp [data-testid="stDataFrame"] div[role="columnheader"] {
          font-size: 17px !important;
      }
      .stButton button, div[data-testid="stFormSubmitButton"] button {
          font-size: 17px !important;
          font-weight: 700 !important;
          min-height: 3rem;
          border-radius: 10px;
      }

      .section-note {color: #64748b; font-size: 1rem; margin-top: -.35rem; margin-bottom: .7rem;}
      .example-note {
          background: #eef6ff;
          border-left: 4px solid #3684c6;
          padding: .7rem .85rem;
          border-radius: 7px;
          color: #25435c;
          font-size: 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    paths = [MODEL_PATH, INPUT_FEATURES_PATH, SELECTED_FEATURES_PATH]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing deployment file(s): " + ", ".join(missing))

    fitted_model = joblib.load(MODEL_PATH)
    with INPUT_FEATURES_PATH.open(encoding="utf-8") as f:
        input_features = json.load(f)
    with SELECTED_FEATURES_PATH.open(encoding="utf-8") as f:
        selected_features = json.load(f)

    if len(input_features) != 49:
        raise ValueError(f"Expected 49 model input features; found {len(input_features)}.")
    if len(selected_features) != 10:
        raise ValueError(f"Expected 10 selected predictors; found {len(selected_features)}.")

    return fitted_model, input_features, selected_features


try:
    model, expected_features, selected_features = load_artifacts()
except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


# ---------------------------------------------------------------------
# Sidebar: model details
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 Model details")
    st.caption("DM-only vs DM+POAG classification")
    st.markdown("---")
    st.markdown("**Model architecture**")
    st.write("LASSO-based feature selection + Random Forest")
    st.metric("Input features", "49")
    st.metric("Selected predictors", "10")

    st.markdown("**Selected predictors**")
    for feature in selected_features:
        st.markdown(f"- `{feature}`")

    st.markdown("---")
    st.markdown("**External validation cohort**")
    st.write("N = 129 | DM-only: 65 | DM+POAG: 64")

    st.markdown("**Reported external validation**")
    st.metric("Accuracy", "96.12%")
    st.metric("Sensitivity", "95.31%")
    st.metric("Specificity", "96.92%")
    st.metric("ROC-AUC", "0.9916")

    st.markdown("---")
    st.caption(
        "Validation metrics summarize the reported external cohort; they are "
        "not a guarantee of performance on an individual or a new cohort."
    )


# ---------------------------------------------------------------------
# Header with medical illustration
# ---------------------------------------------------------------------
hero_left, hero_right = st.columns([3.15, 1.15], vertical_alignment="center")
with hero_left:
    st.markdown(
        """
        <div class="hero">
          <h1> Detection of <span class="hero-accent">POAG</span> in Diabetic Patients</h1>
          <p>Clinical research decision-support interface</p>
          <div class="hero-kicker">Aravind Medical Research Foundation · Madurai</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hero_right:
    if HEADER_IMAGE.exists():
        st.image(str(HEADER_IMAGE), width=340)
    else:
        st.markdown(
            """
            <div style="background:#eef6f8;border:1px solid #c8dce3;border-radius:14px;
                        padding:1rem;text-align:center;color:#15566a;">
              <div style="font-size:3.2rem;">👁️</div>
              <b>POAG optic nerve</b>
              <div style="font-size:.9rem;">Place the header illustration in assets/</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# Initialize widget state before rendering the form
# ---------------------------------------------------------------------
defaults = {
    "age": None, "rbs": None, "hba1c": None, "esr": None,
    "height": None, "weight": None, "duration": "", "bp": "",
    "spherical_re": None, "spherical_le": None,
    "iop_re": None, "iop_le": None, "cct_re": None, "cct_le": None,
    "axial_re": None, "axial_le": None,
    "systemic_selected": [], "systemic_other": "",
    "family_history": "Not recorded", "smoking_history": "Not recorded",
    "alcohol_history": "Not recorded",
    "vision_re": "Not recorded", "vision_le": "Not recorded",
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)
RNFL_FEATURE_KEYS = [
    "N_OD", "N_OS", "S_OD", "S_OS", "I_OD", "I_OS",
    "T_OD", "T_OS", "NS_OD", "NS_OS", "TS_OD", "TS_OS",
    "NI_OD", "NI_OS", "TI_OD", "TI_OS", "G_OD", "G_OS",
]
for key in RNFL_FEATURE_KEYS:
    st.session_state.setdefault(key, None)


# ---------------------------------------------------------------------
# Synthetic test profiles
# ---------------------------------------------------------------------
DM_ONLY_PROFILE = {
    "age": 55.0,
    "rbs": 165.0,
    "hba1c": 7.2,
    "esr": 18.0,
    "height": 165.0,
    "weight": 72.0,
    "duration": "5 years",
    "bp": "130/80",
    "spherical_re": -0.50,
    "spherical_le": -0.50,
    "iop_re": 15.0,
    "iop_le": 16.0,
    "cct_re": 545.0,
    "cct_le": 548.0,
    "axial_re": 23.2,
    "axial_le": 23.1,
    "N_OD": 72.0, "N_OS": 74.0,
    "S_OD": 115.0, "S_OS": 112.0,
    "I_OD": 120.0, "I_OS": 118.0,
    "T_OD": 68.0, "T_OS": 69.0,
    "NS_OD": 95.0, "NS_OS": 93.0,
    "TS_OD": 105.0, "TS_OS": 103.0,
    "NI_OD": 90.0, "NI_OS": 89.0,
    "TI_OD": 110.0, "TI_OS": 108.0,
    "G_OD": 95.0, "G_OS": 94.0,
    "systemic_selected": [],
    "systemic_other": "",
    "family_history": "No",
    "smoking_history": "No",
    "alcohol_history": "No",
    "vision_re": "6/6",
    "vision_le": "6/6",
}

DM_POAG_PROFILE = {
    "age": 68.0,
    "rbs": 190.0,
    "hba1c": 8.1,
    "esr": 24.0,
    "height": 160.0,
    "weight": 68.0,
    "duration": "12 years",
    "bp": "140/90",
    "spherical_re": -1.00,
    "spherical_le": -0.75,
    "iop_re": 21.0,
    "iop_le": 22.0,
    "cct_re": 530.0,
    "cct_le": 525.0,
    "axial_re": 23.8,
    "axial_le": 23.7,
    "N_OD": 65.0, "N_OS": 66.0,
    "S_OD": 98.0, "S_OS": 95.0,
    "I_OD": 88.0, "I_OS": 85.0,
    "T_OD": 58.0, "T_OS": 59.0,
    "NS_OD": 78.0, "NS_OS": 76.0,
    "TS_OD": 88.0, "TS_OS": 86.0,
    "NI_OD": 75.0, "NI_OS": 73.0,
    "TI_OD": 82.0, "TI_OS": 80.0,
    "G_OD": 78.0, "G_OS": 76.0,
    "systemic_selected": [],
    "systemic_other": "",
    "family_history": "Yes",
    "smoking_history": "No",
    "alcohol_history": "No",
    "vision_re": "6/12",
    "vision_le": "6/18",
}


def load_test_profile(profile, profile_name):
    """Populate the form with an illustrative synthetic test profile."""
    for key, value in profile.items():
        st.session_state[key] = value
    st.session_state["active_test_profile"] = profile_name


with st.sidebar:
    st.markdown("---")
    st.markdown("## Synthetic test profiles")
    st.caption("Populate the clinical form with illustrative test inputs.")

    if st.button("Load DM-only example", key="load_dm_only", use_container_width=True):
        load_test_profile(DM_ONLY_PROFILE, "DM-only")
        st.rerun()

    if st.button("Load DM+POAG example", key="load_dm_poag", use_container_width=True):
        load_test_profile(DM_POAG_PROFILE, "DM+POAG")
        st.rerun()

    if st.session_state.get("active_test_profile"):
        st.info(f"Loaded profile: {st.session_state['active_test_profile']}")

    st.caption("Synthetic values are for software testing only, not clinical reference values.")


# ---------------------------------------------------------------------
# Clinical input form
# ---------------------------------------------------------------------
st.subheader("Patient clinical information")
st.markdown(
    '<div class="section-note">Enter the measurements from the clinical record. '
    'Use the synthetic test-profile buttons in the sidebar to populate example inputs.</div>',
    unsafe_allow_html=True,
)

with st.form("clinical_input_form"):
    with st.expander("1. Demographic and diabetes profile", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            age = st.number_input("Age (years)", min_value=1.0, max_value=120.0, step=1.0, key="age")
        with c2:
            rbs = st.number_input("RBS (mg/dl)", min_value=0.0, step=1.0, key="rbs")
        with c3:
            hba1c = st.number_input("HbA1c (%)", min_value=0.0, max_value=30.0, step=0.1, key="hba1c")
        with c4:
            esr = st.number_input("ESR (mm/hr)", min_value=0.0, step=1.0, key="esr")

        c1, c2, c3 = st.columns(3)
        with c1:
            height = st.number_input("Height (cm)", min_value=30.0, max_value=250.0, step=0.5, key="height")
        with c2:
            weight = st.number_input("Weight (kg)", min_value=1.0, max_value=400.0, step=0.5, key="weight")
        with c3:
            duration = st.text_input(
                "Diabetes duration",
                placeholder="e.g. 5 years, 6 months, New",
                help="Enter the duration as documented. It is converted to years internally.",
                key="duration",
            )

    with st.expander("2. Blood pressure and ocular biometry", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            bp = st.text_input("Blood pressure (mmHg)", placeholder="e.g. 130/80", key="bp")
        with c2:
            spherical_re = st.number_input("Spherical power — RE", step=0.25, key="spherical_re")
        with c3:
            spherical_le = st.number_input("Spherical power — LE", step=0.25, key="spherical_le")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            iop_re = st.number_input("IOP — RE (mmHg)", min_value=0.0, step=1.0, key="iop_re")
        with c2:
            iop_le = st.number_input("IOP — LE (mmHg)", min_value=0.0, step=1.0, key="iop_le")
        with c3:
            cct_re = st.number_input("CCT — RE (µm)", min_value=0.0, step=1.0, key="cct_re")
        with c4:
            cct_le = st.number_input("CCT — LE (µm)", min_value=0.0, step=1.0, key="cct_le")

        c1, c2 = st.columns(2)
        with c1:
            axial_re = st.number_input("Axial length — RE (mm)", min_value=0.0, step=0.1, key="axial_re")
        with c2:
            axial_le = st.number_input("Axial length — LE (mm)", min_value=0.0, step=0.1, key="axial_le")

    with st.expander("3. OCT / RNFL measurements", expanded=True):
        st.caption("Enter measured values in µm, using the same sector definitions as the model dataset.")
        rnfl_labels = [
            ("N_OD", "Nasal — OD"), ("N_OS", "Nasal — OS"),
            ("S_OD", "Superior — OD"), ("S_OS", "Superior — OS"),
            ("I_OD", "Inferior — OD"), ("I_OS", "Inferior — OS"),
            ("T_OD", "Temporal — OD"), ("T_OS", "Temporal — OS"),
            ("NS_OD", "Nasal-superior — OD"), ("NS_OS", "Nasal-superior — OS"),
            ("TS_OD", "Temporal-superior — OD"), ("TS_OS", "Temporal-superior — OS"),
            ("NI_OD", "Nasal-inferior — OD"), ("NI_OS", "Nasal-inferior — OS"),
            ("TI_OD", "Temporal-inferior — OD"), ("TI_OS", "Temporal-inferior — OS"),
            ("G_OD", "Global — OD"), ("G_OS", "Global — OS"),
        ]
        rnfl_values = {}
        for start in range(0, len(rnfl_labels), 3):
            cols = st.columns(3)
            for col, (key, label) in zip(cols, rnfl_labels[start:start + 3]):
                with col:
                    rnfl_values[key] = st.number_input(
                        label, min_value=0.0, step=1.0, key=key
                    )

    with st.expander("4. Medical, family and lifestyle history", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            systemic_options = [
                "Hypertension", "Hyperlipidemia", "Thyroid Status", "Cardiac",
                "Asthma", "CVA", "Renal Disease", "Ulcer", "Drug Allergy",
                "Skin Allergy", "Other",
            ]
            systemic_selected = st.multiselect(
                "Systemic history (select all that apply)",
                options=systemic_options,
                help="Select all documented conditions. This is a multiple-selection field.",
                key="systemic_selected",
            )
            systemic_other = st.text_input(
                "Specify other systemic history",
                disabled="Other" not in systemic_selected,
                key="systemic_other",
            )
            family_history = st.selectbox(
                "Family history of glaucoma",
                ["Not recorded", "No", "Yes"],
                key="family_history",
            )
        with c2:
            smoking_history = st.selectbox(
                "Smoking history",
                ["Not recorded", "No", "Yes", "Yes (3 years back)"],
                key="smoking_history",
            )
            alcohol_history = st.selectbox(
                "Alcohol history",
                ["Not recorded", "No", "Yes"],
                key="alcohol_history",
            )

    with st.expander("5. Visual acuity", expanded=True):
        acuity_options = [
            "Not recorded", "6/6", "6/6P", "6/9", "6/9P", "6/12", "6/12P",
            "6/18", "6/18P", "6/24", "6/24P", "6/36", "6/36P",
            "6/60", "6/60P", "5/60", "4/60", "2/60", "FCF", "HM", "LP+", "NLP",
        ]
        c1, c2 = st.columns(2)
        with c1:
            vision_re = st.selectbox("Visual acuity — RE", acuity_options, key="vision_re")
        with c2:
            vision_le = st.selectbox("Visual acuity — LE", acuity_options, key="vision_le")

    submitted = st.form_submit_button(
        "🔎  Generate model prediction",
        type="primary",
        use_container_width=True,
    )


# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------
if submitted:
    systemic_parts = [x for x in systemic_selected if x != "Other"]
    if "Other" in systemic_selected and systemic_other.strip():
        systemic_parts.append(systemic_other.strip())
    systemic_history = ", ".join(systemic_parts) if systemic_parts else None

    raw = {
        "Age": age,
        "RBS_(mg/dl)": rbs,
        "HbA1c_(%)": hba1c,
        "ESR_(mm/hr)": esr,
        "Spherical_RE": spherical_re,
        "Spherical_LE": spherical_le,
        "Intraoccular_Pressure_RE_(IOP)": iop_re,
        "Intraoccular_Pressure_LE_(IOP)": iop_le,
        "Central_Corneal_Thickness_RE": cct_re,
        "Central_Corneal_Thickness_LE": cct_le,
        "Axial_Length_RE": axial_re,
        "Axial_Length_LE": axial_le,
        **rnfl_values,
        "Height_(cm)": height,
        "Weight_(kg)": weight,
        "Blood_Pressure_mm_Hg": bp,
        "Diabetic_Duration": duration,
        "Systemic_History": systemic_history,
        "Famliy_History_of_Glaucoma": None if family_history == "Not recorded" else family_history,
        "History_of_Smoking": None if smoking_history == "Not recorded" else smoking_history,
        "History_of_Alcoholic": None if alcohol_history == "Not recorded" else alcohol_history,
        "Vision_RE": None if vision_re == "Not recorded" else vision_re,
        "Vision_LE": None if vision_le == "Not recorded" else vision_le,
    }

    try:
        model_input = build_model_input(raw)

        if list(model_input.columns) != expected_features:
            st.error(
                "Feature mismatch: generated features do not match the saved model "
                "feature names and order. Prediction was stopped."
            )
            st.stop()

        prediction = int(model.predict(model_input)[0])
        probabilities = model.predict_proba(model_input)[0]
        classes = list(model.classes_)
        probability_by_class = {
            int(cls): float(probabilities[i]) for i, cls in enumerate(classes)
        }
        if 0 not in probability_by_class or 1 not in probability_by_class:
            raise ValueError(f"Unexpected model classes: {classes}")

        p_dm_only = probability_by_class[0]
        p_dm_poag = probability_by_class[1]
        predicted_group = "DM+POAG" if prediction == 1 else "DM-only"

        st.divider()
        st.subheader("Prediction result")
        st.success(f"Model-predicted group: **{predicted_group}**")

        c1, c2 = st.columns(2)
        with c1:
            st.metric("DM-only model probability", f"{p_dm_only:.1%}")
            st.progress(p_dm_only)
        with c2:
            st.metric("DM+POAG model probability", f"{p_dm_poag:.1%}")
            st.progress(p_dm_poag)

        st.caption(
            "These are model output probabilities for the submitted inputs; they are not a clinical diagnosis."
        )

        with st.expander("Review all 49 engineered model inputs"):
            st.dataframe(model_input.T.rename(columns={0: "Value"}), use_container_width=True)

        with st.expander("Review the 10 selected predictors"):
            st.dataframe(
                model_input[selected_features].T.rename(columns={0: "Value"}),
                use_container_width=True,
            )

    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")
        st.exception(exc)


st.divider()
st.caption(
    "Aravind Medical Research Foundation (AMRF), Madurai | Research application"
)
