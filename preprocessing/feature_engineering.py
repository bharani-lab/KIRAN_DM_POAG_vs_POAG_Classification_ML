"""
Feature engineering for the DM-only vs DM+POAG prediction model.

This module reproduces the feature engineering documented in the
Lasso_29oct_26_Final notebook. It creates the exact 49-column model matrix.
The fitted sklearn pipeline performs median imputation, scaling,
LASSO-based selection, and Random Forest prediction.
"""

import re
import numpy as np
import pandas as pd


MODEL_FEATURES = [
    "Age",
    "RBS_(mg/dl)",
    "HbA1c_(%)",
    "ESR_(mm/hr)",
    "Spherical_RE",
    "Spherical_LE",
    "Intraoccular_Pressure_RE_(IOP)",
    "Intraoccular_Pressure_LE_(IOP)",
    "Central_Corneal_Thickness_RE",
    "Central_Corneal_Thickness_LE",
    "Axial_Length_RE",
    "Axial_Length_LE",
    "N_OD",
    "N_OS",
    "S_OD",
    "S_OS",
    "I_OD",
    "I_OS",
    "T_OD",
    "T_OS",
    "NS_OD",
    "NS_OS",
    "TS_OD",
    "TS_OS",
    "NI_OD",
    "NI_OS",
    "TI_OD",
    "TI_OS",
    "G_OD",
    "G_OS",
    "BMI",
    "Systolic_BP",
    "Diastolic_BP",
    "Diabetic_Duration_Years",
    "SH_Hypertension",
    "SH_Hyperlipidemia",
    "SH_Thyroid",
    "SH_Cardiac",
    "SH_Asthma",
    "SH_CVA_Stroke",
    "SH_Renal",
    "SH_GI_Ulcer",
    "SH_Allergy",
    "SH_Other",
    "Family_History_Glaucoma",
    "Smoking_History",
    "Alcohol_History",
    "Vision_Severity_RE",
    "Vision_Severity_LE",
]

DIRECT_NUMERIC_FEATURES = [
    "Age",
    "RBS_(mg/dl)",
    "HbA1c_(%)",
    "ESR_(mm/hr)",
    "Spherical_RE",
    "Spherical_LE",
    "Intraoccular_Pressure_RE_(IOP)",
    "Intraoccular_Pressure_LE_(IOP)",
    "Central_Corneal_Thickness_RE",
    "Central_Corneal_Thickness_LE",
    "Axial_Length_RE",
    "Axial_Length_LE",
    "N_OD", "N_OS", "S_OD", "S_OS",
    "I_OD", "I_OS", "T_OD", "T_OS",
    "NS_OD", "NS_OS", "TS_OD", "TS_OS",
    "NI_OD", "NI_OS", "TI_OD", "TI_OS",
    "G_OD", "G_OS",
]

MISSING_VALUES = {"", "-", "na", "n/a", "nan", "none", "null"}


def _clean_numeric(value):
    """Convert a clinical measurement to float; invalid/missing -> NaN."""
    if value is None:
        return np.nan
    if isinstance(value, str):
        value = value.strip().replace(",", "")
        if value.lower() in MISSING_VALUES:
            return np.nan
    return pd.to_numeric(value, errors="coerce")


def duration_to_years(value):
    """Use the same year/month/week/day conversion as the development notebook."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan

    value = str(value).strip().lower()
    if value == "new":
        return 0.0

    years = re.search(r"(\d+(?:\.\d+)?)\s*years?", value)
    months = re.search(r"(\d+(?:\.\d+)?)\s*months?", value)
    weeks = re.search(r"(\d+(?:\.\d+)?)\s*weeks?", value)
    days = re.search(r"(\d+(?:\.\d+)?)\s*days?", value)

    total = 0.0
    if years:
        total += float(years.group(1))
    if months:
        total += float(months.group(1)) / 12
    if weeks:
        total += float(weeks.group(1)) / 52.1429
    if days:
        total += float(days.group(1)) / 365.25

    if not any([years, months, weeks, days]):
        return np.nan
    return total


def vision_severity(value):
    """Reproduce the notebook's Snellen visual-acuity severity categories."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan

    v = str(value).strip().upper().strip("'\"").strip().replace("-", "/")

    mild = {
        "6/6", "6/6P", "6/9", "6/9P", "6/12", "6/12P"
    }
    moderate = {
        "6/18", "6/18P", "6/24", "6/24P", "6/36", "6/36P"
    }
    severe = {
        "6/60", "6/60P", "5/60", "4/60", "2/60",
        "FCF", "HM", "LP+", "NLP"
    }

    if v in mild:
        return 0
    if v in moderate:
        return 1
    if v in severe:
        return 2
    return np.nan


def _systemic_history_features(value):
    """Reproduce the systemic-history regex rules from the training notebook."""
    names = [
        "SH_Hypertension",
        "SH_Hyperlipidemia",
        "SH_Thyroid",
        "SH_Cardiac",
        "SH_Asthma",
        "SH_CVA_Stroke",
        "SH_Renal",
        "SH_GI_Ulcer",
        "SH_Allergy",
        "SH_Other",
    ]

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {name: np.nan for name in names}

    s = re.sub(r"\s+", " ", str(value)).strip()

    patterns = {
        "SH_Hypertension": r"\bHypertension\b",
        "SH_Hyperlipidemia": r"\bHyperlipidemia\b",
        "SH_Thyroid": r"\bThyroid(?: Status)?\b|\bHypothyroidism\b",
        "SH_Cardiac": r"\bCardiac\b",
        "SH_Asthma": r"\bAsthma\b",
        "SH_CVA_Stroke": r"\bCVA\b|\bStroke/Neuro\b",
        "SH_Renal": r"\bRenal Disease\b|\bKidney Stone\b",
        "SH_GI_Ulcer": r"\bStomach Ulser\b|\bUlcer\b",
        "SH_Allergy": r"\bDrug Allergy\b|\bSkin Allergy\b",
    }

    result = {
        name: int(bool(re.search(pattern, s, flags=re.IGNORECASE)))
        for name, pattern in patterns.items()
    }

    known_pattern = (
        r"\bDiabetes\b|\bDiabtes\b|\bDiabets\b|"
        r"\bHypertension\b|\bHyperlipidemia\b|"
        r"\bThyroid(?: Status)?\b|\bHypothyroidism\b|"
        r"\bCardiac\b|\bAsthma\b|\bCVA\b|\bStroke/Neuro\b|"
        r"\bRenal Disease\b|\bKidney Stone\b|"
        r"\bStomach Ulser\b|\bUlcer\b|"
        r"\bDrug Allergy\b|\bSkin Allergy\b"
    )

    remaining = re.sub(known_pattern, "", s, flags=re.IGNORECASE)
    result["SH_Other"] = int(
        re.sub(r"[\s,;/\-]+", "", remaining) != ""
    )
    return result


def build_model_input(raw):
    """
    Convert one clinician-entered patient record into the exact 49 model inputs.

    Expected raw keys:
      Direct numeric model variables listed in DIRECT_NUMERIC_FEATURES,
      Height_(cm), Weight_(kg), Blood_Pressure_mm_Hg,
      Diabetic_Duration, Systemic_History,
      Famliy_History_of_Glaucoma, History_of_Smoking,
      History_of_Alcoholic, Vision_RE, Vision_LE.

    Returns a one-row pandas DataFrame in the exact training feature order.
    """
    row = {}

    # Features entered directly as numeric clinical measurements.
    for feature in DIRECT_NUMERIC_FEATURES:
        row[feature] = _clean_numeric(raw.get(feature))

    # BMI: same formula as development notebook.
    height = _clean_numeric(raw.get("Height_(cm)"))
    weight = _clean_numeric(raw.get("Weight_(kg)"))
    if pd.notna(height) and pd.notna(weight) and height > 0 and weight > 0:
        row["BMI"] = weight / ((height / 100.0) ** 2)
    else:
        row["BMI"] = np.nan

    # Blood pressure: split systolic and diastolic values.
    bp = raw.get("Blood_Pressure_mm_Hg")
    if bp is None or str(bp).strip().lower() in MISSING_VALUES:
        row["Systolic_BP"] = np.nan
        row["Diastolic_BP"] = np.nan
    else:
        parts = re.split(r"\s*/\s*", str(bp).strip(), maxsplit=1)
        if len(parts) == 2:
            row["Systolic_BP"] = _clean_numeric(parts[0])
            row["Diastolic_BP"] = _clean_numeric(parts[1])
        else:
            row["Systolic_BP"] = np.nan
            row["Diastolic_BP"] = np.nan

    row["Diabetic_Duration_Years"] = duration_to_years(
        raw.get("Diabetic_Duration")
    )

    # Systemic history flags.
    row.update(_systemic_history_features(raw.get("Systemic_History")))

    # Match the development notebook:
    # missing family-history entries were filled as "No"; any non-"No" value = 1.
    family = raw.get("Famliy_History_of_Glaucoma")
    if family is None or pd.isna(family):
        family = "No"
    family_text = str(family).strip().lower()
    row["Family_History_Glaucoma"] = 0 if family_text == "no" else 1

    # Match the notebook's smoking and alcohol mappings.
    smoking = raw.get("History_of_Smoking")
    smoking_text = "" if smoking is None else str(smoking).strip().lower()
    row["Smoking_History"] = {
        "no": 0,
        "yes": 1,
        "yes(3 years back)": 1,
    }.get(smoking_text, np.nan)

    alcohol = raw.get("History_of_Alcoholic")
    alcohol_text = "" if alcohol is None else str(alcohol).strip().lower()
    row["Alcohol_History"] = {
        "no": 0,
        "yes": 1,
    }.get(alcohol_text, np.nan)

    row["Vision_Severity_RE"] = vision_severity(raw.get("Vision_RE"))
    row["Vision_Severity_LE"] = vision_severity(raw.get("Vision_LE"))

    # Exact feature order expected by the saved pipeline.
    model_df = pd.DataFrame([row]).reindex(columns=MODEL_FEATURES)

    if model_df.shape[1] != 49:
        raise ValueError(f"Expected 49 model features, got {model_df.shape[1]}")

    return model_df
