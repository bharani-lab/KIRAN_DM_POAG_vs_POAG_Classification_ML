# DM+POAG Detection Using Machine Learning
### External Validation, Feature Selection and SHAP Explainability

## Live Application
Access the application here:

https://kirandmpoagvspoagclassificationml-gdp2aerthe3r5hkoknya89.streamlit.app/

The application accepts clinical and ophthalmic input features and generates a model-based prediction for classification of diabetic patients with respect to POAG
---

## 1. Project Overview

This project develops and externally validates machine-learning models to distinguish patients with **diabetes mellitus and primary open-angle glaucoma (DM+POAG)** from patients with **diabetes mellitus alone (DM-only)**.

The objective is to identify clinically relevant patterns associated with POAG among diabetic patients using clinical and ophthalmic parameters, including optical coherence tomography (OCT) and retinal nerve fibre layer (RNFL) measurements.

Four machine-learning algorithms were evaluated. The final selected model is a **LASSO-selected Random Forest classifier**, developed for prediction using 49 input features, with 10 predictors selected internally.

The project also incorporates SHAP-based explainability and a Streamlit application for interactive model inference.

## 2. Dataset Description

| Dataset | Sample size | Description |
|---|---:|---|
| Development cohort | 333 | Model development and internal evaluation |
| Training cohort | 266 | Model training and cross-validation |
| Internal test cohort | 67 | Internal model evaluation |
| External validation cohort | 117 | Independent external evaluation |

The external validation cohort consisted of:

- DM-only: 53 participants
- DM+POAG: 64 participants

### Target variable

| Class | Encoding | Description |
|---|---:|---|
| DM-only | 0 | Diabetes mellitus without POAG |
| DM+POAG | 1 | Diabetes mellitus with POAG |

The model accepts 49 clinical and ophthalmic input features.

## 3. Machine-Learning Algorithms Evaluated

Four machine-learning algorithms were evaluated:

1. Logistic Regression
2. Support Vector Machine (SVM)
3. Random Forest
4. Extreme Gradient Boosting (XGBoost)

### Model development strategy

- Stratified training and testing split (80:20).
- Five-fold stratified cross-validation.
- Hyperparameter optimization.
- Feature selection integrated into the model-development workflow to reduce data leakage.
- Internal test evaluation.
- Independent external validation.

### Cross-validation performance

| Algorithm | Cross-validation F1-score |
|---|---:|
| Logistic Regression | 0.9131 |
| SVM | 0.9014 |
| Random Forest | 0.9223 |
| XGBoost | 0.9170 |


## 4. External Validation Performance

All four trained models were evaluated using the independent external validation cohort (n = 117).

| Model | Accuracy | Sensitivity | Specificity | Precision | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9231 | 0.8750 | 0.9811 | 0.9825 | 0.9256 | 0.9909 | 52 | 1 | 8 | 56 |
| SVM | 0.9316 | 0.8906 | 0.9811 | 0.9828 | 0.9344 | 0.9915 | 52 | 1 | 7 | 57 |
| **Random Forest** | **0.9658** | **0.9531** | **0.9811** | **0.9839** | **0.9683** | **0.9926** | **52** | **1** | **3** | **61** |
| XGBoost | 0.9145 | 0.8594 | 0.9811 | 0.9821 | 0.9167 | 0.9767 | 52 | 1 | 9 | 55 |

The Random Forest model achieved the highest external validation accuracy, sensitivity, precision, F1-score and ROC-AUC among the four evaluated algorithms.

## 5. External Validation — Confusion Matrix and ROC Curve

The final Random Forest model achieved the following classification results:

| Actual / Predicted | DM-only (0) | DM+POAG (1) |
|---|---:|---:|
| DM-only (0) | 52 | 1 |
| DM+POAG (1) | 3 | 61 |

- True Negative (TN): 52
- False Positive (FP): 1
- False Negative (FN): 3
- True Positive (TP): 61

### Confusion Matrix

![Random Forest External Validation Confusion Matrix](Model_Evaluation/RF_External_Confusion_Matrix.png)

### ROC Curve

![Random Forest External Validation ROC Curve](Model_Evaluation/RF_External_ROC_Curve.png)

The model correctly classified 124 of the 129 external validation participants. Two DM-only participants were incorrectly classified as DM+POAG, while three DM+POAG participants were incorrectly classified as DM-only.

## 6. Final Model and Feature Selection

The final deployed model is a **LASSO-selected Random Forest classifier**.

The model accepts 49 input features and selects 10 predictors through the fitted feature-selection procedure.

### Selected predictors

1. Age
2. S_OS
3. I_OD
4. I_OS
5. NS_OS
6. TS_OD
7. TI_OS
8. BMI
9. Family_History_Glaucoma
10. Alcohol_History

The feature-selection configuration is stored in `model/selected_features.json`, while the complete input feature definition is maintained in `model/input_features.json`.

## 7. SHAP Explainability — External Validation

SHAP (SHapley Additive exPlanations) was used to investigate the contribution of individual predictors to the externally validated Random Forest model's predictions.

The analysis provides global model interpretability through feature importance and feature contribution distributions.

### SHAP Feature Importance

![Random Forest SHAP Feature Importance](Model_Evaluation/Random_Forest_SHAP_Feature_Importance.png)

### SHAP Beeswarm Plot

![Random Forest SHAP Beeswarm](Model_Evaluation/Random_Forest_SHAP_Beeswarm.png)

### Interpretation

- **SHAP feature importance:** Ranks predictors according to their mean absolute SHAP values.
- **SHAP beeswarm plot:** Shows the distribution and direction of feature contributions across participants.
- Positive and negative SHAP values indicate contributions towards different model output classes, according to the class and output convention used in the analysis.

SHAP values explain model behaviour and feature contributions. They do not establish biological causality or independent clinical risk.

## 8. Model Deployment

The final externally validated Random Forest model was saved using Joblib and integrated into a Streamlit application.

### Main model artifact

`model/LASSO_RandomForest_External_Validated.joblib`

### Supporting files

| File | Purpose |
|---|---|
| `model/LASSO_RandomForest_External_Validated.joblib` | Saved trained model |
| `model/input_features.json` | Defines the 49 required input features |
| `model/selected_features.json` | Stores the 10 selected predictors |
| `preprocessing/feature_engineering.py` | Implements feature-engineering operations |
| `app.py` | Streamlit application |
| `requirements.txt` | Python dependencies |

### Prediction workflow

1. Accept 49 clinical and ophthalmic input features.
2. Apply the required feature-engineering operations.
3. Apply the fitted preprocessing and feature-selection procedure.
4. Select the 10 predictors.
5. Generate the Random Forest classification.
6. Return the predicted class and prediction probabilities.

The application provides an interactive interface for research-oriented model evaluation.

### Run the application locally

Clone the repository:

```bash
git clone https://github.com/bharani-lab/KIRAN_DM_POAG_vs_POAG_Classification_ML.git
```

Navigate to the project directory:

```bash
cd KIRAN_DM_POAG_vs_POAG_Classification_ML
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

## 9. Repository Structure

```text
KIRAN_DM_POAG_vs_POAG_Classification_ML/
│
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
│
├── assets/
│   └── poag_diabetes_header.png
│
├── model/
│   ├── input_features.json
│   ├── LASSO_RandomForest_External_Validated.joblib
│   ├── MD+POAG_vs_POAG_Model_code.ipynb
│   └── selected_features.json
│
├── Model_Evaluation/
│   ├── Random_Forest_SHAP_Beeswarm.png
│   ├── Random_Forest_SHAP_Feature_Importance.png
│   ├── RF_External_Confusion_Matrix.png
│   └── RF_External_ROC_Curve.png
│
└── preprocessing/
    └── feature_engineering.py
```

## 10. Important Notes

- External validation is distinct from internal test evaluation.
- The final model uses the previously fitted and externally validated Random Forest pipeline.
- The application accepts 49 input features and uses the fitted feature-selection procedure to select 10 predictors.
- SHAP analysis provides model-level explanations but does not establish causality.
- Patient-level clinical data and individual prediction outputs are not included in this repository.
- Model predictions are intended for research and evaluation, not as a standalone clinical diagnosis.
- Performance in this external cohort does not guarantee equivalent performance in other populations.
- Further prospective and multicentre validation is required before clinical implementation.

## 11. Conclusion

The LASSO-selected Random Forest model demonstrated promising performance in distinguishing DM+POAG from DM-only participants in the independent external validation cohort, achieving **96.58% accuracy, 95.31% sensitivity, 98.11% specificity and an ROC-AUC of 0.9926**.

SHAP-based explainability provides additional insight into the features contributing to overall model predictions.

The integrated deployment workflow supports feature engineering, preprocessing, feature selection and prediction using 49 input variables, with 10 predictors selected internally by the fitted model pipeline.

---

**Project:** DM+POAG Classification Using Machine Learning  
**Research repository:** [KIRAN_DM_POAG_vs_POAG_Classification_ML](https://github.com/bharani-lab/KIRAN_DM_POAG_vs_POAG_Classification_ML)  
**Institution:** Aravind Medical Research Foundation (AMRF), Madurai, India