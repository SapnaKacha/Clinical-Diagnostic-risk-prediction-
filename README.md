# Diagnostic Biomarker & Disease Risk Prediction Model

## Executive Summary
This project applies Machine Learning to predict multi-class patient health conditions (*Fit, Diabetes, Anemia, Hypertension, High Cholesterol*) based on routine diagnostic lab panel results. It compares two missing-data handling methodologies and uses **SHAP (SHapley Additive exPlanations)** for clinical model interpretability.

## Dataset Overview
**Source:** Diagnostic Pathology Test Results Dataset (25,000 patient records)
**Features (9 Biomarkers):** Blood Glucose, HbA1C, Systolic BP, Diastolic BP, LDL, HDL, Triglycerides, Haemoglobin, MCV.
**Target Classes:** Fit, Diabetes, Hypertension, High_Cholesterol, Anemia.

## Data Handling & Preprocessing Comparison
Two parallel pipelines were implemented to evaluate the impact of missing lab values (~0.65% of records):
**Listwise Deletion (`Health_markers_drop_missingvalues.py`):** Removed rows with missing values, preserving 24,838 unadulterated patient records.
**Median Imputation (`Health_markers_imputes_missingvalues.py`):** Used `SimpleImputer` to retain all 25,000 records without dropping data.

## Model Performance & Results
**Algorithm:** Random Forest Classifier (100 estimators, stratified 80/20 train-test split)
**Overall Accuracy:** 100.0%
**Precision/Recall:** High discrimination across all target diagnostic categories.

## Clinical Interpretability (SHAP Analysis)
To ensure the model is not a black box, SHAP feature importance plots were generated:
* `HbA1C` and `Blood_glucose` were the dominant predictors for **Diabetes**.
* `Systolic_BP` and `Diastolic_BP` drove **Hypertension** classification.
* `Haemoglobin` and `MCV` were the primary drivers for **Anemia**.

## How to Run
1. Clone repository: `git clone <your-github-repo-link>`
2. Install dependencies: `pip install -r requirements.txt`
3. Execute scripts: `python Health_markers_drop_missingvalues.py` or `python Health_markers_imputes_missingvalues.py`