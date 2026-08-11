import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Diagnostic Risk Predictor",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Diagnostic Biomarker Risk Prediction")
st.write("Input patient lab test parameters below to generate a real-time risk evaluation.")

# Load saved artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load('rf_model.pkl')
    scaler = joblib.load('scaler.pkl')
    imputer = joblib.load('imputer.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    return model, scaler, imputer, label_encoder

model, scaler, imputer, label_encoder = load_artifacts()

# Layout input columns
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Glycemic & Metabolic")
    blood_glucose = st.number_input("Blood Glucose (mg/dL)", min_value=50.0, max_value=300.0, value=100.0, step=1.0)
    hba1c = st.number_input("HbA1C (%)", min_value=3.0, max_value=15.0, value=5.5, step=0.1)

with col2:
    st.subheader("Cardiovascular & Lipids")
    systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=70.0, max_value=220.0, value=120.0, step=1.0)
    diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=40.0, max_value=130.0, value=80.0, step=1.0)
    ldl = st.number_input("LDL Cholesterol (mg/dL)", min_value=30.0, max_value=300.0, value=100.0, step=1.0)
    hdl = st.number_input("HDL Cholesterol (mg/dL)", min_value=10.0, max_value=100.0, value=50.0, step=1.0)
    triglycerides = st.number_input("Triglycerides (mg/dL)", min_value=30.0, max_value=500.0, value=125.0, step=1.0)

with col3:
    st.subheader("Hematology")
    haemoglobin = st.number_input("Haemoglobin (g/dL)", min_value=4.0, max_value=20.0, value=13.8, step=0.1)
    mcv = st.number_input("MCV (fL)", min_value=50.0, max_value=120.0, value=87.0, step=0.1)

st.markdown("---")

# Prediction trigger
if st.button("Predict Patient Condition", type="primary"):
    # Construct input DataFrame with exact training column names
    input_data = pd.DataFrame([[
        blood_glucose, hba1c, systolic_bp, diastolic_bp, 
        ldl, hdl, triglycerides, haemoglobin, mcv
    ]], columns=[
        'Blood_glucose', 'HbA1C', 'Systolic_BP', 'Diastolic_BP',
        'LDL', 'HDL', 'Triglycerides', 'Haemoglobin', 'MCV'
    ])
    
    # Preprocess inputs
    input_imputed = imputer.transform(input_data)
    input_scaled = scaler.transform(input_imputed)
    
    # Run prediction
    prediction_idx = model.predict(input_scaled)[0]
    predicted_label = label_encoder.inverse_transform([prediction_idx])[0]
    probabilities = model.predict_proba(input_scaled)[0]
    
    # Display Result
    if predicted_label == "Fit":
        st.success(f"**Predicted Diagnosis:** {predicted_label}")
    else:
        st.warning(f"**Predicted High-Risk Condition:** {predicted_label}")
        
    # Probability Breakdown Chart
    prob_df = pd.DataFrame({
        'Condition': label_encoder.classes_,
        'Probability (%)': np.round(probabilities * 100, 2)
    }).sort_values(by='Probability (%)', ascending=False)
    
    st.subheader("Confidence Score Breakdown")
    st.dataframe(prob_df, use_container_width=True)