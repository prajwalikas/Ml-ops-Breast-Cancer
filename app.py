import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# Load trained model + scaler
# ----------------------------
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

# Must match the exact column order used during training
feature_names = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

st.set_page_config(page_title="Breast Cancer Prediction", layout="wide")
st.title("Breast Cancer Prediction")
st.caption("For educational/demo purposes only — not a diagnostic tool.")

tab1, tab2 = st.tabs(["Predict", "Model Insights"])

# ----------------------------
# Sidebar: all 30 input sliders
# ----------------------------
st.sidebar.header("Tumor Measurements")

st.sidebar.subheader("Mean")
radius_mean = st.sidebar.slider("Radius Mean", 6.0, 30.0, 14.0)
texture_mean = st.sidebar.slider("Texture Mean", 9.0, 40.0, 19.0)
perimeter_mean = st.sidebar.slider("Perimeter Mean", 40.0, 190.0, 90.0)
area_mean = st.sidebar.slider("Area Mean", 140.0, 2500.0, 650.0)
smoothness_mean = st.sidebar.slider("Smoothness Mean", 0.05, 0.17, 0.10)
compactness_mean = st.sidebar.slider("Compactness Mean", 0.02, 0.35, 0.10)
concavity_mean = st.sidebar.slider("Concavity Mean", 0.0, 0.43, 0.09)
concave_points_mean = st.sidebar.slider("Concave Points Mean", 0.0, 0.20, 0.05)
symmetry_mean = st.sidebar.slider("Symmetry Mean", 0.10, 0.30, 0.18)
fractal_dimension_mean = st.sidebar.slider("Fractal Dimension Mean", 0.05, 0.10, 0.06)

st.sidebar.subheader("Standard Error")
radius_se = st.sidebar.slider("Radius SE", 0.1, 3.0, 0.4)
texture_se = st.sidebar.slider("Texture SE", 0.3, 4.9, 1.2)
perimeter_se = st.sidebar.slider("Perimeter SE", 0.7, 22.0, 2.9)
area_se = st.sidebar.slider("Area SE", 6.0, 542.0, 40.0)
smoothness_se = st.sidebar.slider("Smoothness SE", 0.001, 0.03, 0.007)
compactness_se = st.sidebar.slider("Compactness SE", 0.002, 0.14, 0.025)
concavity_se = st.sidebar.slider("Concavity SE", 0.0, 0.40, 0.03)
concave_points_se = st.sidebar.slider("Concave Points SE", 0.0, 0.05, 0.01)
symmetry_se = st.sidebar.slider("Symmetry SE", 0.007, 0.08, 0.02)
fractal_dimension_se = st.sidebar.slider("Fractal Dimension SE", 0.0009, 0.03, 0.003)

st.sidebar.subheader("Worst")
radius_worst = st.sidebar.slider("Radius Worst", 7.0, 37.0, 16.0)
texture_worst = st.sidebar.slider("Texture Worst", 12.0, 50.0, 25.0)
perimeter_worst = st.sidebar.slider("Perimeter Worst", 50.0, 252.0, 107.0)
area_worst = st.sidebar.slider("Area Worst", 185.0, 4254.0, 880.0)
smoothness_worst = st.sidebar.slider("Smoothness Worst", 0.07, 0.22, 0.13)
compactness_worst = st.sidebar.slider("Compactness Worst", 0.02, 1.06, 0.25)
concavity_worst = st.sidebar.slider("Concavity Worst", 0.0, 1.25, 0.27)
concave_points_worst = st.sidebar.slider("Concave Points Worst", 0.0, 0.29, 0.11)
symmetry_worst = st.sidebar.slider("Symmetry Worst", 0.15, 0.66, 0.29)
fractal_dimension_worst = st.sidebar.slider("Fractal Dimension Worst", 0.05, 0.21, 0.08)

# ----------------------------
# Tab 1: Prediction
# ----------------------------
with tab1:
    st.write("Adjust the measurements in the sidebar, then click Predict.")

    if st.button("Predict"):
        input_data = np.array([[
            radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean,
            compactness_mean, concavity_mean, concave_points_mean, symmetry_mean, fractal_dimension_mean,
            radius_se, texture_se, perimeter_se, area_se, smoothness_se,
            compactness_se, concavity_se, concave_points_se, symmetry_se, fractal_dimension_se,
            radius_worst, texture_worst, perimeter_worst, area_worst, smoothness_worst,
            compactness_worst, concavity_worst, concave_points_worst, symmetry_worst, fractal_dimension_worst
        ]])

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0]

        if prediction == 0:
            st.error(f"Prediction: Malignant (confidence: {proba[0]*100:.1f}%)")
        else:
            st.success(f"Prediction: Benign (confidence: {proba[1]*100:.1f}%)")

        st.write("Prediction Probabilities")
        st.progress(float(proba[1]))
        col1, col2 = st.columns(2)
        col1.metric("Malignant", f"{proba[0]*100:.1f}%")
        col2.metric("Benign", f"{proba[1]*100:.1f}%")

# ----------------------------
# Tab 2: Model Insights
# ----------------------------
with tab2:
    st.subheader("Which features drive the prediction?")
    coefficients = model.coef_[0]
    coef_df = pd.DataFrame({'feature': feature_names, 'coefficient': coefficients})
    coef_df = coef_df.sort_values('coefficient')

    fig, ax = plt.subplots(figsize=(8, 10))
    colors = ['red' if c < 0 else 'green' for c in coef_df['coefficient']]
    ax.barh(coef_df['feature'], coef_df['coefficient'], color=colors)
    ax.set_xlabel("Coefficient (negative = pushes toward malignant, positive = pushes toward benign)")
    st.pyplot(fig)

    st.subheader("Model Performance on Test Data")
    # From final evaluation on the held-out test set
    cm = np.array([[63, 1], [1, 106]])

    fig2, ax2 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'], ax=ax2)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    st.pyplot(fig2)

    st.metric("Test Accuracy", "98.83%")