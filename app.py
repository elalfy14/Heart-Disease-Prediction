import streamlit as st
import joblib
import numpy as np
import os

model_path = os.path.join(os.getcwd(), "final_model_pipeline.pkl")
model = joblib.load(model_path)

st.title("❤️ Heart Disease Prediction App")
st.write("أدخل البيانات التالية لتجربة النموذج:")

age = st.number_input("Age", min_value=1, max_value=120, value=30)
sex = st.selectbox("Sex (1 = Male, 0 = Female)", [0, 1])
cp = st.number_input("Chest Pain Type (0-3)", min_value=0, max_value=3, value=1)
trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)", [0, 1])
restecg = st.number_input("Resting ECG results (0-2)", min_value=0, max_value=2, value=1)
thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
exang = st.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", [0, 1])
oldpeak = st.number_input("ST depression induced by exercise", min_value=0.0, max_value=10.0, value=1.0)
slope = st.number_input("Slope of peak exercise ST segment (0-2)", min_value=0, max_value=2, value=1)
ca = st.number_input("Number of major vessels (0-3)", min_value=0, max_value=3, value=0)

# بس 12 feature
input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                        thalach, exang, oldpeak, slope, ca]])

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    if prediction == 1:
        st.error("🚨 Prediction: The person is likely to have Heart Disease")
    else:
        st.success("✅ Prediction: The person is NOT likely to have Heart Disease")
