import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------
# 1️⃣ Load saved model and scaler
# ---------------------------------------------------
model = joblib.load("xgb_income_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------------------------------------------
# 2️⃣ Streamlit Page Configuration
# ---------------------------------------------------
st.set_page_config(page_title="Income Prediction App 💰", layout="centered")
st.title("💰 Adult Income Prediction App")
st.write("Predict whether a person earns **more or less than $50K** per year using census data.")

# ---------------------------------------------------
# 3️⃣ User Input Section
# ---------------------------------------------------
st.header("📋 Enter Person Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=17, max_value=90, value=30)
    workclass = st.selectbox("Workclass", [
        "Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov",
        "Local-gov", "State-gov", "Without-pay", "Never-worked"
    ])
    education = st.selectbox("Education", [
        "Bachelors", "Some-college", "11th", "HS-grad", "Prof-school",
        "Assoc-acdm", "Assoc-voc", "9th", "7th-8th", "12th",
        "Masters", "1st-4th", "10th", "Doctorate", "5th-6th", "Preschool"
    ])
    marital_status = st.selectbox("Marital Status", [
        "Married-civ-spouse", "Divorced", "Never-married", "Separated",
        "Widowed", "Married-spouse-absent", "Married-AF-spouse"
    ])
    occupation = st.selectbox("Occupation", [
        "Tech-support", "Craft-repair", "Other-service", "Sales",
        "Exec-managerial", "Prof-specialty", "Handlers-cleaners",
        "Machine-op-inspct", "Adm-clerical", "Farming-fishing",
        "Transport-moving", "Priv-house-serv", "Protective-serv", "Armed-Forces"
    ])

with col2:
    relationship = st.selectbox("Relationship", [
        "Wife", "Own-child", "Husband", "Not-in-family", "Other-relative", "Unmarried"
    ])
    sex = st.selectbox("Sex", ["Male", "Female"])
    capital_gain = st.number_input("Capital Gain", min_value=0, value=0)
    capital_loss = st.number_input("Capital Loss", min_value=0, value=0)
    hours_per_week = st.number_input("Hours per Week", min_value=1, max_value=100, value=40)

# ---------------------------------------------------
# 4️⃣ Create DataFrame from user input
# ---------------------------------------------------
input_data = pd.DataFrame({
    "age": [age],
    "workclass": [workclass],
    "education": [education],
    "marital.status": [marital_status],
    "occupation": [occupation],
    "relationship": [relationship],
    "sex": [sex],
    "capital.gain": [capital_gain],
    "capital.loss": [capital_loss],
    "hours.per.week": [hours_per_week]
})

# ---------------------------------------------------
# 5️⃣ Encode categorical variables
# ---------------------------------------------------
# Create a temporary encoder to numerically encode user input
# (In production, you’d load saved encoders to keep same mappings)
le = LabelEncoder()
for col in input_data.select_dtypes(include='object').columns:
    input_data[col] = le.fit_transform(input_data[col])

# ---------------------------------------------------
# 6️⃣ Scale the input features
# ---------------------------------------------------
input_scaled = scaler.transform(input_data)

# ---------------------------------------------------
# 7️⃣ Predict using the model
# ---------------------------------------------------
if st.button("🔍 Predict Income"):
    prediction = model.predict(input_scaled)
    result = ">50K" if prediction[0] == 1 else "<=50K"

    st.success(f"💵 **Predicted Income:** {result}")

    if result == ">50K":
        st.balloons()
