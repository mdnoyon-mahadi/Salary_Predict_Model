import pandas as pd
import joblib
import streamlit as st

algorithm = joblib.load("income_model.pkl")
encoders = joblib.load("encoders.pkl")

def opts(col):
    # Dropdown options come from the encoder itself (so they always match the model)
    return [c for c in encoders[col].classes_ if isinstance(c, str)]

st.title("Income Prediction App")

age = st.number_input("Age", 17, 90, 30)
workclass = st.selectbox("Workclass", opts("workclass"))
education = st.selectbox("Education", opts("education"))
education_num = st.number_input("Education Number", 1, 16, 10)
marital_status = st.selectbox("Marital Status", opts("marital-status"))
occupation = st.selectbox("Occupation", opts("occupation"))
relationship = st.selectbox("Relationship", opts("relationship"))
race = st.selectbox("Race", opts("race"))
sex = st.selectbox("Sex", opts("sex"))
capital_gain = st.number_input("Capital Gain", min_value=0)
capital_loss = st.number_input("Capital Loss", min_value=0)
hours_per_week = st.number_input("Hours Per Week", 1, 99, 40)
native_country = st.selectbox("Native Country", opts("native-country"))

if st.button("Predict Income"):
    input_data = pd.DataFrame([{
        "age": age, "workclass": workclass, "education": education,
        "education-num": education_num, "marital-status": marital_status,
        "occupation": occupation, "relationship": relationship, "race": race,
        "sex": sex, "capital-gain": capital_gain, "capital-loss": capital_loss,
        "hours-per-week": hours_per_week, "native-country": native_country,
    }])

    # Encode only the columns that exist in the input ('income' is NOT an input)
    for col in input_data.columns:
        if col in encoders:
            input_data[col] = encoders[col].transform(input_data[col])

    pred = algorithm.predict(input_data)
    st.success(f"Predicted Income: {encoders['income'].inverse_transform(pred)[0]}")