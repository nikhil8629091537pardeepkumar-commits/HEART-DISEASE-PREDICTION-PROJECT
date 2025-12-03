import streamlit as st
import pandas as pd
import joblib

# Load pipeline
pipeline = joblib.load("heart_disease_pipeline.pkl")

st.title("Heart Disease Prediction App")

# Example average values from your dataset (replace with actual dataset means)
avg_values = {
    "Age": 54,
    "Resting_BP": 132,
    "Cholesterol": 246,
    "Max_HR": 150,
    "Fasting_Blood_Sugar": 0.15,
    "Exercise_Angina": 0.2,
    "Oldpeak": 1.0,
    "ST_Slope": 1,  # example encoding
    "Sex": 1,       # 1=Male, 0=Female
    "Chest_Pain_Type": 2  # 0-3 encoding
}

# -----------------------
# Sliders / inputs
# -----------------------
age = st.slider("Age", 20, 100, avg_values["Age"])
st.write(f"Average Age: {avg_values['Age']}")

sex = st.selectbox("Sex (0=Female, 1=Male)", [0,1], index=avg_values["Sex"])
st.write(f"Average Sex: {avg_values['Sex']}")

resting_bp = st.slider("Resting Blood Pressure", 80, 200, avg_values["Resting_BP"])
st.write(f"Average Resting BP: {avg_values['Resting_BP']}")

cholesterol = st.slider("Cholesterol", 100, 400, avg_values["Cholesterol"])
st.write(f"Average Cholesterol: {avg_values['Cholesterol']}")

fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1], index=int(avg_values["Fasting_Blood_Sugar"]>0.5))
st.write(f"Average Fasting Blood Sugar: {avg_values['Fasting_Blood_Sugar']}")

max_hr = st.slider("Max Heart Rate", 60, 220, avg_values["Max_HR"])
st.write(f"Average Max HR: {avg_values['Max_HR']}")

exercise_angina = st.selectbox("Exercise Induced Angina", [0,1], index=int(avg_values["Exercise_Angina"]>0.5))
st.write(f"Average Exercise Angina: {avg_values['Exercise_Angina']}")

oldpeak = st.slider("Oldpeak (ST depression induced by exercise)", 0.0, 10.0, avg_values["Oldpeak"])
st.write(f"Average Oldpeak: {avg_values['Oldpeak']}")

chest_pain = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3], index=avg_values["Chest_Pain_Type"])
st.write(f"Average Chest Pain Type: {avg_values['Chest_Pain_Type']}")

st_slope = st.selectbox("ST Slope (0-2)", [0,1,2], index=avg_values["ST_Slope"])
st.write(f"Average ST Slope: {avg_values['ST_Slope']}")

# Prepare input dataframe
input_df = pd.DataFrame([{
    "Age": age,
    "Sex": sex,
    "Resting_BP": resting_bp,
    "Cholesterol": cholesterol,
    "Fasting_Blood_Sugar": fasting_bs,
    "Max_HR": max_hr,
    "Exercise_Angina": exercise_angina,
    "Oldpeak": oldpeak,
    "Chest_Pain_Type": chest_pain,
    "ST_Slope": st_slope
}])

st.subheader("Current Input Values")
st.table(input_df)

# Prediction
if st.button("Predict"):
    prediction = pipeline.predict(input_df)[0]
    result = "probabably Heart Disease \nplease go to doctor" if prediction == 1 else "Never Heart Disease \nyou are healthy so enjoy your moment"
    st.success(result)
