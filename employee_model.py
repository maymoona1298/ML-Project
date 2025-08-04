import streamlit as st
import joblib
import numpy as np


# Load model and preprocessors
xgb_gridd=joblib.load('Extended_Employee_Performance_and_Productivity_Data.pkl')
sc=joblib.load('scaler.pkl')
le=joblib.load('le.pkl')
le1=joblib.load('le1.pkl')
le2=joblib.load('le2.pkl')
le3=joblib.load('le3.pkl')



st.title("Employee Resignation Predictor")
st.header('Enter Employee Information')


# user Inputs
age = st.number_input("Age", 18, 65)
gender = st.selectbox("Gender", ["Male", "Female"])
department = st.selectbox("Department", ["IT", "Finance", "Engineering", "Customer Support","HR","Operations","Marketing","Sales","Legal"])
education_level = st.selectbox("Education Level", ["High School", "Bachelor", "Master", "PhD"])
job_title = st.selectbox("Job Title",["Specialist","Analyst","Developer","Manager","Engineer","Technician","Consultant",])
years_at_company = st.number_input("Years at Company", 0, 40)
performance_score = st.number_input("Performance Score",0,50)
salary = st.number_input("Monthly Salary", 1000, 50000)
work_hours = st.number_input("Work Hours Per Week	",0,80)
projects_handled = st.number_input("Projects Handled", 0, 50)
overtime_hours = st.number_input("Overtime Hours", 0, 100)
sick_days = st.number_input("Sick_Days",0,40)
remote_work_frequency = st.number_input("Remote Work Frequency",0,150)
team_size = st.number_input("Team Size",0,50)
training_hours = st.number_input("Training Hours", 0, 200)
promotions = st.number_input("Promotions",0,20)
satisfaction = st.slider("Satisfaction Score", 0.0, 5.0, step=0.1)

# Encode inputs
department_encoded = le.transform([department])[0]
gender_encoded = le1.transform([gender])[0]
job_title_encoded = le2.transform([job_title])[0]
education_level_encoded = le3.transform([education_level])[0]


# Combine inputs
features = [[age, gender_encoded, department_encoded, education_level_encoded, job_title_encoded, years_at_company,
             performance_score, salary, work_hours, projects_handled, overtime_hours, sick_days,
             remote_work_frequency, team_size, training_hours, promotions, satisfaction]]


# Scale features
features_scaled = sc.transform(features)

# Prediction
if st.button("Predict Resignation"):
    result = xgb_gridd.predict(features_scaled)[0]
    if result == 1:
        st.error("⚠️ This employee is likely to resign.")
    else:
        st.success("✅ This employee is likely to stay.")

