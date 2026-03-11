import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load('models/best_model.pkl')

st.title("Loan Approval Prediction System")

st.write("Enter applicant details below:")

# Inputs
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Marital Status", ["Yes", "No"])
dependents = st.selectbox("Dependents", [0, 1, 2, 3])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input("Applicant Income", min_value=0.0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0)

loan_amount = st.number_input("Loan Amount", min_value=0.0)
loan_term = st.number_input("Loan Amount Term", min_value=0.0)

credit_history = st.selectbox("Credit History", ["Good", "Bad"])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Encoding
gender = 1 if gender == "Male" else 0
married = 1 if married == "Yes" else 0
education = 0 if education == "Graduate" else 1
self_employed = 1 if self_employed == "Yes" else 0
credit_history = 1 if credit_history == "Good" else 0

if property_area == "Urban":
    property_area = 2
elif property_area == "Semiurban":
    property_area = 1
else:
    property_area = 0

# Feature Engineering
loan_income_ratio = loan_amount / applicant_income if applicant_income != 0 else 0

# Prediction button
if st.button("Predict Loan Approval"):

    sample = pd.DataFrame([{
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term,
        'Credit_History': credit_history,
        'Property_Area': property_area,
        'LoanIncomeRatio': loan_income_ratio
    }])

    pred = model.predict(sample)
    prob = model.predict_proba(sample)

    if pred[0] == 1:
        st.success(f"Loan Approved ✅ ({prob[0][1]*100:.2f}% confidence)")
    else:
        st.error(f"Loan Rejected ❌ ({prob[0][0]*100:.2f}% confidence)")