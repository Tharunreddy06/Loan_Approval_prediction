import pandas as pd
import joblib


def predict_test(test_df):

    model = joblib.load('models/best_model.pkl')

    loan_ids = test_df['Loan_ID']
    X = test_df.drop('Loan_ID', axis=1)

    predictions = model.predict(X)

    predictions = ['Y' if p == 1 else 'N' for p in predictions]

    output = pd.DataFrame({
        'Loan_ID': loan_ids,
        'Loan_Status': predictions
    })

    output.to_csv('data/processed/submission.csv', index=False)

    print("\nPrediction saved in data/processed/submission.csv")


def user_prediction():

    model = joblib.load('models/best_model.pkl')

    print("\n--- Manual Loan Prediction ---")

    # Gender
    print("\nSelect Gender:")
    print("1. Male")
    print("2. Female")
    gender_choice = int(input("Enter choice: "))
    gender = 1 if gender_choice == 1 else 0

    # Married
    print("\nSelect Marital Status:")
    print("1. Yes")
    print("2. No")
    married_choice = int(input("Enter choice: "))
    married = 1 if married_choice == 1 else 0

    # Dependents
    dependents = int(input("\nEnter Dependents (0/1/2/3): "))

    # Education
    print("\nSelect Education:")
    print("1. Graduate")
    print("2. Not Graduate")
    education_choice = int(input("Enter choice: "))
    education = 0 if education_choice == 1 else 1

    # Self Employed
    print("\nSelf Employed?")
    print("1. Yes")
    print("2. No")
    self_choice = int(input("Enter choice: "))
    self_employed = 1 if self_choice == 1 else 0

    # Income
    applicant_income = float(input("\nEnter Applicant Income: "))
    coapplicant_income = float(input("Enter Coapplicant Income: "))

    # Loan
    loan_amount = float(input("Enter Loan Amount: "))
    loan_term = float(input("Enter Loan Amount Term: "))

    # Credit History
    print("\nCredit History:")
    print("1. Good")
    print("2. Bad")
    credit_choice = int(input("Enter choice: "))
    credit_history = 1 if credit_choice == 1 else 0

    # Property Area
    print("\nSelect Property Area:")
    print("1. Urban")
    print("2. Semiurban")
    print("3. Rural")
    property_choice = int(input("Enter choice: "))

    if property_choice == 1:
        property_area = 2
    elif property_choice == 2:
        property_area = 1
    else:
        property_area = 0

    # Feature Engineering
    loan_income_ratio = loan_amount / applicant_income if applicant_income != 0 else 0

    # Proper DataFrame with feature names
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
        print(f"\nLoan Approved ✅ ({prob[0][1]*100:.2f}% confidence)")
    else:
        print(f"\nLoan Rejected ❌ ({prob[0][0]*100:.2f}% confidence)")