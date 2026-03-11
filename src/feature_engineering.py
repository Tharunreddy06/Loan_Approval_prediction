from sklearn.preprocessing import LabelEncoder
import numpy as np

def feature_engineering(df, is_train=True):

    # Replace zero income before division
    df['ApplicantIncome'] = df['ApplicantIncome'].replace(0, 1)

    # Safe feature creation
    df['LoanIncomeRatio'] = df['LoanAmount'] / df['ApplicantIncome']

    # Remove infinity values
    df['LoanIncomeRatio'] = df['LoanIncomeRatio'].replace([np.inf, -np.inf], 0)

    # Dependents conversion
    df['Dependents'] = df['Dependents'].replace('3+', 3)
    df['Dependents'] = df['Dependents'].astype(int)

    # Label Encoding
    cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']

    if is_train:
        cols.append('Loan_Status')

    le = LabelEncoder()

    for col in cols:
        df[col] = le.fit_transform(df[col])

    return df