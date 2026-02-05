import pandas as pd
import numpy as np

# Load the data
df = pd.read_csv("../raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Make a list of features that need to be modified
columns = [
    'Churn',
    'PaperlessBilling',
    'StreamingMovies',
    'StreamingTV',
    'TechSupport',
    'DeviceProtection',
    'OnlineSecurity',
    'MultipleLines',
    'Dependents',
    'Partner',
    'PhoneService',
    'OnlineBackup',
    'gender'
]

# Chang the yes and the no's to binary values
for feature in columns:
    df[feature] = df[feature].map({'Yes': 1, 'No': 0, 'No internet service': 0, 'No phone service':0, 'Male':0, 'Female':1})

# Fix total charges
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")



# Remove the customerID feature because it doesnt help with prediction
df = df.drop('customerID', axis=1)

# Save to csv
df.to_csv("../processed/customer_churn.csv")
    