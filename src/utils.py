import pandas as pd

def load_data(file_path):
    # Load and return the data
    df = pd.read_csv(file_path)
    return df

def get_features():

    # Make the list that contain the features that need scaling
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']

    # Make the list that contains the features that need encoding
    categorical_features = ['InternetService', 'Contract', 'PaymentMethod']

    # Return the lists
    return numerical_features, categorical_features