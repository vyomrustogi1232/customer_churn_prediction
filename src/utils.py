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

def get_params():
    L2_LAMBDA = 0.01
    RANDOM_SEED = 42

    return L2_LAMBDA, RANDOM_SEED