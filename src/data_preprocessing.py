from src.utils import load_data, get_features
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def load_data_preprocessed(subset_size=1000, random_state=42, test_size=0.40, cv=False, cv_test_size=0.50, encoding=False, encoding_type="one_hot_encoding", scaling=True):
    # Load the data
    df = load_data(r'data/processed/customer_churn.csv')

    # Take the sample
    df = df.sample(n=subset_size, random_state=random_state)
    
    # Seperate the target
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Split the dataset into train/test/dev datasets
    if cv:

        # Split the train dataset
        X_train, x, y_train, y = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)

        # Split the test and the dev set
        X_test, X_cv, y_test, y_cv = train_test_split(x, y, test_size=cv_test_size, stratify=y, random_state=random_state)

        # Delete the temporary variables
        del X, y, x

        data = [X_train, X_cv, X_test, y_train, y_cv, y_test]

    else:

        # Split the data into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)

        # Delete the temporary data
        del X, y

        # Make the data list
        data = [X_train, X_test, y_train, y_test]

    # Manage encoding
    if encoding:
        data = encode(data, encoding_type, cv, scaling)

    return data
    
def encode(data, encoding_type, cv, scaling):
    
    # Split the data
    if len(data) == 4:
        X_train, X_test, y_train, y_test = data
    else:
        X_train, X_cv, X_test, y_train, y_cv, y_test = data

    # Get the feature names
    numerical_features, categorical_features = get_features()

    # Make the transformers
    if scaling:
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
    else:
        numerical_transformer = "passthrough"

    if encoding_type == 'one_hot_encoding':
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore'))
        ])
    else:
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])

    # Make the processor
    processor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features),
        ]
    )

    # Transform the features
    if len(data) == 4:
        X_train_transformed = processor.fit_transform(X_train)
        X_test_transformed = processor.transform(X_test)
        datasets = [X_train_transformed, X_test_transformed, y_train, y_test]
    else:
        X_train_scaled = processor.fit_transform(X_train)
        X_cv_scaled = processor.transform(X_cv)
        X_test_scaled = processor.transform(X_test)
        datasets_cv = [X_train_scaled, X_cv_scaled, X_test_scaled, y_train, y_cv, y_test]
    
    # Return the data
    if cv:
        return datasets_cv
    return datasets

