from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def create_logistic_pipeline(random_state=42):

    # Make the pipeline
    pipeline = Pipeline([
        ("poly", PolynomialFeatures(include_bias=False)),
        ("logreg", LogisticRegression(random_state=random_state, class_weight='balanced'))
    ])

    # Return the pipeline
    return pipeline

def create_decision_tree_pipeine(random_state=42):
    
    # Create the pipeline
    pipeline = Pipeline([
        ("tree", DecisionTreeClassifier(random_state=random_state))
    ])

    # Return the pipeline
    return pipeline

def create_random_forest_pipeline(random_state=42):

    # Create the pipeline
    pipeline = Pipeline([
        ('rf', RandomForestClassifier(random_state=random_state))
    ])

    # Return the pipeline
    return pipeline

def create_xgboost_pipeline(random_state=42):

    # Create the pipeline
    pipeline = Pipeline([
        ("xgb", XGBClassifier(random_state=random_state))
    ])

    # Return the pipeline
    return pipeline