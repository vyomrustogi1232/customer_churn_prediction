from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures

def create_logistic_pipeline(random_state=42):

    # Make the pipeline
    pipeline = Pipeline([
        ("poly", PolynomialFeatures(include_bias=False)),
        ("logreg", LogisticRegression(random_state=random_state, class_weight='balanced'))
    ])

    # Return the pipeline
    return pipeline