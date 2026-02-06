from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from src.utils import get_params
import tensorflow as tf
from tensorflow.keras.layers import Dense #type: ignore
from tensorflow.keras.models import Sequential #type: ignore
from tensorflow.keras.losses import BinaryCrossentropy #type: ignore
from tensorflow.keras.optimizers import Adam #type: ignore
from tensorflow.keras.regularizers import l2 #type: ignore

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

def create_neural_network(hp):

    # Get the paramters
    L2_LAMBDA, RANDOM_SEED = get_params()

    # Make the random seed
    tf.random.set_seed(RANDOM_SEED)

    # Make the model
    model = Sequential()

    # Choose the number of hidden layers
    n_layers = hp.Int("n_layers", min_value=1, max_value=5, step=1)

    # Input layer + hidden layers
    for i in range(n_layers):
        units = hp.Int(f"units_{i}", min_value=8, max_value=128, step=8)
        model.add(
            Dense(
                units=units,
                activation='relu',
                kernel_regularizer=l2(L2_LAMBDA)
            )
        )
    
    # Make the output layer
    model.add(Dense(1))

    # Choose the learning rate
    learning_rate = hp.Float("learning_rate", 1e-4, 1e-2, sampling="log")

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=BinaryCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    # Return the model
    return model