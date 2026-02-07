from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from xgboost import XGBClassifier
from src.utils import get_params
from src.data_preprocessing import load_data_preprocessed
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

def create_ensemble_models():

    # Step 1: Load data
    X_train, X_test, y_train, y_test = load_data_preprocessed(
        subset_size=7000,
        test_size=0.20,
        encoding=True,
        encoding_type='one_hot_encoding'
    )
    
    # Model 1: Logistic Regression
    logreg = LogisticRegression(
        C=0.01,
        max_iter=2000,
        class_weight='balanced',
        random_state=42
    )
    logreg.fit(X_train, y_train)
    
    # Model 2: Decision Tree 
    decision_tree = DecisionTreeClassifier(
        max_depth=6,
        criterion='entropy',
        min_samples_split=10,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42
    )
    decision_tree.fit(X_train, y_train)
    
    # Model 3: Random Forest
    rf = RandomForestClassifier(
        n_estimators=1000,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=9,
        max_features='log2',
        class_weight='balanced',
        random_state=42,
        bootstrap=True,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    
    # Model 4: XGBoost
    scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
    xgboost = XGBClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.2275,
        subsample=1.0,
        colsample_bytree=0.7,
        gamma=2,
        min_child_weight=1,
        reg_alpha=0,
        reg_lambda=1.5,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
        n_jobs=-1
    )

    xgboost.fit(X_train, y_train)
    
    # Make the dictionary containing all of the models
    models_dict = {
        'Logistic Regression': logreg,
        'Decision Tree': decision_tree,
        'Random Forest': rf,
        'XGBoost': xgboost
    }

    # Return the models
    return models_dict

