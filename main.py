from src.data_preprocessing import load_data_preprocessed
from src.models import create_logistic_pipeline, create_decision_tree_pipeine, create_random_forest_pipeline
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import numpy as np

# Ignore any warnings that might come up
import warnings
warnings.filterwarnings("ignore")

def logistic_regression():
    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(subset_size=7000, test_size=0.20, encoding=True, encoding_type='one_hot_encoding')

    # Make the pipeline
    pipeline = create_logistic_pipeline()

    # Make the parameter grid for tuning
    param_grid = {
        'poly__degree': [1, 2, 3],
        'logreg__C': [0.001, 0.01, 0.1, 1, 10 ,100],
        'logreg__max_iter': [2000, 1500, 1000]
    }

    # Make the grid for gridSearchCV
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        n_jobs=-1,
        scoring='f1'
    )

    # Train
    grid.fit(X_train, y_train)

    # Find the best model
    best_model = grid.best_estimator_

    # Print the best model
    print("Best parameters:", grid.best_params_)
    print("Best CV accuracy:", grid.best_score_)

    # Test evaluation
    test_pred = best_model.predict(X_test)
    test_prob = best_model.predict_proba(X_test)[:,1]

    test_matrix = confusion_matrix(y_test, test_pred)
    test_report = classification_report(y_test, test_pred)
    test_roc_auc_score = roc_auc_score(y_test, test_prob)

    print("\nTest Scores")
    print(f"\nConfusion Matrix:\n", test_matrix)
    print(f"\nClassification Report:\n", test_report)
    print(f"\nROC-AUC:", test_roc_auc_score)

    # Train evaluation
    train_pred = best_model.predict(X_train)
    train_prob = best_model.predict_proba(X_train)[:,1]

    train_matrix = confusion_matrix(y_train, train_pred)
    train_report = classification_report(y_train, train_pred)
    train_roc_auc_score = roc_auc_score(y_train, train_prob)

    print("\nTrain Scores")
    print(f"\nConfusion Matrix:\n", train_matrix)
    print(f"\nClassification Report:\n", train_report)
    print(f"\nROC-AUC:", train_roc_auc_score)

    # Returning the model
    return best_model

def decision_tree():
    
    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(subset_size=7000, test_size=0.20, encoding=True, encoding_type='one_hot_encoding')
    
    # Make the pipeline
    pipeline = create_decision_tree_pipeine()

    # Make the parameter grid
    param_grid = {
    'tree__max_depth': np.arange(1, 16),
    'tree__min_samples_split': np.arange(1, 11),
    'tree__min_samples_leaf': np.arange(1, 6),
    'tree__criterion': ['gini', 'entropy']
    }

    #  Make the grid
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        n_jobs=-1,
        cv=5,
        scoring='roc_auc', # Because of the big imbalance in the data
    )

    # Train
    grid.fit(X_train, y_train)

    # Find the best model
    best_model = grid.best_estimator_

    # Print the best model
    print("Best parameters:", grid.best_params_)
    print("Best CV accuracy:", grid.best_score_)

    # Test evaluation
    test_pred = best_model.predict(X_test)
    test_prob = best_model.predict_proba(X_test)[:,1]

    test_matrix = confusion_matrix(y_test, test_pred)
    test_report = classification_report(y_test, test_pred)
    test_roc_auc_score = roc_auc_score(y_test, test_prob)

    print("\nTest Scores")
    print(f"\nConfusion Matrix:\n", test_matrix)
    print(f"\nClassification Report:\n", test_report)
    print(f"\nROC-AUC:", test_roc_auc_score)

    # Train evaluation
    train_pred = best_model.predict(X_train)
    train_prob = best_model.predict_proba(X_train)[:,1]

    train_matrix = confusion_matrix(y_train, train_pred)
    train_report = classification_report(y_train, train_pred)
    train_roc_auc_score = roc_auc_score(y_train, train_prob)

    print("\nTrain Scores")
    print(f"\nConfusion Matrix:\n", train_matrix)
    print(f"\nClassification Report:\n", train_report)
    print(f"\nROC-AUC:", train_roc_auc_score)

    # Returning the model
    return best_model

def random_forest():
    
    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(subset_size=7000, test_size=0.20, encoding=True, encoding_type='one_hot_encoding')
    
    # Make the pipeline
    pipeline = create_random_forest_pipeline()

    # Make the parameter grid
    param_grid = {
        'rf__n_estimators': np.arange(100, 1001, 100),
        'rf__max_depth': list(np.arange(10, 101, 10)) + [None],
        'rf__min_samples_split': np.arange(1, 11),
        'rf__min_samples_leaf': np.arange(1, 11),
        'rf__max_features': ['sqrt', 'log2'],
        'rf__bootstrap': [True, False]
    }

    # Make the grid
    grid = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=50,
        n_jobs=-1,
        cv=5,
        random_state=42,
        scoring='roc_auc'
    )

        # Train
    grid.fit(X_train, y_train)

    # Find the best model
    best_model = grid.best_estimator_

    # Print the best model
    print("Best parameters:", grid.best_params_)
    print("Best CV accuracy:", grid.best_score_)

    # Test evaluation
    test_pred = best_model.predict(X_test)
    test_prob = best_model.predict_proba(X_test)[:,1]

    test_matrix = confusion_matrix(y_test, test_pred)
    test_report = classification_report(y_test, test_pred)
    test_roc_auc_score = roc_auc_score(y_test, test_prob)

    print("\nTest Scores")
    print(f"\nConfusion Matrix:\n", test_matrix)
    print(f"\nClassification Report:\n", test_report)
    print(f"\nROC-AUC:", test_roc_auc_score)

    # Train evaluation
    train_pred = best_model.predict(X_train)
    train_prob = best_model.predict_proba(X_train)[:,1]

    train_matrix = confusion_matrix(y_train, train_pred)
    train_report = classification_report(y_train, train_pred)
    train_roc_auc_score = roc_auc_score(y_train, train_prob)

    print("\nTrain Scores")
    print(f"\nConfusion Matrix:\n", train_matrix)
    print(f"\nClassification Report:\n", train_report)
    print(f"\nROC-AUC:", train_roc_auc_score)

    # Returning the model
    return best_model

if __name__ == "__main__":
    best_model = random_forest()