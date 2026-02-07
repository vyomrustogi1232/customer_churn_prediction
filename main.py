from src.data_preprocessing import load_data_preprocessed
from src.models import create_logistic_pipeline, create_decision_tree_pipeine, create_random_forest_pipeline, create_xgboost_pipeline, create_neural_network, create_ensemble_models
from src.utils import get_params
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import VotingClassifier, StackingClassifier
from tensorflow.keras.callbacks import EarlyStopping #type:ignore
from tensorflow.math import sigmoid #type: ignore
import numpy as np
import keras_tuner as kt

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

def xgboost():

    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(subset_size=7000, test_size=0.20, encoding=True, encoding_type='one_hot_encoding')

    # Make the pipeline
    pipeline = create_xgboost_pipeline()

    # Make the parameter grid for tuning
    param_grid = {
        "xgb__n_estimators": np.arange(50, 301, 50),        # Number of trees in the ensemble
        "xgb__max_depth": np.arange(2, 10),                 # Maximum depth of each tree
        "xgb__learning_rate": np.linspace(0.01, 0.3, 5),    # Step size for boosting
        "xgb__subsample": np.linspace(0.7, 1.0, 4),         # Fraction of training samples used for each tree
        "xgb__colsample_bytree": np.linspace(0.7, 1.0, 4),  # Fraction of features used for each tree
        "xgb__gamma": [0, 1, 2],                            # Minimum loss reduction to make a split
        "xgb__min_child_weight": [1, 3, 5],                 # Minimum sum of weights to allow a split
        "xgb__reg_alpha": [0, 0.5, 1],                      # L1 Regularization
        "xgb__reg_lambda": [1, 1.5, 2]                      # L2 Regularization
    }

    # Make the grid
    grid = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        cv=5,
        n_iter=50,
        n_jobs=-1,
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

def neural_networks():

    # Load the data
    X_train, X_test, X_cv, y_train, y_test, y_cv = load_data_preprocessed(subset_size=700, encoding=True, encoding_type='one_hot_encoding', cv=True)
    L2_LAMBDA, RANDOM_SEED = get_params()

    # Setup the tuner
    tuner = kt.RandomSearch(
        create_neural_network,
        objective='val_accuracy',
        max_trials=50,
        executions_per_trial=3,
        directory='keras_tuner_dir',
        project_name='customer_churn_prediction',
        overwrite=True,
        seed=RANDOM_SEED
    )

    # Setup the early stopping
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=50,
        restore_best_weights=True,
        verbose=1
    )

    # Run the hyperparameter search
    tuner.search(
        X_train, y_train,
        epochs=100,
        validation_data=(X_cv, y_cv),
        callbacks=[early_stop]
    )

    # Get the best model
    best_model = tuner.get_best_models(num_models=1)[0]
    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]

    # Print the detail
    print("Best hyperparameters")
    print(f"Number of layers: {best_hp.get('n_layers')}")
    for i in range(best_hp.get('n_layers')):
        print(f"Units in layer {i}: {best_hp.get(f'units_{i}')}")
    print(f"Learning rate: {best_hp.get('learning_rate')}")

    # Evaluate on the test set
    y_logits = best_model.predict(X_test)
    y_probs = sigmoid(y_logits)
    y_pred = (y_probs >= 0.5).numpy().astype(int).flatten()

    test_acc = accuracy_score(y_test, y_pred)

    # Print the results
    print(f"Test Accuracy: {test_acc}")

    # Return
    return best_model, best_hp, test_acc

def ensemble():

    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(
        subset_size=7000,
        test_size=0.20,
        encoding=True,
        encoding_type='one_hot_encoding'
    )

    # Create the models with the tuner hyperparameters
    model_dict = create_ensemble_models()

    # Ensemble 1 the voting classifier
    voting_ensemble_equal = VotingClassifier(
        estimators=[
            ('logreg', model_dict['Logistic Regression']),
            ('dt', model_dict['Decision Tree']),
            ('rf', model_dict['Random Forest']),
            ('xgb', model_dict['XGBoost'])
        ],
        voting='soft',
        n_jobs=-1
    )

    # Train and print the metrics
    voting_ensemble_equal.fit(X_train, y_train)
    test_pred_voting = voting_ensemble_equal.predict(X_test)

    print("\nVoting Ensemble (Equal Weights) Results:")
    print(f"Accuracy: {accuracy_score(y_test, test_pred_voting)}")
    print(f"Precision: {precision_score(y_test, test_pred_voting)}")
    print(f"Recall: {recall_score(y_test, test_pred_voting)}")
    print(f"F1-Score: {f1_score(y_test, test_pred_voting)}")
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred_voting))
    print()

    # Ensemble 2 the voting weighted classifier
    voting_ensemble_weighted = VotingClassifier(
        estimators=[
            ('logreg', model_dict['Logistic Regression']),
            ('dt', model_dict['Decision Tree']),
            ('rf', model_dict['Random Forest']),
            ('xgb', model_dict['XGBoost'])
        ],
        voting='soft',
        weights=[1, 1, 2, 2],
        n_jobs=-1
    )

    # Train and print the metrics of the ensemble
    voting_ensemble_weighted.fit(X_train, y_train)
    test_pred_voting_weighted = voting_ensemble_weighted.predict(X_test)

    print("\nVoting Ensemble (Weighted) Results:")
    print(f"Accuracy: {accuracy_score(y_test, test_pred_voting_weighted)}")
    print(f"Precision: {precision_score(y_test, test_pred_voting_weighted)}")
    print(f"Recall: {recall_score(y_test, test_pred_voting_weighted)}")
    print(f"F1-Score: {f1_score(y_test, test_pred_voting_weighted)}")
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred_voting_weighted))
    print()

    # Ensemble 3 stacking classifier
    stacking_ensemble = StackingClassifier(
        estimators=[
            ('logreg', model_dict['Logistic Regression']),
            ('dt', model_dict['Decision Tree']),
            ('rf', model_dict['Random Forest']),
            ('xgb', model_dict['XGBoost'])
        ],
        final_estimator=LogisticRegression(random_state=42, class_weight='balanced'),
        cv=5,
        n_jobs=-1
    )

    # Train and print the metrics of the ensemble
    stacking_ensemble.fit(X_train, y_train)
    test_pred_stacking_ensemble = stacking_ensemble.predict(X_test)

    print("\nStacking Ensemble) Results:")
    print(f"Accuracy: {accuracy_score(y_test, test_pred_stacking_ensemble)}")
    print(f"Precision: {precision_score(y_test, test_pred_stacking_ensemble)}")
    print(f"Recall: {recall_score(y_test, test_pred_stacking_ensemble)}")
    print(f"F1-Score: {f1_score(y_test, test_pred_stacking_ensemble)}")
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred_stacking_ensemble))

if __name__ == "__main__":
    best_model = ensemble()