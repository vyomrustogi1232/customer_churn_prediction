# Customer Churn Prediction

## Overview
Ever wonder which customers might leave? This project dives into predicting customer churn using a bunch of different machine learning models. Our main goal is to spot those customers who are likely to churn, so businesses can step in and try to keep them around. We've built a full machine learning setup here, covering everything from getting the data ready to fine-tuning our models and even combining a few together for better results.

## Project Structure
-   `data/`: Contains raw and processed datasets, along with scripts for data cleaning and visualization.
    -   `data/raw/`: Original unprocessed data.
    -   `data/processed/`: Cleaned and preprocessed data ready for model training.
    -   `data/scripts/`: Scripts for data manipulation (`clean_data.py`) and exploratory data analysis (`visualise_data.ipynb`).
-   `src/`: Core source code for the machine learning pipeline.
    -   `src/data_preprocessing.py`: Handles data loading, sampling, splitting, and transformations (scaling, encoding).
    -   `src/models.py`: Defines the architectures for individual machine learning models (Logistic Regression, Decision Tree, Random Forest, XGBoost, Neural Network) and ensemble models.
    -   `src/utils.py`: Contains utility functions for data loading, feature definition, and global parameters.
    -   `main.py`: The main script that orchestrates the entire workflow, from data loading to model training, hyperparameter tuning, and evaluation.
-   `keras_tuner_dir/`: Stores results and checkpoints from Keras Tuner's hyperparameter optimization runs for the neural network.
-   `summary/`: Contains the `summary.md` file, detailing the model evaluation results.

## Key Features
-   **Modular Design**: Organized codebase with dedicated modules for data preprocessing, model definitions, and utilities.
-   **Data Preprocessing Pipeline**: Robust pipeline using `scikit-learn` for handling categorical and numerical features, including imputation, scaling, and one-hot encoding.
-   **Multiple Machine Learning Models**: We've put several different classification algorithms to the test, including:
    -   Logistic Regression
    -   Decision Tree
    -   Random Forest
    -   XGBoost
    -   Neural Network (tuned with Keras Tuner)
-   **Hyperparameter Tuning**: Utilizes `Keras Tuner` for optimizing neural network hyperparameters and `GridSearchCV` (implicitly through the process described by results) for other models to find the best model configurations.
-   **Ensemble Modeling**: Incorporates voting and stacking ensemble methods to combine the strengths of individual models for improved prediction performance.
-   **Comprehensive Evaluation**: Models are evaluated using a range of metrics including Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC for both test and training sets.

## Results Summary
The project evaluated several models for customer churn prediction. The best performing individual model was Random Forest with a Test ROC-AUC of 0.8426 and an accuracy of 0.79. The ensemble models also showed competitive performance, with the Stacking Ensemble achieving a Test ROC-AUC (not explicitly provided but inferred from overall performance and F1) and an accuracy of 0.7521, and the Voting Ensemble (Equal Weights) achieving an accuracy of 0.7528.

For detailed results and further analysis, please refer to `summary/summary.md`.

## How to Run the Project

To run this project, please follow these steps:

1.  **Clone the Repository (if you haven't already):**
    ```bash
    git clone https://github.com/vyomrustogi1232/customer_churn_prediction.git
    cd customer_churn_prediction
    ```

2.  **Create a Virtual Environment:**
    It's recommended to use a virtual environment to manage project dependencies.
    ```bash
    python -m venv venv
    ```

3.  **Activate the Virtual Environment:**
    *   **On Windows:**
        ```bash
        .\venv\Scripts\activate
        ```
    *   **On macOS/Linux:**
        ```bash
        source venv/bin/activate
        ```

4.  **Install Dependencies:**
    Once the virtual environment is activated, install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

5.  **Run the Main Script:**
    After installing dependencies, you can run the main script to train and evaluate the models:
    ```bash
    python main.py
    ```

This will execute the model training, hyperparameter tuning, and evaluation as defined in `main.py`. Output and results will be printed to the console.