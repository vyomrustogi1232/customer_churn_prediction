# Model Evaluation Summary - Customer Churn Prediction

This document provides a detailed summary of the performance of various machine learning models implemented for customer churn prediction. The models were evaluated based on their accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC on both training and test datasets.

---

## Logistic Regression

**Best parameters:** `{'logreg__C': 0.01, 'logreg__max_iter': 2000, 'poly__degree': 3}`
**Best CV accuracy:** `0.6256671728642688`

### Test Scores
**Confusion Matrix:**
```
[[744 284]
 [ 68 304]]
```
**Classification Report:**
```
               precision    recall  f1-score   support

           0       0.92      0.72      0.81      1028
           1       0.52      0.82      0.63       372

    accuracy                           0.75      1400
   macro avg       0.72      0.77      0.72      1400
weighted avg       0.81      0.75      0.76      1400
```
**ROC-AUC:** `0.8415900485335344`

### Train Scores
**Confusion Matrix:**
```
[[2975 1138]
 [ 281 1206]]
```
**Classification Report:**
```
               precision    recall  f1-score   support

           0       0.91      0.72      0.81      4113
           1       0.51      0.81      0.63      1487

    accuracy                           0.75      5600
   macro avg       0.71      0.77      0.72      5600
weighted avg       0.81      0.75      0.76      5600
```
**ROC-AUC:** `0.8471666510519649`

---

## Decision Tree

**Best parameters:** `{'tree__criterion': 'entropy', 'tree__max_depth': 6, 'tree__min_samples_leaf': 1, 'tree__min_samples_split': 10}`
**Best CV accuracy:** `0.8262792596298201`

### Test Scores
**Confusion Matrix:**
```
[[865 163]
 [144 228]]
```
**Classification Report:**
```
               precision    recall  f1-score   support

           0       0.86      0.84      0.85      1028
           1       0.58      0.61      0.60       372

    accuracy                           0.78      1400
   macro avg       0.72      0.73      0.72      1400
weighted avg       0.78      0.78      0.78      1400
```
**ROC-AUC:** `0.8321775239529727`

### Train Scores
**Confusion Matrix:**
```
[[3606  507]
 [ 586  901]]
```
**Classification Report:**
```
               precision    recall  f1-score   support

           0       0.86      0.88      0.87      4113
           1       0.64      0.61      0.62      1487

    accuracy                           0.80      5600
   macro avg       0.75      0.74      0.75      5600
weighted avg       0.80      0.80      0.80      5600
```
**ROC-AUC:** `0.8547796765582123`

---

## Random Forest

**Best parameters:** `{'rf__n_estimators': 1000, 'rf__min_samples_split': 10, 'rf__min_samples_leaf': 9, 'rf__max_features': 'log2', 'rf__max_depth': 10, 'rf__bootstrap': True}`
**Best CV accuracy:** `0.8379670420569505`

### Test Scores
**Confusion Matrix:**
```
[[917 111]
 [182 190]]
```
**Classification Report:**
```
               precision    recall  f1-score   support

           0       0.83      0.89      0.86      1028
           1       0.63      0.51      0.56       372

    accuracy                           0.79      1400
   macro avg       0.73      0.70      0.71      1400
weighted avg       0.78      0.79      0.78      1400
```
**ROC-AUC:** `0.8426059579097109`

### Train Scores
**Confusion Matrix:**
```
[[3803  310]
 [ 647  840]]
```
**Classification Report:**
```
               precision    recall  f1-score   support

           0       0.85      0.92      0.89      4113
           1       0.73      0.56      0.64      1487

    accuracy                           0.83      5600
   macro avg       0.79      0.74      0.76      5600
weighted avg       0.82      0.83      0.82      5600
```
**ROC-AUC:** `0.8935329137474941`

---

## XGBoost

**Best parameters:** `{'xgb__subsample': 1.0, 'xgb__reg_lambda': 1.5, 'xgb__reg_alpha': 0, 'xgb__n_estimators': 100, 'xgb__min_child_weight': 1, 'xgb__max_depth': 2, 'xgb__learning_rate': 0.22749999999999998, 'xgb__gamma': 2, 'xgb__colsample_bytree': 0.7}`
**Best CV accuracy:** `0.8435043857074831`

### Test Scores
**Confusion Matrix:**
```
[[911 117]
 [180 192]]
```
**Classification Report:**
```
               precision    recall  f1-score   support

           0       0.84      0.89      0.86      1028
           1       0.62      0.52      0.56       372

    accuracy                           0.79      1400
   macro avg       0.73      0.70      0.71      1400
weighted avg       0.78      0.79      0.78      1400
```
**ROC-AUC:** `0.8408578615957492`

### Train Scores
**Confusion Matrix:**
```
[[3737  376]
 [ 707  780]]
```
**Classification Report:**
```
               precision    recall  f1-score   support

           0       0.84      0.91      0.87      4113
           1       0.67      0.52      0.59      1487

    accuracy                           0.81      5600
   macro avg       0.76      0.72      0.73      5600
weighted avg       0.80      0.81      0.80      5600
```
**ROC-AUC:** `0.8520644352522085`

---

## Ensemble Results

### Voting Ensemble (Equal Weights) Results:
**Accuracy:** `0.7528571428571429`
**Precision:** `0.5227272727272727`
**Recall:** `0.803763440860215`
**F1-Score:** `0.6334745762711864`

**Confusion Matrix:**
```
[[755 273]
 [ 73 299]]
```

### Voting Ensemble (Weighted) Results:
**Accuracy:** `0.7514285714285714`
**Precision:** `0.5209059233449478`
**Recall:** `0.803763440860215`
**F1-Score:** `0.6321353065539113`

**Confusion Matrix:**
```
[[753 275]
 [ 73 299]]
```

### Stacking Ensemble Results:
**Accuracy:** `0.7521428571428571`
**Precision:** `0.5215889464594128`
**Recall:** `0.8118279569892473`
**F1-Score:** `0.6351209253417456`

**Confusion Matrix:**
```
[[751 277]
 [ 70 302]]
```

---

## Conclusion and Comparison

So, looking at how well our models performed on the test data:

-   **ROC-AUC**: Random Forest (0.8426) and Logistic Regression (0.8416) showed the highest ROC-AUC scores among individual models, indicating good overall discriminative power. XGBoost was close behind with 0.8409.
-   **Accuracy**: Random Forest (0.79) and XGBoost (0.79) achieved the highest accuracy, followed by Decision Tree (0.78) and Logistic Regression (0.75).
-   **Precision (Class 1 - Churn)**: Random Forest (0.63) and XGBoost (0.62) had the best precision for the churn class, meaning fewer false positives for churn prediction.
-   **Recall (Class 1 - Churn)**: Logistic Regression (0.82) had the highest recall for the churn class, meaning it was best at identifying actual churners, though at the cost of lower precision. Ensemble models also demonstrated high recall (around 0.80-0.81).
-   **F1-Score (Class 1 - Churn)**: Logistic Regression (0.63) and the ensemble models (around 0.63-0.64) achieved the highest F1-scores for the churn class, representing a good balance between precision and recall.

Overall, Random Forest and XGBoost provided a strong balance of accuracy and ROC-AUC. The Logistic Regression model showed very high recall for the churn class, which can be valuable in scenarios where identifying as many churners as possible is critical, even if it means more false positives. The ensemble models (Voting and Stacking) performed comparably to Logistic Regression in terms of accuracy and F1-score for the churn class, and showed strong recall, leveraging the strengths of multiple models.

Ultimately, picking the "best" model really comes down to what the business needs most. It's all about balancing the cost of accidentally flagging someone as a churner (false positive) against the cost of missing a real churner (false negative).
