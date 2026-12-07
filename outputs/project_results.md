# Project 04 — First Machine Learning Classifier

## Prediction task
Predict whether a Titanic passenger survived using passenger class, sex, age and fare.
The target is `survived` (0 = did not survive, 1 = survived). The features are `pclass`,
`sex`, `age` and `fare`. Sex is encoded as female = 1 and male = 0.

## Data preparation and split
- Rows retained after dropping missing values in the selected columns: 714
- Training rows: 571
- Test rows: 143
- Split: 80% train / 20% test, `random_state=42`, `stratify=y`.

## Baseline and model results
- Majority-class baseline accuracy: **0.594**
- Decision Tree test accuracy (max_depth=4): **0.797**
- Did the model beat the baseline? **True** (the model is higher than the baseline).
- Mean squared error of predicted survival probabilities: **0.152**.
  This is calculated from `predict_proba` and the true 0/1 labels.

## Confusion matrix explanation
| Cell | Count | Meaning |
|---|---:|---|
| True Negative (TN) | 72 | Actual non-survivor correctly predicted as non-survivor. |
| False Positive (FP) | 13 | Actual non-survivor incorrectly predicted as survivor. |
| False Negative (FN) | 16 | Actual survivor incorrectly predicted as non-survivor. |
| True Positive (TP) | 42 | Actual survivor correctly predicted as survivor. |

## Classification report
```text
                 precision    recall  f1-score   support

Did not survive       0.82      0.85      0.83        85
       Survived       0.76      0.72      0.74        58

       accuracy                           0.80       143
      macro avg       0.79      0.79      0.79       143
   weighted avg       0.80      0.80      0.80       143
```

## Feature importance
The largest feature-importance score in this fitted tree belongs to **sex**.
These scores describe how the fitted tree used the features; they do not show cause and effect.

## Tree depth and overfitting
The depth experiment trains trees with maximum depths 1 through 12 and records both training
and test accuracy. The highest test accuracy in this run occurs at depth
**3** (0.811).
A very deep tree can fit details and noise in the training data, raising training accuracy
without improving performance on unseen passengers.

## Limitation
This model uses only four input features and drops rows with missing values, which reduces
the available dataset. The Titanic dataset is a small historical example; its patterns
should not be generalised to other populations. Accuracy alone does not describe all types
of error, so the confusion matrix and class-level precision/recall should also be reviewed.

## Reproducibility
The split and model use `random_state=42`. The cleaned selected columns are saved in
`data/titanic_selected.csv` after the first successful dataset retrieval.
