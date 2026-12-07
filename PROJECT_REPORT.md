# Project Report — First Machine Learning Classifier

## 1. Introduction
This project demonstrates a supervised machine learning classification pipeline using Scikit-Learn. A Decision Tree model is trained to predict whether a passenger survived the Titanic disaster.

## 2. Problem Statement
Predict passenger survival using passenger class, sex, age and fare. The target variable is `survived`; the remaining four columns are the input features.

## 3. Dataset
The project uses Seaborn's Titanic example dataset (`sns.load_dataset("titanic")`). Only `survived`, `pclass`, `sex`, `age` and `fare` are selected. Rows missing one of these selected values are dropped. Sex is encoded as female = 1 and male = 0. The selected cleaned data is cached in the `data` folder after the first successful download.

## 4. Tools and Technologies
- Python 3.10+
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-Learn
- Jupyter Notebook (optional)

## 5. Methodology
1. Load and select the required Titanic columns.
2. Remove rows with missing values in the selected fields and encode sex.
3. Define X as `pclass`, `sex`, `age`, `fare`, and y as `survived`.
4. Split the data into training and test sets using an 80:20 split, `random_state=42`, and stratification.
5. Calculate the majority-class baseline accuracy.
6. Train `DecisionTreeClassifier(max_depth=4, random_state=42)` using the training set only.
7. Predict on the unseen test set and calculate accuracy, confusion matrix and probability MSE.
8. Test tree depths 1 to 12 and compare training and test accuracy.
9. Review feature importance and record a limitation.

## 6. Evaluation
Run `python main.py`. The program writes the actual baseline accuracy, model accuracy, confusion matrix, feature importances, depth comparison and a dynamically generated result summary to `outputs/project_results.md`.

### Confusion matrix cells
- True Negative: a non-survivor correctly predicted as a non-survivor.
- False Positive: a non-survivor incorrectly predicted as a survivor.
- False Negative: a survivor incorrectly predicted as a non-survivor.
- True Positive: a survivor correctly predicted as a survivor.

## 7. Overfitting
A shallow decision tree may miss useful patterns (underfitting). A very deep tree may learn noise or details specific to the training data. Comparing training accuracy with test accuracy for depths 1 through 12 helps show this trade-off.

## 8. Limitation
The model uses only four features and drops rows with missing values. The dataset is a relatively small historical teaching example. Model results should not be treated as universal conclusions about survival. Feature importance is not evidence of causation.

## 9. Conclusion
The project demonstrates the core supervised learning workflow: preparing data, splitting it, establishing a baseline, fitting a classifier, evaluating unseen data, and checking overfitting.
