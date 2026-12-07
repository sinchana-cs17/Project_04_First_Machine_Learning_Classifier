# Project 04 — First Machine Learning Classifier

A complete beginner-friendly Scikit-Learn project based on the supplied InternCircle Project 04 guide. It trains a Decision Tree classifier to predict Titanic passenger survival from passenger class, sex, age and fare.

## Requirements covered
- Select target and input features.
- Clean missing values and encode sex as 0/1.
- Split data using `test_size=0.2`, `random_state=42`, and `stratify=y`.
- Compare the Decision Tree with a majority-class baseline.
- Train `DecisionTreeClassifier(max_depth=4, random_state=42)` on training data only.
- Evaluate with test accuracy and a confusion matrix.
- Calculate probability mean squared error (MSE).
- Test depths 1 through 12 and plot train/test accuracy to discuss overfitting.
- Report feature importances and model limitations.

## Project structure
```text
Project_04_First_Machine_Learning_Classifier/
├── main.py
├── Project_04_Titanic_Classifier.ipynb
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── data/
│   └── README.txt
└── outputs/
    └── README.txt
```

The cleaned dataset is downloaded from `sns.load_dataset("titanic")` on the first successful run and saved to `data/titanic_selected.csv`. The dataset is not bundled because this environment could not retrieve the source data; an internet connection is needed for the first run. Later runs use the local CSV cache.

## Run in VS Code on Windows
1. Extract the ZIP file.
2. Open the extracted folder in VS Code.
3. Open Terminal and run:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

For PowerShell if activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

To refresh the cached Seaborn dataset:

```bash
python main.py --refresh
```

## Run in Jupyter Notebook
```bash
jupyter notebook
```
Open `Project_04_Titanic_Classifier.ipynb` and run the cells from top to bottom.

## Output files
The program creates these files in `outputs/`:
- `01_confusion_matrix.png`
- `02_depth_vs_accuracy.png`
- `03_feature_importance.png`
- `confusion_matrix.csv`
- `tree_depth_results.csv`
- `feature_importances.csv`
- `metrics.json`
- `project_results.md`

## Use your own Titanic-like CSV (optional)
The CSV must contain these columns: `survived`, `pclass`, `sex`, `age`, `fare`. The sex values should be `female` and `male`; survived should be 0 or 1.

```bash
python main.py --input path/to/titanic.csv
```

## Important notes
- Target: `survived` (0 = did not survive, 1 = survived).
- Features: `pclass`, `sex`, `age`, `fare`.
- Sex encoding: female = 1, male = 0.
- The baseline always predicts the most common class in the test set, as described in the learner guide.
- The reported MSE is computed from predicted survival probabilities (`predict_proba`) and the true binary labels. For classification, accuracy and confusion matrix remain the primary guide-required measures.
- Do not evaluate only on training data. All reported model metrics are calculated on the held-out test set.
- Results depend on the actual Seaborn dataset and package versions; do not copy expected values from another run.
