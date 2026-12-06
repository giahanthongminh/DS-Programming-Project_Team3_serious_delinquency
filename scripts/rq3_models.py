"""
Step 3 - RQ3: How accurately can machine learning models predict serious
delinquency, and which model performs best?

What this script does:
  1. Splits the cleaned data into a training set (80%) and a test set (20%).
     The split is stratified, so both sets have the same delinquency rate.
  2. Compares three models with 5-fold cross-validation on the training set:
       - logistic regression (simple, easy to explain)
       - random forest
       - gradient boosting
  3. Picks the best model (highest cross-validated ROC-AUC)

Missing values are filled in INSIDE each model pipeline (median of the training
fold), so no information from the validation or test data leaks into training.

Needs scripts/preprocess.py to be run first.
Run with:  python scripts/rq3_models.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_DIR / "data" / "processed" / "cs_training_clean.csv"
FIGURE_DIR = PROJECT_DIR / "report" / "figures"
TABLE_DIR = PROJECT_DIR / "report" / "tables"
MODEL_DIR = PROJECT_DIR / "models"

# The columns the model uses (everything except the target)
FEATURES = [
    "credit_utilization",
    "age",
    "late_30_59_days",
    "late_60_89_days",
    "late_90_days",
    "debt_ratio",
    "monthly_income",
    "income_missing",
    "open_credit_lines",
    "real_estate_loans",
    "dependents",
]
TARGET = "delinquent"
RANDOM_STATE = 42

# One colour per model, always in this order
MODEL_COLOURS = {
    "Logistic regression": "#257de0",
    "Random forest": "#f47230",
    "Gradient boosting": "#00b894",
}
TEXT_COLOUR = "#191919"
GREY_TEXT = "#666666"
GRID_COLOUR = "#e5e5e5"


def make_models():
    """Build the three model pipelines.

    We do NOT use class weights. Reweighting the classes makes the predicted
    probabilities too high, and we want real probabilities for the pilot.
    Instead we deal with the small number of delinquent borrowers by choosing
    the decision threshold later.
    """
    logistic = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        # log(1 + x) because income and debt ratio are very skewed
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    forest = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                         n_jobs=-1, random_state=RANDOM_STATE)),
    ])
    boosting = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                 random_state=RANDOM_STATE)),
    ])
    return {
        "Logistic regression": logistic,
        "Random forest": forest,
        "Gradient boosting": boosting,
    }


def cross_validate_models(models, X_train, y_train):
    """5-fold cross-validation on the training set.

    Returns a table with the mean and standard deviation of ROC-AUC and PR-AUC,
    and the out-of-fold predicted probabilities of each model (every training
    row gets a prediction from a model that did not see it).
    """
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    oof_predictions = {}

    for name, model in models.items():
        print(f"  {name} ...")
        oof = np.zeros(len(X_train))
        fold_auc = []
        fold_pr_auc = []
        for train_index, valid_index in folds.split(X_train, y_train):
            model.fit(X_train.iloc[train_index], y_train.iloc[train_index])
            prob = model.predict_proba(X_train.iloc[valid_index])[:, 1]
            oof[valid_index] = prob
            fold_auc.append(roc_auc_score(y_train.iloc[valid_index], prob))
            fold_pr_auc.append(average_precision_score(y_train.iloc[valid_index], prob))

        oof_predictions[name] = oof
        rows.append({
            "model": name,
            "cv_roc_auc_mean": np.mean(fold_auc),
            "cv_roc_auc_sd": np.std(fold_auc),
            "cv_pr_auc_mean": np.mean(fold_pr_auc),
            "cv_pr_auc_sd": np.std(fold_pr_auc),
        })
    return pd.DataFrame(rows), oof_predictions


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_CSV)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Training set: {len(X_train):,} rows ({y_train.mean() * 100:.2f}% delinquent)")
    print(f"Test set:     {len(X_test):,} rows ({y_test.mean() * 100:.2f}% delinquent)")

    models = make_models()
    print("\nCross-validation on the training set:")
    cv_results, oof_predictions = cross_validate_models(models, X_train, y_train)
    print(cv_results.round(4).to_string(index=False))

    best_name = cv_results.sort_values("cv_roc_auc_mean", ascending=False)["model"].iloc[0]
    print(f"\nBest model by cross-validated ROC-AUC: {best_name}")

    cv_results.to_csv(TABLE_DIR / "rq3_cv_results.csv", index=False)


if __name__ == "__main__":
    main()
