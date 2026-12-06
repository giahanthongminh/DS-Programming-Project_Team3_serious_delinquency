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
  4. Chooses a decision threshold on the training data (best F1)
  5. Tests all three models once on the test set: ROC-AUC, PR-AUC,
     Brier score, precision and recall, calibration
  6. Saves the final model to models/credit_model.joblib for the pilot and app

Missing values are filled in INSIDE each model pipeline (median of the training
fold), so no information from the validation or test data leaks into training.

Needs scripts/preprocess.py to be run first.
Run with:  python scripts/rq3_models.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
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


def choose_threshold(y_true, prob):
    """Pick the probability cut-off that gives the best F1 score.

    The default cut-off of 0.5 is bad here: only 6.7% of borrowers are
    delinquent, so the model would flag almost nobody. We try every cut-off
    from 0.01 to 0.99 and keep the one with the best balance of precision and
    recall (F1). We do this on the out-of-fold training predictions, NOT on the
    test set, so the test set stays untouched.
    """
    best_threshold = 0.5
    best_f1 = 0
    for threshold in np.arange(0.01, 1.00, 0.01):
        flagged = prob >= threshold
        f1 = f1_score(y_true, flagged)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return round(best_threshold, 2), best_f1


def evaluate_on_test(models, X_train, y_train, X_test, y_test, threshold):
    """Train each model on the whole training set and score it on the test set."""
    rows = []
    test_predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        test_predictions[name] = prob
        flagged = prob >= threshold
        rows.append({
            "model": name,
            "test_roc_auc": roc_auc_score(y_test, prob),
            "test_pr_auc": average_precision_score(y_test, prob),
            # Brier score = mean squared error of the probabilities (lower is better)
            "brier_score": brier_score_loss(y_test, prob),
            "threshold": threshold,
            "precision": precision_score(y_test, flagged),
            "recall": recall_score(y_test, flagged),
            "f1": f1_score(y_test, flagged),
            "flagged_percent": flagged.mean() * 100,
        })
    return pd.DataFrame(rows), test_predictions


def confusion_table(y_test, prob, threshold):
    """Confusion matrix of the final model as a small labelled table."""
    flagged = (prob >= threshold).astype(int)
    matrix = confusion_matrix(y_test, flagged)
    return pd.DataFrame(matrix,
                        index=["Actually not delinquent", "Actually delinquent"],
                        columns=["Predicted not delinquent", "Predicted delinquent"])


def plot_curves(y_test, test_predictions):
    """ROC curve and precision-recall curve of the three models on the test set."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    for name, prob in test_predictions.items():
        colour = MODEL_COLOURS[name]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        axes[0].plot(fpr, tpr, color=colour, linewidth=2, label=f"{name} (AUC {auc:.3f})")

        precision, recall, _ = precision_recall_curve(y_test, prob)
        pr_auc = average_precision_score(y_test, prob)
        axes[1].plot(recall, precision, color=colour, linewidth=2,
                     label=f"{name} (PR-AUC {pr_auc:.3f})")

    # A model that guesses at random
    axes[0].plot([0, 1], [0, 1], color=GREY_TEXT, linestyle="--", linewidth=1)
    axes[1].axhline(y_test.mean(), color=GREY_TEXT, linestyle="--", linewidth=1)

    axes[0].set_title("ROC curve", loc="left", fontsize=11, color=TEXT_COLOUR)
    axes[0].set_xlabel("False positive rate", color=GREY_TEXT)
    axes[0].set_ylabel("True positive rate (recall)", color=GREY_TEXT)
    axes[1].set_title("Precision-recall curve", loc="left", fontsize=11, color=TEXT_COLOUR)
    axes[1].set_xlabel("Recall", color=GREY_TEXT)
    axes[1].set_ylabel("Precision", color=GREY_TEXT)

    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        style_axes(ax)
        ax.grid(color=GRID_COLOUR)
        ax.legend(frameon=False, fontsize=9, loc="lower right" if ax is axes[0] else "upper right")

    fig.suptitle("RQ3: Model performance on the test set (dashed line = random guessing)",
                 x=0.01, ha="left", fontsize=12, color=TEXT_COLOUR)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rq3_roc_pr_curves.png", dpi=200)
    plt.close(fig)


def plot_calibration(y_test, test_predictions):
    """Do the predicted probabilities match the real delinquency rates?"""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, prob in test_predictions.items():
        # 10 groups with the same number of borrowers, from lowest to highest risk
        real_rate, predicted = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        ax.plot(predicted, real_rate, marker="o", markersize=5, linewidth=2,
                color=MODEL_COLOURS[name], label=name)
    ax.plot([0, 1], [0, 1], color=GREY_TEXT, linestyle="--", linewidth=1,
            label="Perfect calibration")
    ax.set_xlim(0, 0.4)
    ax.set_ylim(0, 0.4)
    ax.set_xlabel("Predicted probability (average in group)", color=GREY_TEXT)
    ax.set_ylabel("Real delinquency rate in group", color=GREY_TEXT)
    ax.set_title("RQ3: Calibration on the test set", loc="left", fontsize=11, color=TEXT_COLOUR)
    style_axes(ax)
    ax.grid(color=GRID_COLOUR)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rq3_calibration.png", dpi=200)
    plt.close(fig)


def style_axes(ax):
    """Simple, clean look for all our charts."""
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY_TEXT)
    ax.spines["left"].set_color(GREY_TEXT)
    ax.tick_params(colors=GREY_TEXT, length=0)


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

    threshold, train_f1 = choose_threshold(y_train, oof_predictions[best_name])
    print(f"Chosen threshold: {threshold:.2f} (F1 on training folds = {train_f1:.3f})")

    print("\nResults on the test set (models trained on the whole training set):")
    test_results, test_predictions = evaluate_on_test(
        models, X_train, y_train, X_test, y_test, threshold)
    print(test_results.round(4).to_string(index=False))

    final_model = models[best_name]
    confusion = confusion_table(y_test, test_predictions[best_name], threshold)
    print(f"\nConfusion matrix of the {best_name.lower()} model on the test set:")
    print(confusion.to_string())

    # Save everything the prediction pilot and the app need in one file
    saved = {
        "model": final_model,
        "model_name": best_name,
        "features": FEATURES,
        "threshold": threshold,
        "test_roc_auc": test_results.set_index("model").loc[best_name, "test_roc_auc"],
    }
    joblib.dump(saved, MODEL_DIR / "credit_model.joblib")
    print("\nSaved the final model to models/credit_model.joblib")

    cv_results.to_csv(TABLE_DIR / "rq3_cv_results.csv", index=False)
    test_results.to_csv(TABLE_DIR / "rq3_test_results.csv", index=False)
    confusion.to_csv(TABLE_DIR / "rq3_confusion_matrix.csv")
    plot_curves(y_test, test_predictions)
    plot_calibration(y_test, test_predictions)
    print("Saved figures and tables to report/")


if __name__ == "__main__":
    main()
