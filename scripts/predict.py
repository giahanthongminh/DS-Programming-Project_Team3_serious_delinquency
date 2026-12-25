"""
Step 4 - Prediction pilot.

Uses the model saved by scripts/rq3_models.py to estimate the probability that
a borrower becomes seriously delinquent (90+ days late) within two years.

Two ways to use it:

1. One borrower, typed on the command line:
     python scripts/predict.py --utilization 0.8 --age 35 --late-30-59 2 \
         --late-60-89 0 --late-90 0 --debt-ratio 0.4 --income 4000 \
         --open-lines 6 --real-estate 1 --dependents 2
   --income can be left out if it is unknown.

2. Many borrowers from a CSV file:
     python scripts/predict.py --csv data/raw/cs-test.csv
   The CSV can use our short column names or the original Kaggle names.
   The results are saved to data/processed/predictions.csv
   (or to the file given with --output).

Needs scripts/rq3_models.py to be run first.
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = PROJECT_DIR / "models" / "credit_model.joblib"
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "processed" / "predictions.csv"

# Same names as in scripts/preprocess.py, so the original Kaggle CSV also works
KAGGLE_NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "credit_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59_days",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90_days",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89_days",
    "NumberOfDependents": "dependents",
}
LATE_COLUMNS = ["late_30_59_days", "late_60_89_days", "late_90_days"]

# Easy-to-read names for the reasons we print
NICE_NAMES = {
    "credit_utilization": "Credit utilization",
    "age": "Age",
    "late_30_59_days": "Times 30-59 days late",
    "late_60_89_days": "Times 60-89 days late",
    "late_90_days": "Times 90+ days late",
    "debt_ratio": "Debt ratio",
    "monthly_income": "Monthly income",
    "income_missing": "Income not given",
    "open_credit_lines": "Open credit lines",
    "real_estate_loans": "Real estate loans",
    "dependents": "Dependents",
}

# Below this probability we call the borrower "Low risk".
# 0.05 is a bit under the average delinquency rate of 6.7%.
LOW_RISK_LIMIT = 0.05


def load_model():
    """Load the saved model, or stop with a clear message if it is missing."""
    if not MODEL_FILE.exists():
        print("No saved model found. Run  python scripts/rq3_models.py  first.")
        sys.exit(1)
    return joblib.load(MODEL_FILE)


def check_borrower(borrower):
    """Check the values for one borrower. Returns a list of problems (empty = OK)."""
    problems = []
    if borrower["age"] < 18 or borrower["age"] > 110:
        problems.append("Age must be between 18 and 110.")
    if borrower["credit_utilization"] < 0 or borrower["credit_utilization"] > 10:
        problems.append("Credit utilization must be between 0 and 10 "
                        "(1 = using the full credit limit).")
    for col in LATE_COLUMNS:
        if borrower[col] < 0 or borrower[col] > 50:
            problems.append(f"{NICE_NAMES[col]} must be between 0 and 50.")
    if borrower["debt_ratio"] < 0:
        problems.append("Debt ratio cannot be negative.")
    income = borrower["monthly_income"]
    if income is not None and not np.isnan(income) and income < 0:
        problems.append("Monthly income cannot be negative.")
    for col in ["open_credit_lines", "real_estate_loans", "dependents"]:
        if borrower[col] < 0:
            problems.append(f"{NICE_NAMES[col]} cannot be negative.")
    return problems


def check_csv_values(df, columns):
    """Check the values in a CSV. Raises ValueError with a clear message if one is wrong."""
    if len(df) == 0:
        raise ValueError("The CSV has no borrowers in it.")

    for col in columns:
        # Text turns into NaN here. Empty cells are allowed (the model fills them in).
        numbers = pd.to_numeric(df[col], errors="coerce")
        is_text = numbers.isna() & df[col].notna()
        if is_text.any() or np.isinf(numbers).any():
            raise ValueError(f"The column {col} must contain only normal numbers "
                             "(for example 5000, not 5,000).")
        if (numbers < 0).any():
            raise ValueError(f"The column {col} cannot have negative values.")

    if ((df["age"] < 18) | (df["age"] > 110)).any():
        raise ValueError("Age must be between 18 and 110 for every borrower.")


def prepare_csv(df, features):
    """Get a CSV of borrowers ready for the model.

    Uses the same cleaning rules as scripts/preprocess.py: the codes 96/98 and
    credit utilization above 10 become missing, and income_missing is added.
    Missing values are then filled in by the model pipeline itself.
    """
    df = df.rename(columns=KAGGLE_NAMES)
    df = df.drop(columns=["Unnamed: 0", "SeriousDlqin2yrs"], errors="ignore")

    needed = [col for col in features if col != "income_missing"]
    missing_columns = [col for col in needed if col not in df.columns]
    if missing_columns:
        raise ValueError("The CSV is missing these columns: " + ", ".join(missing_columns))
    check_csv_values(df, needed)

    df = df.copy()
    for col in LATE_COLUMNS:
        df.loc[df[col].isin([96, 98]), col] = np.nan
    df.loc[df["credit_utilization"] > 10, "credit_utilization"] = np.nan
    df["income_missing"] = df["monthly_income"].isna().astype(int)
    return df


def risk_grade(probability, threshold):
    """Turn a probability into a simple grade."""
    if probability >= threshold:
        return "High"
    if probability >= LOW_RISK_LIMIT:
        return "Medium"
    return "Low"


def predict(df, saved):
    """Add the probability, risk grade and decision to a table of borrowers."""
    model = saved["model"]
    threshold = saved["threshold"]
    result = df.copy()
    result["probability"] = model.predict_proba(df[saved["features"]])[:, 1]
    result["risk_grade"] = [risk_grade(p, threshold) for p in result["probability"]]
    result["decision"] = np.where(result["probability"] >= threshold,
                                  "Review carefully", "Standard process")
    return result


def borrower_shap(borrower_df, saved):
    """SHAP value of every feature for one borrower, biggest effect first.

    A positive SHAP value pushes this borrower's risk up, a negative one pushes
    it down (compared with an average borrower).
    """
    model = saved["model"]
    features = saved["features"]
    X = borrower_df[features]
    X_filled = pd.DataFrame(model.named_steps["impute"].transform(X), columns=features)
    explainer = shap.TreeExplainer(model.named_steps["model"])
    values = explainer.shap_values(X_filled)
    if np.ndim(values) == 3:
        values = values[:, :, 1]

    table = pd.DataFrame({
        "feature": [NICE_NAMES[f] for f in features],
        "value": X.iloc[0].values,
        "shap": values[0],
    })
    table["size"] = table["shap"].abs()
    return table.sort_values("size", ascending=False).drop(columns="size")


def top_reasons(borrower_df, saved, how_many=3):
    """The features that push this borrower's risk up or down the most, in words."""
    table = borrower_shap(borrower_df, saved).head(how_many)
    reasons = []
    for _, row in table.iterrows():
        direction = "raises" if row["shap"] > 0 else "lowers"
        reasons.append(f"{row['feature']} = {row['value']:g} {direction} the risk")
    return reasons


def predict_one(args, saved):
    """Predict for one borrower typed on the command line."""
    income = np.nan if args.income is None else args.income
    borrower = {
        "credit_utilization": args.utilization,
        "age": args.age,
        "late_30_59_days": args.late_30_59,
        "late_60_89_days": args.late_60_89,
        "late_90_days": args.late_90,
        "debt_ratio": args.debt_ratio,
        "monthly_income": income,
        "income_missing": int(np.isnan(income)),
        "open_credit_lines": args.open_lines,
        "real_estate_loans": args.real_estate,
        "dependents": args.dependents,
    }
    problems = check_borrower(borrower)
    if problems:
        print("Please fix these inputs:")
        for problem in problems:
            print("  -", problem)
        sys.exit(1)

    borrower_df = pd.DataFrame([borrower])
    result = predict(borrower_df, saved).iloc[0]

    print(f"\nModel: {saved['model_name']} (test ROC-AUC {saved['test_roc_auc']:.3f})")
    print(f"Probability of serious delinquency within 2 years: {result['probability'] * 100:.1f}%")
    print(f"Risk grade: {result['risk_grade']}   "
          f"(High = {saved['threshold'] * 100:.0f}% or more, "
          f"Low = under {LOW_RISK_LIMIT * 100:.0f}%)")
    print(f"Suggested decision: {result['decision']}")
    print("\nMain reasons:")
    for reason in top_reasons(borrower_df, saved):
        print("  -", reason)
    print("\nThis is a pilot. It supports a loan officer's decision and does not replace it.")


def predict_csv(args, saved):
    """Predict for every borrower in a CSV file and save the results."""
    try:
        df = prepare_csv(pd.read_csv(args.csv), saved["features"])
    except ValueError as error:
        print(error)
        sys.exit(1)
    result = predict(df, saved)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)

    print(f"Predicted {len(result):,} borrowers with the {saved['model_name'].lower()} model.")
    print("Risk grades:")
    counts = result["risk_grade"].value_counts()
    for grade in ["Low", "Medium", "High"]:
        n = counts.get(grade, 0)
        print(f"  {grade:6s} {n:7,d} ({n / len(result) * 100:.1f}%)")
    print("Saved to", output)


def main():
    parser = argparse.ArgumentParser(description="Predict serious delinquency risk.")
    parser.add_argument("--csv", help="CSV file with many borrowers")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help="where to save the CSV results")
    parser.add_argument("--utilization", type=float, help="credit card balance / credit limit")
    parser.add_argument("--age", type=float, help="age in years")
    parser.add_argument("--late-30-59", type=float, help="times 30-59 days late")
    parser.add_argument("--late-60-89", type=float, help="times 60-89 days late")
    parser.add_argument("--late-90", type=float, help="times 90+ days late")
    parser.add_argument("--debt-ratio", type=float, help="monthly debt payments / monthly income")
    parser.add_argument("--income", type=float, default=None, help="monthly income (optional)")
    parser.add_argument("--open-lines", type=float, help="number of open loans and credit lines")
    parser.add_argument("--real-estate", type=float, help="number of real estate loans")
    parser.add_argument("--dependents", type=float, default=0, help="number of dependents")
    args = parser.parse_args()

    saved = load_model()

    if args.csv:
        predict_csv(args, saved)
        return

    required = {
        "--utilization": args.utilization,
        "--age": args.age,
        "--late-30-59": args.late_30_59,
        "--late-60-89": args.late_60_89,
        "--late-90": args.late_90,
        "--debt-ratio": args.debt_ratio,
        "--open-lines": args.open_lines,
        "--real-estate": args.real_estate,
    }
    not_given = [name for name, value in required.items() if value is None]
    if not_given:
        parser.error("these values are needed: " + ", ".join(not_given)
                     + "  (or use --csv for a file)")
    predict_one(args, saved)


if __name__ == "__main__":
    main()
