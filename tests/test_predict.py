"""
Tests for the prediction pilot (scripts/predict.py).

Run with:  python -m pytest tests
The model must exist first (python scripts/rq3_models.py).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import predict  # noqa: E402


def good_borrower():
    return {
        "credit_utilization": 0.3,
        "age": 45,
        "late_30_59_days": 0,
        "late_60_89_days": 0,
        "late_90_days": 0,
        "debt_ratio": 0.3,
        "monthly_income": 5000,
        "income_missing": 0,
        "open_credit_lines": 8,
        "real_estate_loans": 1,
        "dependents": 1,
    }


def test_good_borrower_has_no_problems():
    assert predict.check_borrower(good_borrower()) == []


def test_bad_inputs_are_caught():
    borrower = good_borrower()
    borrower["age"] = 5
    borrower["credit_utilization"] = -1
    borrower["late_90_days"] = 98
    assert len(predict.check_borrower(borrower)) == 3


def test_missing_income_is_allowed():
    borrower = good_borrower()
    borrower["monthly_income"] = np.nan
    borrower["income_missing"] = 1
    assert predict.check_borrower(borrower) == []


def test_risk_grades():
    assert predict.risk_grade(0.01, 0.2) == "Low"
    assert predict.risk_grade(0.10, 0.2) == "Medium"
    assert predict.risk_grade(0.20, 0.2) == "High"


def test_probabilities_are_between_0_and_1():
    saved = predict.load_model()
    df = pd.DataFrame([good_borrower()])
    result = predict.predict(df, saved)
    assert 0 <= result["probability"].iloc[0] <= 1


def test_more_late_payments_means_higher_risk():
    saved = predict.load_model()
    never_late = good_borrower()
    often_late = good_borrower()
    often_late["late_90_days"] = 3
    df = pd.DataFrame([never_late, often_late])
    probs = predict.predict(df, saved)["probability"]
    assert probs.iloc[1] > probs.iloc[0]


def test_kaggle_column_names_work():
    saved = predict.load_model()
    kaggle_row = {
        "Unnamed: 0": 1,
        "SeriousDlqin2yrs": np.nan,
        "RevolvingUtilizationOfUnsecuredLines": 0.5,
        "age": 40,
        "NumberOfTime30-59DaysPastDueNotWorse": 98,  # special code -> missing
        "DebtRatio": 0.3,
        "MonthlyIncome": np.nan,
        "NumberOfOpenCreditLinesAndLoans": 5,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 0,
    }
    df = predict.prepare_csv(pd.DataFrame([kaggle_row]), saved["features"])
    assert np.isnan(df["late_30_59_days"].iloc[0])
    assert df["income_missing"].iloc[0] == 1
    result = predict.predict(df, saved)
    assert 0 <= result["probability"].iloc[0] <= 1


def test_csv_with_bad_values_is_rejected():
    features = list(good_borrower())
    for col, bad_value in [("age", 12), ("age", "abc"), ("monthly_income", "5,000"),
                           ("monthly_income", -100), ("debt_ratio", np.inf)]:
        borrower = good_borrower()
        borrower[col] = bad_value
        with pytest.raises(ValueError):
            predict.prepare_csv(pd.DataFrame([borrower]), features)


def test_csv_without_borrowers_is_rejected():
    features = list(good_borrower())
    with pytest.raises(ValueError):
        predict.prepare_csv(pd.DataFrame(columns=features), features)
