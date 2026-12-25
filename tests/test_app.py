"""
Tests for the Streamlit app (app/app.py), using Streamlit's built-in AppTest.
AppTest runs the app without a browser, so these tests are quick.

Run with:  python -m pytest tests
The model must exist first (python scripts/rq3_models.py).
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app" / "app.py")


def start_app():
    # The first run loads the model and SHAP, which can take a few seconds
    return AppTest.from_file(APP_FILE, default_timeout=60).run()


def decision_text(at):
    """The 'Suggested decision' line on the first tab."""
    for markdown in at.markdown:
        if markdown.value.startswith("Suggested decision"):
            return markdown.value
    return ""


def test_app_opens_without_errors():
    at = start_app()
    assert not at.exception
    assert at.title[0].value == "Credit risk checker"
    # The default borrower gets a probability between 0% and 100%
    probability = float(at.metric[0].value.replace("%", ""))
    assert 0 <= probability <= 100


def test_default_borrower_is_medium_risk():
    # The page opens with the "Some risk" example borrower
    at = start_app()
    assert any("Medium risk" in m.value for m in at.markdown)
    assert "Standard process" in decision_text(at)


def test_risky_borrower_is_high_risk():
    at = start_app()
    at.number_input(key="late_90").set_value(3)
    at.number_input(key="utilization").set_value(0.9)
    at.run()
    assert not at.exception
    assert "Review carefully" in decision_text(at)


def test_unknown_income_works():
    at = start_app()
    at.checkbox(key="income_unknown").check().run()
    assert not at.exception
    assert at.number_input(key="income").disabled


def test_what_if_tab():
    at = start_app()
    at.selectbox(key="what_if_feature").select("age").run()
    assert not at.exception


def test_csv_upload_with_kaggle_columns():
    at = start_app()
    csv_text = (
        ",SeriousDlqin2yrs,RevolvingUtilizationOfUnsecuredLines,age,"
        "NumberOfTime30-59DaysPastDueNotWorse,DebtRatio,MonthlyIncome,"
        "NumberOfOpenCreditLinesAndLoans,NumberOfTimes90DaysLate,"
        "NumberRealEstateLoansOrLines,NumberOfTime60-89DaysPastDueNotWorse,NumberOfDependents\n"
        "1,,0.1,60,0,0.2,6000,8,0,1,0,0\n"
        "2,,0.95,30,3,0.5,,4,2,0,1,2\n"
    )
    at.file_uploader(key="csv_file").upload("borrowers.csv", csv_text.encode())
    at.run()
    assert not at.exception
    # The CSV tab comes before the About tab, so its table is the first one
    table = at.dataframe[0].value
    assert len(table) == 2
    assert "probability" in table.columns


def test_csv_with_missing_columns_shows_error():
    at = start_app()
    at.file_uploader(key="csv_file").upload("bad.csv", b"age,income\n40,5000\n")
    at.run()
    assert not at.exception
    assert at.error


def test_example_buttons_fill_the_form():
    at = start_app()
    at.button(key="example_Risky").click().run()
    assert not at.exception
    assert at.number_input(key="late_90").value == 1
    assert "Review carefully" in decision_text(at)

    at.button(key="example_Safe").click().run()
    assert not at.exception
    assert at.number_input(key="age").value == 62
    assert "Standard process" in decision_text(at)


def test_csv_with_text_value_shows_error():
    at = start_app()
    csv_text = (
        "credit_utilization,age,late_30_59_days,late_60_89_days,late_90_days,"
        "debt_ratio,monthly_income,open_credit_lines,real_estate_loans,dependents\n"
        "0.5,abc,0,0,0,0.3,5000,5,1,0\n"
    )
    at.file_uploader(key="csv_file").upload("bad.csv", csv_text.encode())
    at.run()
    assert not at.exception
    assert at.error
