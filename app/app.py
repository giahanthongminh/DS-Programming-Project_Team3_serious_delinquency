"""
Streamlit app: Credit risk checker (bonus part of the project).

A loan officer enters a borrower's details and the app shows:
  - the probability of serious delinquency (90+ days late) within 2 years
  - a risk grade, a risk bar and a suggested decision
  - a short summary in plain English
  - which details raise or lower this borrower's risk (SHAP values)
  - a "what if" chart: how the risk changes when one detail changes
It can also score a whole CSV file of borrowers.

The app uses the same functions as the command-line pilot (scripts/predict.py),
so both always give the same answer. Colours and fonts are set in
.streamlit/config.toml.

Needs scripts/rq3_models.py to be run first (it saves the model).
Run with:  streamlit run app/app.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
import predict  # noqa: E402  (our own scripts/predict.py)

FIGURE_DIR = PROJECT_DIR / "report" / "figures"
TABLE_DIR = PROJECT_DIR / "report" / "tables"
AVERAGE_RATE = 0.067  # delinquency rate in the whole training data

# Colours (the same green as in .streamlit/config.toml)
GREEN = "#0b7a4b"
RAISES_COLOUR = "#c2410c"   # orange-red: raises the risk
LOWERS_COLOUR = "#0b7a4b"   # green: lowers the risk
GREY = "#666666"
GRADE_COLOURS = {"Low": "green", "Medium": "orange", "High": "red"}
GRADE_ICONS = {
    "Low": ":material/check_circle:",
    "Medium": ":material/info:",
    "High": ":material/warning:",
}

# Three example borrowers for the buttons (handy for a live demo).
# The keys are the keys of the input boxes.
EXAMPLES = {
    "Safe": {
        "utilization": 0.05, "age": 62, "late_30_59": 0, "late_60_89": 0, "late_90": 0,
        "debt_ratio": 0.20, "income_unknown": False, "income": 7500,
        "open_lines": 9, "real_estate": 1, "dependents": 0,
    },
    "Some risk": {
        "utilization": 0.70, "age": 38, "late_30_59": 1, "late_60_89": 0, "late_90": 0,
        "debt_ratio": 0.35, "income_unknown": False, "income": 5000,
        "open_lines": 8, "real_estate": 1, "dependents": 1,
    },
    "Risky": {
        "utilization": 0.95, "age": 29, "late_30_59": 2, "late_60_89": 1, "late_90": 1,
        "debt_ratio": 0.60, "income_unknown": False, "income": 2500,
        "open_lines": 4, "real_estate": 0, "dependents": 2,
    },
}
EXAMPLE_ICONS = {
    "Safe": ":material/verified_user:",
    "Some risk": ":material/info:",
    "Risky": ":material/warning:",
}

# For the "what if" tab: the range we try for each detail
WHAT_IF_RANGES = {
    "credit_utilization": (0, 1.5),
    "age": (18, 90),
    "late_30_59_days": (0, 10),
    "late_60_89_days": (0, 10),
    "late_90_days": (0, 10),
    "debt_ratio": (0, 2),
    "monthly_income": (0, 20000),
    "open_credit_lines": (0, 30),
    "real_estate_loans": (0, 10),
    "dependents": (0, 8),
}


st.set_page_config(page_title="Credit risk checker", page_icon=":material/credit_score:",
                   layout="wide")


@st.cache_resource
def get_model():
    """Load the saved model once and share it between all users of the app."""
    return predict.load_model()


def load_example(name):
    """Button callback: fill all input boxes with one example borrower."""
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value


# ---------------------------------------------------------------------------
# Header banner
# ---------------------------------------------------------------------------
def show_header(saved):
    with st.container(border=True):
        st.title("Credit risk checker", icon=":material/credit_score:")
        st.markdown(
            f":green-badge[:material/model_training: {saved['model_name']}] "
            f":green-badge[Test ROC-AUC {saved['test_roc_auc']:.3f}] "
            ":green-badge[Trained on 119,512 borrowers] "
            ":gray-badge[DATA2010 Team 3]")
        st.caption("Estimates the chance that a borrower becomes 90+ days late on a payment "
                   "within the next two years. A pilot to support loan officers, "
                   "not to replace them.")


# ---------------------------------------------------------------------------
# Left panel: the borrower's details
# ---------------------------------------------------------------------------
def borrower_inputs():
    """Input boxes for one borrower. Returns the borrower as a dictionary."""
    st.subheader("Borrower details", icon=":material/person:")

    st.caption("Try an example borrower:")
    with st.container(horizontal=True):
        for name in EXAMPLES:
            st.button(name, icon=EXAMPLE_ICONS[name], key=f"example_{name}",
                      on_click=load_example, args=(name,))

    with st.container(border=True):
        st.markdown("**:material/credit_card: Credit and payments**")
        utilization = st.number_input(
            "Credit utilization", min_value=0.0, max_value=10.0, step=0.05,
            key="utilization",
            help="Credit card balance divided by credit limit. 1 = using the full limit.")
        age = st.number_input("Age", min_value=18, max_value=110, key="age")
        col1, col2, col3 = st.columns(3)
        late_30_59 = col1.number_input("30-59 days late", min_value=0, max_value=50,
                                       key="late_30_59",
                                       help="Times 30-59 days late in the last 2 years")
        late_60_89 = col2.number_input("60-89 days late", min_value=0, max_value=50,
                                       key="late_60_89",
                                       help="Times 60-89 days late in the last 2 years")
        late_90 = col3.number_input("90+ days late", min_value=0, max_value=50,
                                    key="late_90", help="Times 90 or more days late")

    with st.container(border=True):
        st.markdown("**:material/account_balance_wallet: Finances and family**")
        debt_ratio = st.number_input(
            "Debt ratio", min_value=0.0, step=0.05, key="debt_ratio",
            help="Monthly debt payments divided by monthly income.")
        income_unknown = st.checkbox("Monthly income unknown", key="income_unknown")
        income = st.number_input("Monthly income ($)", min_value=0, step=500,
                                 key="income", disabled=income_unknown)
        col1, col2, col3 = st.columns(3)
        open_lines = col1.number_input("Open credit lines", min_value=0, max_value=100,
                                       key="open_lines")
        real_estate = col2.number_input("Real estate loans", min_value=0, max_value=50,
                                        key="real_estate")
        dependents = col3.number_input("Dependents", min_value=0, max_value=20,
                                       key="dependents")

    if income_unknown:
        income = np.nan
    return {
        "credit_utilization": utilization,
        "age": age,
        "late_30_59_days": late_30_59,
        "late_60_89_days": late_60_89,
        "late_90_days": late_90,
        "debt_ratio": debt_ratio,
        "monthly_income": income,
        "income_missing": int(income_unknown),
        "open_credit_lines": open_lines,
        "real_estate_loans": real_estate,
        "dependents": dependents,
    }


# ---------------------------------------------------------------------------
# Right panel: the result
# ---------------------------------------------------------------------------
def plot_risk_bar(probability, threshold):
    """A bar from 0% to 60% split into Low / Medium / High, with a marker for this borrower."""
    top = 60
    low_limit = predict.LOW_RISK_LIMIT * 100
    high_limit = threshold * 100
    value = probability * 100

    fig, ax = plt.subplots(figsize=(7, 1.3))
    ax.barh(0, low_limit, color="#d8efe2", height=0.5)
    ax.barh(0, high_limit - low_limit, left=low_limit, color="#fbe7c6", height=0.5)
    ax.barh(0, top - high_limit, left=high_limit, color="#f8d4cf", height=0.5)
    # Zone names, so the meaning does not depend on colour only
    ax.text(low_limit / 2, 0, "Low", ha="center", va="center", fontsize=9, color="#1a1a1a")
    ax.text((low_limit + high_limit) / 2, 0, "Medium", ha="center", va="center",
            fontsize=9, color="#1a1a1a")
    ax.text((high_limit + top) / 2, 0, "High", ha="center", va="center",
            fontsize=9, color="#1a1a1a")

    # The borrower's position (values above 60% are drawn at the end of the bar)
    shown = min(value, top)
    ax.plot(shown, 0.42, marker="v", markersize=13, color="#1a1a1a")
    ax.text(shown, 0.62, f"{value:.1f}%", ha="center", va="bottom", fontsize=10,
            fontweight="bold", color="#1a1a1a")

    ax.set_xlim(0, top)
    ax.set_ylim(-0.4, 1.0)
    ax.set_xticks([0, low_limit, high_limit, 40, top])
    ax.set_xticklabels(["0%", f"{low_limit:.0f}%", f"{high_limit:.0f}%", "40%", "60%+"])
    ax.set_yticks([])
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=GREY, length=0)
    fig.tight_layout()
    return fig


def plot_reasons(reasons):
    """Bar chart of the SHAP values: which details raise or lower the risk."""
    reasons = reasons.iloc[::-1]  # biggest effect at the top of the chart
    colours = [RAISES_COLOUR if s > 0 else LOWERS_COLOUR for s in reasons["shap"]]
    labels = [f"{f} = {v:g}" for f, v in zip(reasons["feature"], reasons["value"])]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, reasons["shap"], color=colours, height=0.6)
    ax.axvline(0, color=GREY, linewidth=1)
    ax.set_xlabel("<- lowers the risk  |  raises the risk ->   (SHAP value, log-odds)",
                  color=GREY)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=GREY, length=0)
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def summary_sentence(probability, reasons):
    """One sentence in plain English that explains the result."""
    times = probability / AVERAGE_RATE
    if times >= 1.2:
        compare = f"about **{times:.1f} times as likely** as the average borrower"
        main = reasons[reasons["shap"] > 0]
        because = "mainly because of"
    elif times <= 0.8:
        compare = f"**{(1 - times) * 100:.0f}% less likely** than the average borrower"
        main = reasons[reasons["shap"] < 0]
        because = "mainly thanks to"
    else:
        compare = "about **as likely** as the average borrower"
        main = reasons
        because = "and the detail that matters most is"

    sentence = (f"This borrower is {compare} to become seriously late "
                f"({probability * 100:.1f}% vs {AVERAGE_RATE * 100:.1f}%)")
    if len(main) > 0:
        top = main.iloc[0]
        sentence += f", {because} **{top['feature'].lower()}** ({top['value']:g})"
    return sentence + "."


def show_result(borrower, saved):
    """The right panel: probability, grade, risk bar, summary and reasons."""
    st.subheader("Result", icon=":material/analytics:")

    problems = predict.check_borrower(borrower)
    if problems:
        st.warning("\n".join("- " + p for p in problems), title="Please check the inputs")
        return

    borrower_df = pd.DataFrame([borrower])
    result = predict.predict(borrower_df, saved).iloc[0]
    probability = result["probability"]
    grade = result["risk_grade"]
    reasons = predict.borrower_shap(borrower_df, saved)

    col1, col2 = st.columns(2)
    col1.metric("Probability of serious delinquency", f"{probability * 100:.1f}%",
                delta=f"{(probability - AVERAGE_RATE) * 100:+.1f} points vs average",
                delta_color="inverse", border=True,
                help="Chance of being 90+ days late within the next 2 years. "
                     "The average borrower is 6.7%.")
    with col2.container(border=True, height="stretch"):
        st.caption("Risk grade")
        st.badge(f"{grade} risk", icon=GRADE_ICONS[grade], color=GRADE_COLOURS[grade])
        st.markdown(f"Suggested decision: **{result['decision']}**")

    st.pyplot(plot_risk_bar(probability, saved["threshold"]),
              alt=f"Risk bar: this borrower is at {probability * 100:.1f}%, "
                  f"in the {grade} zone")
    st.caption(f"Low = under {predict.LOW_RISK_LIMIT * 100:.0f}%, "
               f"High = {saved['threshold'] * 100:.0f}% or more (the model threshold), "
               "Medium = in between.")

    sentence = summary_sentence(probability, reasons)
    if grade == "Low":
        st.success(sentence, icon=":material/check_circle:", title="In plain English")
    elif grade == "Medium":
        st.warning(sentence, icon=":material/info:", title="In plain English")
    else:
        st.error(sentence, icon=":material/warning:", title="In plain English")

    st.markdown("**Why this result?**")
    st.pyplot(plot_reasons(reasons),
              alt="Bar chart of how much each detail raises or lowers this borrower's risk")
    st.caption("Orange bars raise the risk, green bars lower it. "
               "Longer bars matter more.")


# ---------------------------------------------------------------------------
# The other tabs
# ---------------------------------------------------------------------------
def show_what_if_tab(borrower, saved):
    """How the risk changes when one detail changes."""
    st.subheader("What if one detail were different?", icon=":material/tune:")
    st.write("Uses the borrower from the **Check a borrower** tab. Pick one detail to see "
             "how the risk would change if only that detail were different.")
    options = list(WHAT_IF_RANGES.keys())
    feature = st.selectbox("Detail to change", options, key="what_if_feature",
                           format_func=lambda f: predict.NICE_NAMES[f])

    low, high = WHAT_IF_RANGES[feature]
    values = np.linspace(low, high, 61)
    # 61 copies of the same borrower, with only the chosen detail changed
    rows = pd.DataFrame([borrower] * len(values))
    rows[feature] = values
    if feature == "monthly_income":
        rows["income_missing"] = 0
    probs = predict.predict(rows, saved)["probability"] * 100

    name = predict.NICE_NAMES[feature]
    chart_data = pd.DataFrame({name: values, "Probability (%)": probs.values})
    st.line_chart(chart_data, x=name, y="Probability (%)", color=GREEN,
                  alt=f"Line chart of delinquency probability as {name} changes")

    current = borrower[feature]
    if not pd.isna(current):
        st.caption(f"This borrower's current value: {current:g}. "
                   f"A probability of {saved['threshold'] * 100:.0f}% or more counts as "
                   "High risk.")


def show_csv_tab(saved):
    """Score a whole CSV file of borrowers."""
    st.subheader("Score many borrowers at once", icon=":material/table_chart:")
    st.write("Upload a CSV file with one borrower per row. Our short column names and the "
             "original Kaggle column names both work (for example `data/raw/cs-test.csv`).")
    uploaded = st.file_uploader("CSV file", type="csv", key="csv_file")
    if uploaded is None:
        return

    try:
        df = predict.prepare_csv(pd.read_csv(uploaded), saved["features"])
    except ValueError as error:
        st.error(str(error), title="This file cannot be used")
        return

    result = predict.predict(df, saved)
    counts = result["risk_grade"].value_counts()
    cols = st.columns(3)
    for col, grade in zip(cols, ["Low", "Medium", "High"]):
        n = counts.get(grade, 0)
        col.metric(f"{grade} risk", f"{n:,}", border=True, icon=GRADE_ICONS[grade],
                   help=f"{n / len(result) * 100:.1f}% of the borrowers in the file")

    st.dataframe(result, hide_index=True,
                 alt="Table of the uploaded borrowers with their probability, risk grade and decision",
                 column_config={"probability": st.column_config.NumberColumn(
                     "probability", format="percent")})
    st.download_button("Download results", result.to_csv(index=False),
                       file_name="predictions.csv", mime="text/csv",
                       icon=":material/download:", type="primary")


def show_about_tab(saved):
    """How good the model is, and its limits."""
    st.subheader("About the model", icon=":material/info:")
    st.write(f"The app uses a **{saved['model_name'].lower()}** model trained on 119,512 "
             "borrowers from the Kaggle *Give Me Some Credit* data and tested on "
             f"29,878 other borrowers (test ROC-AUC **{saved['test_roc_auc']:.3f}**).")

    results_file = TABLE_DIR / "rq3_test_results.csv"
    if results_file.exists():
        results = pd.read_csv(results_file)
        st.dataframe(results[["model", "test_roc_auc", "test_pr_auc", "precision",
                              "recall", "f1"]].round(3), hide_index=True,
                     alt=f"{saved['model_name']} has the best test scores of the three models")

    figures = [
        ("rq3_roc_pr_curves.png", "ROC and precision-recall curves on the test set"),
        ("rq3_calibration.png", "Predicted probabilities match the real rates"),
        ("rq3_shap_importance.png", "Which details matter most overall"),
    ]
    col1, col2 = st.columns(2)
    for i, (file, caption) in enumerate(figures):
        if (FIGURE_DIR / file).exists():
            column = col1 if i % 2 == 0 else col2
            column.image(str(FIGURE_DIR / file), caption=caption, alt=caption)

    st.subheader("Limits of this pilot", icon=":material/report:")
    st.markdown(
        "- Kaggle does not say which lender, country or years the data comes from, "
        "so the model may not fit other lenders or today's borrowers.\n"
        "- At the 20% threshold the model catches about 54% of delinquent borrowers, "
        "and about 61% of the borrowers it flags are false alarms.\n"
        "- Age is used by the model, but in many countries age is a protected "
        "characteristic in lending, so a real lender would need a legal review.\n"
        "- The app supports a loan officer's decision. It does not replace it.")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
if not predict.MODEL_FILE.exists():
    st.title("Credit risk checker", icon=":material/credit_score:")
    st.error("Run `python scripts/rq3_models.py` first, then reload this page.",
             title="No saved model found")
    st.stop()

# Start with the "Some risk" example borrower the first time the page opens
if "utilization" not in st.session_state:
    load_example("Some risk")

saved = get_model()
show_header(saved)

check_tab, what_if_tab, csv_tab, about_tab = st.tabs([
    ":material/person_search: Check a borrower",
    ":material/tune: What if",
    ":material/table_chart: Many borrowers (CSV)",
    ":material/info: About the model",
])
with check_tab:
    left, right = st.columns([2, 3], gap="large")
    with left:
        borrower = borrower_inputs()
    with right:
        show_result(borrower, saved)
with what_if_tab:
    show_what_if_tab(borrower, saved)
with csv_tab:
    show_csv_tab(saved)
with about_tab:
    show_about_tab(saved)
