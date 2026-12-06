"""
Step 2 - RQ2: Which financial and demographic characteristics are associated
with serious delinquency?

Variables we look at:
  financial:    credit utilization, debt ratio, monthly income,
                open credit lines, real estate loans
  demographic:  age, number of dependents

What this script does:
  1. Delinquency rate across 5 groups (quintiles) of each variable
  2. Compares delinquent vs not delinquent borrowers with the Mann-Whitney U test
     (the variables are very skewed, so we do not use a t-test),
     with the rank-biserial correlation as effect size
  3. Logistic regression with all variables together -> odds ratios
  4. Saves two figures and two tables for the report

Needs scripts/preprocess.py to be run first.
Run with:  python scripts/rq2_analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


PROJECT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_DIR / "data" / "processed" / "cs_training_clean.csv"
FIGURE_DIR = PROJECT_DIR / "report" / "figures"
TABLE_DIR = PROJECT_DIR / "report" / "tables"

VARIABLES = {
    "credit_utilization": "Credit utilization",
    "debt_ratio": "Debt ratio",
    "monthly_income": "Monthly income",
    "open_credit_lines": "Open credit lines",
    "real_estate_loans": "Real estate loans",
    "age": "Age",
    "dependents": "Dependents",
}
# These are small counts with many zeros, so we use groups 0, 1, 2, 3+ instead of quintiles
COUNT_VARIABLES = ["real_estate_loans", "dependents"]
# These are very skewed, so we take log(1 + x) before the logistic regression
SKEWED_VARIABLES = ["credit_utilization", "debt_ratio", "monthly_income"]

BAR_COLOUR = "#257de0"
TEXT_COLOUR = "#191919"
GREY_TEXT = "#666666"
GRID_COLOUR = "#e5e5e5"


def make_groups(df, col):
    """Split a variable into groups. Returns the group labels for each row."""
    if col in COUNT_VARIABLES:
        groups = df[col].clip(upper=3)
        labels = {0: "0", 1: "1", 2: "2", 3: "3+"}
        return groups.map(labels), ["0", "1", "2", "3+"]
    # Quintiles: 5 groups with about the same number of borrowers in each
    labels = ["Q1\nlowest", "Q2", "Q3", "Q4", "Q5\nhighest"]
    groups = pd.qcut(df[col], 5, labels=labels)
    return groups, labels


def rate_by_group(df):
    """Delinquency rate in each group of each variable."""
    rows = []
    for col, name in VARIABLES.items():
        groups, order = make_groups(df, col)
        for group in order:
            in_group = df[groups == group]
            rows.append({
                "variable": name,
                "group": group.replace("\n", " "),
                "borrowers": len(in_group),
                "min_value": in_group[col].min(),
                "max_value": in_group[col].max(),
                "rate_percent": in_group["delinquent"].mean() * 100,
            })
    return pd.DataFrame(rows)


def mann_whitney_tests(df):
    """Compare each variable between delinquent and non-delinquent borrowers."""
    rows = []
    for col, name in VARIABLES.items():
        data = df[[col, "delinquent"]].dropna()
        yes = data.loc[data["delinquent"] == 1, col]
        no = data.loc[data["delinquent"] == 0, col]
        u_stat, p_value = mannwhitneyu(yes, no, alternative="two-sided")
        # Rank-biserial correlation: from -1 to 1.
        # Positive = delinquent borrowers tend to have HIGHER values.
        r = 2 * u_stat / (len(yes) * len(no)) - 1
        rows.append({
            "variable": name,
            "n": len(data),
            "median_delinquent": yes.median(),
            "median_not_delinquent": no.median(),
            "U": u_stat,
            "p_value": p_value,
            "rank_biserial_r": r,
        })
    result = pd.DataFrame(rows)
    # Seven tests, so we correct the p-values with the Holm method
    result["p_value_holm"] = multipletests(result["p_value"], method="holm")[1]
    return result


def logistic_regression(df):
    """Logistic regression with all RQ2 variables together.

    Each variable is standardised (mean 0, standard deviation 1), so every odds
    ratio means: how the odds change when the variable goes up by one standard
    deviation, with the other variables held fixed.
    Borrowers with missing income or dependents are left out (complete cases).
    """
    cols = list(VARIABLES.keys())
    data = df[cols + ["delinquent"]].dropna().copy()

    for col in SKEWED_VARIABLES:
        data[col] = np.log1p(data[col])
    for col in cols:
        data[col] = (data[col] - data[col].mean()) / data[col].std()

    X = sm.add_constant(data[cols])
    model = sm.Logit(data["delinquent"], X).fit(disp=False)
    conf = model.conf_int()

    result = pd.DataFrame({
        "variable": [VARIABLES[c] for c in cols],
        "odds_ratio_per_sd": np.exp(model.params[cols]).values,
        "ci_low": np.exp(conf.loc[cols, 0]).values,
        "ci_high": np.exp(conf.loc[cols, 1]).values,
        "p_value": model.pvalues[cols].values,
    })
    print(f"\nLogistic regression used {len(data):,} of {len(df):,} borrowers "
          "(complete cases only).")
    return result


def plot_rates(rates, overall_rate):
    """Seven small bar charts: delinquency rate by group for each variable."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.5), sharey=True)
    axes = axes.flatten()

    for ax, (col, name) in zip(axes, VARIABLES.items()):
        part = rates[rates["variable"] == name]
        x = np.arange(len(part))
        ax.bar(x, part["rate_percent"], color=BAR_COLOUR, width=0.6)
        ax.axhline(overall_rate, color=GREY_TEXT, linestyle="--", linewidth=1)
        ax.set_xticks(x)
        if col in COUNT_VARIABLES:
            ax.set_xticklabels(part["group"])
        else:
            ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
        ax.set_title(name, fontsize=10, color=TEXT_COLOUR)
        style_axes(ax)
        ax.grid(axis="y", color=GRID_COLOUR)

    # The 8th panel is empty, so we use it for a short explanation
    axes[7].axis("off")
    axes[7].text(0, 0.5,
                 "Q1 = lowest 20% of borrowers\nQ5 = highest 20%\n\n"
                 "Dashed line = all borrowers\n"
                 f"({overall_rate:.1f}% delinquent)",
                 fontsize=9, color=GREY_TEXT, va="center")
    axes[0].set_ylabel("Delinquency rate (%)", color=GREY_TEXT)
    axes[4].set_ylabel("Delinquency rate (%)", color=GREY_TEXT)

    fig.suptitle("RQ2: Delinquency rate by financial and demographic group",
                 x=0.01, ha="left", fontsize=12, color=TEXT_COLOUR)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rq2_rate_by_group.png", dpi=200)
    plt.close(fig)


def plot_odds_ratios(odds):
    """Forest plot of the odds ratios with 95% confidence intervals."""
    odds = odds.sort_values("odds_ratio_per_sd")
    y = np.arange(len(odds))

    fig, ax = plt.subplots(figsize=(7, 3.8))
    errors = [odds["odds_ratio_per_sd"] - odds["ci_low"],
              odds["ci_high"] - odds["odds_ratio_per_sd"]]
    ax.errorbar(odds["odds_ratio_per_sd"], y, xerr=errors, fmt="o",
                color=BAR_COLOUR, ecolor=GREY_TEXT, capsize=3, markersize=7)
    # Odds ratio of 1 means "no effect"
    ax.axvline(1, color=GREY_TEXT, linestyle="--", linewidth=1)
    # Write the value on the side away from the dashed line, so they do not overlap
    for i, value in enumerate(odds["odds_ratio_per_sd"]):
        if value < 1:
            ax.text(odds["ci_low"].iloc[i] - 0.04, i, f"{value:.2f}",
                    va="center", ha="right", fontsize=9, color=TEXT_COLOUR)
        else:
            ax.text(odds["ci_high"].iloc[i] + 0.04, i, f"{value:.2f}",
                    va="center", ha="left", fontsize=9, color=TEXT_COLOUR)
    ax.set_xlim(0.5, odds["ci_high"].max() + 0.3)

    ax.set_yticks(y)
    ax.set_yticklabels(odds["variable"])
    ax.set_xlabel("Odds ratio per 1 standard deviation increase (95% CI)", color=GREY_TEXT)
    ax.set_title("RQ2: Odds ratios from logistic regression (left of 1 = lower risk)",
                 loc="left", fontsize=11, color=TEXT_COLOUR)
    style_axes(ax)
    ax.grid(axis="x", color=GRID_COLOUR)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rq2_odds_ratios.png", dpi=200)
    plt.close(fig)


def style_axes(ax):
    """Simple, clean look for all our charts."""
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY_TEXT)
    ax.tick_params(colors=GREY_TEXT, length=0)


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_CSV)
    overall_rate = df["delinquent"].mean() * 100
    print(f"Borrowers: {len(df):,}   Overall delinquency rate: {overall_rate:.2f}%")

    # Is missing income itself related to delinquency?
    income_missing_rate = df.loc[df["income_missing"] == 1, "delinquent"].mean() * 100
    income_known_rate = df.loc[df["income_missing"] == 0, "delinquent"].mean() * 100
    print(f"Delinquency when income is missing: {income_missing_rate:.1f}%, "
          f"when income is known: {income_known_rate:.1f}%")

    rates = rate_by_group(df)
    print("\nDelinquency rate by group:")
    print(rates.round(2).to_string(index=False))

    tests = mann_whitney_tests(df)
    print("\nMann-Whitney U tests (delinquent vs not delinquent):")
    print(tests.round(4).to_string(index=False))

    odds = logistic_regression(df)
    print("Odds ratios per 1 standard deviation:")
    print(odds.round(3).to_string(index=False))

    rates.round(3).to_csv(TABLE_DIR / "rq2_rates.csv", index=False)
    tests.to_csv(TABLE_DIR / "rq2_mann_whitney.csv", index=False)
    odds.to_csv(TABLE_DIR / "rq2_odds_ratios.csv", index=False)
    plot_rates(rates, overall_rate)
    plot_odds_ratios(odds)
    print("\nSaved figures and tables to report/")


if __name__ == "__main__":
    main()
