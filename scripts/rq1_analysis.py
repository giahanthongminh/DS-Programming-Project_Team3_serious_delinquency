"""
Step 2 - RQ1: How does a borrower's past payment history relate to their
risk of serious delinquency in the next two years?

Payment history = three columns that count how many times the borrower was
late in the past: 30-59 days late, 60-89 days late, and 90+ days late.

What this script does:
  1. Groups borrowers by how many times they were late (0, 1, 2, 3+)
  2. Calculates the delinquency rate in each group, with a 95% confidence interval
  3. Chi-square test for each late payment column, with Cramer's V as effect size
  4. Logistic regression with all three columns -> odds ratios
  5. Saves one figure and three tables for the report

Needs scripts/preprocess.py to be run first.
Run with:  python scripts/rq1_analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests


PROJECT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_DIR / "data" / "processed" / "cs_training_clean.csv"
FIGURE_DIR = PROJECT_DIR / "report" / "figures"
TABLE_DIR = PROJECT_DIR / "report" / "tables"

LATE_COLUMNS = ["late_30_59_days", "late_60_89_days", "late_90_days"]
LATE_LABELS = {
    "late_30_59_days": "30-59 days late",
    "late_60_89_days": "60-89 days late",
    "late_90_days": "90+ days late",
}
GROUP_ORDER = ["0", "1", "2", "3+"]

BAR_COLOUR = "#257de0"
TEXT_COLOUR = "#191919"
GREY_TEXT = "#666666"
GRID_COLOUR = "#e5e5e5"


def times_late_group(count):
    """Put a number of late payments into a group: 0, 1, 2 or 3+."""
    if pd.isna(count):
        return np.nan
    if count >= 3:
        return "3+"
    return str(int(count))


def rate_table(df):
    """Delinquency rate for each group of each late payment column."""
    rows = []
    for col in LATE_COLUMNS:
        groups = df[col].apply(times_late_group)
        for group in GROUP_ORDER:
            in_group = df[groups == group]
            n = len(in_group)
            n_delinquent = in_group["delinquent"].sum()
            rate = n_delinquent / n
            # 95% confidence interval for a proportion (normal approximation)
            margin = 1.96 * np.sqrt(rate * (1 - rate) / n)
            rows.append({
                "late_column": LATE_LABELS[col],
                "times_late": group,
                "borrowers": n,
                "delinquent": n_delinquent,
                "rate_percent": rate * 100,
                "ci_low_percent": max(rate - margin, 0) * 100,
                "ci_high_percent": min(rate + margin, 1) * 100,
            })
    return pd.DataFrame(rows)


def chi_square_tests(df):
    """Chi-square test of independence for each late column vs delinquency."""
    rows = []
    for col in LATE_COLUMNS:
        data = df[[col, "delinquent"]].dropna()
        groups = data[col].apply(times_late_group)
        table = pd.crosstab(groups, data["delinquent"])
        chi2, p_value, dof, expected = chi2_contingency(table)
        # Cramer's V tells us how strong the relationship is (0 = none, 1 = perfect)
        n = table.values.sum()
        smallest_side = min(table.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * smallest_side))
        rows.append({
            "late_column": LATE_LABELS[col],
            "n": n,
            "chi2": chi2,
            "dof": dof,
            "p_value": p_value,
            "cramers_v": cramers_v,
        })
    result = pd.DataFrame(rows)
    # We run three tests, so we correct the p-values with the Holm method
    result["p_value_holm"] = multipletests(result["p_value"], method="holm")[1]
    return result


def logistic_regression(df):
    """Logistic regression: delinquent ~ the three late payment counts."""
    data = df[LATE_COLUMNS + ["delinquent"]].dropna()
    X = sm.add_constant(data[LATE_COLUMNS])
    y = data["delinquent"]
    model = sm.Logit(y, X).fit(disp=False)

    # exp(coefficient) = odds ratio for one extra late payment
    conf = model.conf_int()
    result = pd.DataFrame({
        "variable": [LATE_LABELS[c] for c in LATE_COLUMNS],
        "odds_ratio": np.exp(model.params[LATE_COLUMNS]).values,
        "ci_low": np.exp(conf.loc[LATE_COLUMNS, 0]).values,
        "ci_high": np.exp(conf.loc[LATE_COLUMNS, 1]).values,
        "p_value": model.pvalues[LATE_COLUMNS].values,
    })
    print(f"\nLogistic regression used {len(data):,} borrowers "
          f"(rows with a missing late payment value were left out).")
    return result


def plot_rates(rates, overall_rate):
    """Three small charts: delinquency rate by number of times late."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)

    for ax, col in zip(axes, LATE_COLUMNS):
        part = rates[rates["late_column"] == LATE_LABELS[col]]
        x = np.arange(len(part))
        errors = [part["rate_percent"] - part["ci_low_percent"],
                  part["ci_high_percent"] - part["rate_percent"]]
        ax.bar(x, part["rate_percent"], color=BAR_COLOUR, width=0.6,
               yerr=errors, ecolor=GREY_TEXT, capsize=3)
        # Write the rate above each bar
        for i, value in enumerate(part["rate_percent"]):
            ax.text(i, part["ci_high_percent"].iloc[i] + 1.5, f"{value:.0f}%",
                    ha="center", fontsize=9, color=TEXT_COLOUR)
        # Dashed line = delinquency rate of all borrowers
        ax.axhline(overall_rate, color=GREY_TEXT, linestyle="--", linewidth=1)

        ax.set_xticks(x)
        ax.set_xticklabels(GROUP_ORDER)
        ax.set_title(LATE_LABELS[col], fontsize=11, color=TEXT_COLOUR)
        ax.set_xlabel("Number of times late", color=GREY_TEXT)
        style_axes(ax)
        ax.grid(axis="y", color=GRID_COLOUR)

    axes[0].set_ylabel("Delinquency rate (%)", color=GREY_TEXT)
    axes[0].set_ylim(0, 75)
    fig.suptitle("RQ1: Delinquency rate by past late payments (bars show 95% CI, "
                 f"dashed line = all borrowers, {overall_rate:.1f}%)",
                 x=0.01, ha="left", fontsize=11, color=TEXT_COLOUR)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rq1_rate_by_late_payments.png", dpi=200)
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

    # Borrowers who were never late vs. late at least once
    # (rows with a missing late payment value are left out here)
    known = df.dropna(subset=LATE_COLUMNS)
    ever_late = known[LATE_COLUMNS].sum(axis=1) > 0
    print(f"Never late:          {known.loc[~ever_late, 'delinquent'].mean() * 100:.1f}% delinquent")
    print(f"Late at least once:  {known.loc[ever_late, 'delinquent'].mean() * 100:.1f}% delinquent")

    rates = rate_table(df)
    print("\nDelinquency rate by number of times late:")
    print(rates.round(2).to_string(index=False))

    tests = chi_square_tests(df)
    print("\nChi-square tests:")
    print(tests.round(4).to_string(index=False))

    odds = logistic_regression(df)
    print("Odds ratios (one extra late payment, other columns held fixed):")
    print(odds.round(3).to_string(index=False))

    rates.round(3).to_csv(TABLE_DIR / "rq1_rates.csv", index=False)
    tests.to_csv(TABLE_DIR / "rq1_chi_square.csv", index=False)
    odds.to_csv(TABLE_DIR / "rq1_odds_ratios.csv", index=False)
    plot_rates(rates, overall_rate)
    print("\nSaved figure and tables to report/")


if __name__ == "__main__":
    main()
