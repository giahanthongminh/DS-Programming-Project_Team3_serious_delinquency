"""RQ2: financial and demographic characteristics and serious delinquency.

Run python scripts/rq2_analysis.py after scripts/preprocess.py.
Save grouped rates, two-sided rank tests and adjusted odds ratios in three
tables, plus two figures. Only the joint model requires all seven predictors.
"""

from decimal import Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, norm, rankdata, tiecorrect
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
COUNT_VARIABLES = ["real_estate_loans", "dependents"]
SKEWED_VARIABLES = ["credit_utilization", "debt_ratio", "monthly_income"]
ALPHA = 0.05

BAR_COLOUR = "#226699"
COUNT_COLOUR = "#08796F"
TEXT_COLOUR = "#152F46"
GREY_TEXT = "#455D70"
GRID_COLOUR = "#DCE5EC"
LOWER_COLOUR = "#A3511A"


def make_groups(df, col):
    """Keep ties together and leave missing measurements ungrouped."""
    if col in COUNT_VARIABLES:
        labels = ["0", "1", "2", "3+"]
        return df[col].clip(upper=3).map(dict(enumerate(labels))), labels
    labels = ["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"]
    return pd.qcut(df[col], 5, labels=labels), labels


def rate_row(data, name, kind, group, col=None):
    """Report observed bounds only when a numeric measurement defines the group."""
    return {
        "variable": name, "group_type": kind, "group": group,
        "borrowers": len(data), "delinquent": data["delinquent"].sum(),
        "min_value": data[col].min() if col else np.nan,
        "max_value": data[col].max() if col else np.nan,
        "rate_percent": 100 * data["delinquent"].mean(),
    }


def rate_by_group(df):
    """Use available observations per variable and show income coverage separately."""
    rows = []
    for col, name in VARIABLES.items():
        groups, order = make_groups(df, col)
        kind = "Count" if col in COUNT_VARIABLES else "Quintile"
        for group in order:
            rows.append(rate_row(df.loc[groups == group], name, kind, group, col))
    missing = df["monthly_income"].isna()
    rows.append(rate_row(df.loc[missing], "Income status", "Availability", "Missing"))
    rows.append(rate_row(df.loc[~missing], "Income status", "Availability", "Reported"))
    rows.append(rate_row(df, "All borrowers", "Overall", "Overall"))
    return pd.DataFrame(rows)


def mann_whitney_tests(df):
    """Compare distributions using rank sums, with delinquent borrowers first."""
    rows = []
    for col, name in VARIABLES.items():
        data = df[[col, "delinquent"]].dropna()
        yes = data.loc[data["delinquent"] == 1, col]
        no = data.loc[data["delinquent"] == 0, col]
        u_stat, p = mannwhitneyu(yes, no, alternative="two-sided", method="asymptotic")
        pairs = len(yes) * len(no)
        # Positive r means higher values tend to occur in the delinquent group.
        r = 2 * u_stat / pairs - 1
        if p == 0:
            # Recover the same asymptotic tail when float precision is exhausted.
            # SciPy corrects for ties and moves U half a unit towards its mean.
            variance = pairs * (len(data) + 1) * tiecorrect(rankdata(data[col])) / 12
            z = (abs(u_stat - pairs / 2) - 0.5) / np.sqrt(variance)
            p = 2 * Decimal(float(norm.logsf(z))).exp()
        else:
            p = Decimal(str(p))
        rows.append({
            "variable": name, "n": len(data),
            "n_delinquent": len(yes), "n_not_delinquent": len(no),
            "median_delinquent": yes.median(), "median_not_delinquent": no.median(),
            "U": u_stat, "p_value": p, "rank_biserial_r": r,
        })

    result = pd.DataFrame(rows)
    reject, adjusted, _, _ = multipletests(result["p_value"], alpha=ALPHA, method="holm")
    result["p_value_holm"] = adjusted
    result["alpha"] = ALPHA
    result["reject_holm"] = reject
    return result


def logistic_regression(df):
    """Fit all seven predictors jointly, using the complete-case sample SD."""
    cols = list(VARIABLES)
    data = df[cols + ["delinquent"]].dropna().copy()
    # Reduce right skew while retaining zeros. Standardize after transforming.
    for col in SKEWED_VARIABLES:
        data[col] = np.log1p(data[col])
    X = (data[cols] - data[cols].mean()) / data[cols].std()
    model = sm.Logit(data["delinquent"], sm.add_constant(X)).fit(disp=False)
    if not model.mle_retvals["converged"]:
        raise RuntimeError("RQ2 logistic regression did not converge")
    beta = model.params[cols]
    # Two-sided Wald tests, preserving very small tails in the CSV.
    log_tails = norm.logsf(np.abs(model.tvalues[cols]))
    return pd.DataFrame({
        "variable": list(VARIABLES.values()), "n": len(data),
        "transformation": ["log1p" if c in SKEWED_VARIABLES else "None" for c in cols],
        "coefficient": beta.to_numpy(), "odds_ratio_per_sd": np.exp(beta).to_numpy(),
        "p_value": [2 * Decimal(float(tail)).exp() for tail in log_tails],
    })


def style_axes(ax):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=GREY_TEXT, length=0, labelsize=12)


def plot_rates(rates, overall_rate):
    """Use identical scales and separate quintile panels from count panels."""
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.25), sharey=True)
    fig.subplots_adjust(left=.068, right=.995, bottom=.077, top=.795, wspace=.14, hspace=.57)
    fig.text(.016, .914, "Two-year serious delinquency rates",
             fontsize=16, weight="bold", color=TEXT_COLOUR)
    fig.text(.985, .92, f"Dashed line = overall rate ({overall_rate:.2f}%)",
             fontsize=11, ha="right", color=GREY_TEXT)
    order = [c for c in VARIABLES if c not in COUNT_VARIABLES] + COUNT_VARIABLES
    for ax, col in zip(axes.flat, order):
        name = VARIABLES[col]
        part = rates.loc[rates["variable"] == name]
        colour = COUNT_COLOUR if col in COUNT_VARIABLES else BAR_COLOUR
        labels = part["group"].str.split().str[0]
        ax.bar(labels, part["rate_percent"], color=colour, width=.72)
        ax.axhline(overall_rate, color=LOWER_COLOUR, ls="--", lw=1.35)
        ax.set_title(name, fontsize=12, weight="bold", color=TEXT_COLOUR)
        ax.set_ylim(0, 21)
        ax.set_yticks([0, 10, 20], ["0%", "10%", "20%"])
        style_axes(ax)
        ax.grid(axis="y", color=GRID_COLOUR)

    key = axes[1, 3]
    key.axis("off")
    for y, message, colour, weight in [
        (.92, "Quintiles", BAR_COLOUR, "bold"),
        (.69, "Q1 = lowest values", GREY_TEXT, "normal"),
        (.48, "Q5 = highest values", GREY_TEXT, "normal"),
        (.20, "Counts", COUNT_COLOUR, "bold"),
        (-.03, "3+ = three or more", GREY_TEXT, "normal"),
    ]:
        key.text(.055, y, message, fontsize=12, color=colour, weight=weight,
                 va="center", transform=key.transAxes)
    fig.savefig(FIGURE_DIR / "rq2_rate_by_group.png", dpi=300, facecolor="white")
    plt.close(fig)


def plot_odds_ratios(odds, tests):
    """Align marginal rank correlations with adjusted estimates for comparison."""
    rows = odds.merge(tests[["variable", "rank_biserial_r"]], on="variable")
    rows = rows.sort_values("odds_ratio_per_sd", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 3.15))
    fig.subplots_adjust(left=.43, right=.985, top=.82, bottom=.145)
    ax.set_xscale("log")
    ax.set_xlim(.52, 3.7)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.set_xticks([.6, .8, 1, 1.5, 2, 3], ["0.6", "0.8", "1", "1.5", "2", "3"])
    ax.minorticks_off()
    style_axes(ax)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID_COLOUR)
    ax.axvline(1, color=GREY_TEXT, ls="--", lw=1.3)
    for x, name, align in [(.012, "Characteristic", "left"), (.374, "Rank r", "right"),
                           (.444, "Adjusted odds ratio per SD", "left")]:
        fig.text(x, .886, name, ha=align, color=TEXT_COLOUR, fontsize=14, weight="bold")
    for i, row in enumerate(rows.itertuples()):
        value = row.odds_ratio_per_sd
        colour = BAR_COLOUR if value > 1 else LOWER_COLOUR
        ax.text(-.753, i, row.variable, transform=ax.get_yaxis_transform(),
                va="center", fontsize=13, color=TEXT_COLOUR)
        ax.text(-.10, i, f"{row.rank_biserial_r:+.3f}", transform=ax.get_yaxis_transform(),
                va="center", ha="right", fontsize=13, color=GREY_TEXT)
        ax.scatter(value, i, s=68, color=colour, zorder=3)
        offset = 10 if value > 1 else -10
        ax.annotate(f"{value:.3f}", (value, i), xytext=(offset, 0),
                    textcoords="offset points", ha="left" if value > 1 else "right",
                    va="center", fontsize=12, color=colour, weight="bold",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .2})
    fig.savefig(FIGURE_DIR / "rq2_odds_ratios.png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV).dropna(subset=["delinquent"])
    rates = rate_by_group(df)
    tests = mann_whitney_tests(df)
    odds = logistic_regression(df)
    rates.to_csv(TABLE_DIR / "rq2_rates.csv", index=False)
    tests.to_csv(TABLE_DIR / "rq2_mann_whitney.csv", index=False)
    odds.to_csv(TABLE_DIR / "rq2_odds_ratios.csv", index=False)
    plot_rates(rates, 100 * df["delinquent"].mean())
    plot_odds_ratios(odds, tests)
    print(rates.to_string(index=False))
    print(tests[["variable", "n", "U", "rank_biserial_r", "reject_holm"]].to_string(index=False))
    print(odds.to_string(index=False))
    print("Saved two RQ2 figures and three tables to report/")


if __name__ == "__main__":
    main()
