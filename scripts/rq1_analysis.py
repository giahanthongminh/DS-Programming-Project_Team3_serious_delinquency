"""RQ1: past payment frequency and serious delinquency within two years.

Run python scripts/rq1_analysis.py after scripts/preprocess.py.
The five tables separate descriptive rates, overall tests, row contributions
and follow-up tests, critical values, and adjusted odds ratios.
"""

from decimal import Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, chi2_contingency, norm
from statsmodels.stats.multitest import multipletests


PROJECT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_DIR / "data" / "processed" / "cs_training_clean.csv"
FIGURE_DIR = PROJECT_DIR / "report" / "figures"
TABLE_DIR = PROJECT_DIR / "report" / "tables"

LATE_LABELS = {
    "late_30_59_days": "30-59 days late",
    "late_60_89_days": "60-89 days late",
    "late_90_days": "90+ days late",
}
LATE_COLUMNS = list(LATE_LABELS)
GROUP_ORDER = ["0", "1", "2", "3+"]
ALPHA = 0.05

BAR_COLOUR = "#226699"
TEXT_COLOUR = "#152F46"
GREY_TEXT = "#455D70"
GRID_COLOUR = "#DCE5EC"


def rate_row(label, group, outcomes):
    """Use the number of observed outcomes in this group as denominator."""
    return {
        "late_column": label, "times_late": group,
        "borrowers": outcomes.count(), "delinquent": outcomes.sum(),
        "rate_percent": 100 * outcomes.mean(),
    }


def rate_table(df):
    """Summarize each band separately, then pool across complete histories."""
    rows = []
    for col, label in LATE_LABELS.items():
        # Clipping combines counts of 3 or more and leaves missing counts missing.
        groups = df[col].clip(upper=3)
        for count, group in enumerate(GROUP_ORDER):
            rows.append(rate_row(label, group, df.loc[groups == count, "delinquent"]))

    known = df.dropna(subset=LATE_COLUMNS)
    ever_late = known[LATE_COLUMNS].gt(0).any(axis=1)
    rows.append(rate_row("All bands", "Never late", known.loc[~ever_late, "delinquent"]))
    rows.append(rate_row("All bands", "Ever late", known.loc[ever_late, "delinquent"]))
    unknown = df.loc[df[LATE_COLUMNS].isna().any(axis=1), "delinquent"]
    rows.append(rate_row("All bands", "Incomplete history", unknown))
    rows.append(rate_row("All borrowers", "Overall", df["delinquent"]))
    return pd.DataFrame(rows)


def pearson_test(observed):
    """Test independence in a 4 x 2 or 2 x 2 table without Yates' correction."""
    stat, p, dof, expected = chi2_contingency(observed, correction=False)
    critical = chi2.ppf(1 - ALPHA, dof)
    n = observed.sum()
    # Very small tails can underflow to zero. For df=1 the tail is twice
    # the normal tail at sqrt(stat). For df=3 add the gamma recurrence term.
    if p == 0:
        root = np.sqrt(stat)
        p = 2 * Decimal(float(norm.logsf(root))).exp()
        if dof == 3:
            p += Decimal(float(np.sqrt(2 / np.pi) * root)) * Decimal(-stat / 2).exp()
    else:
        p = Decimal(str(p))

    result = {
        "n": n, "chi2": stat, "dof": dof, "p_value": p,
        "cramers_v": np.sqrt(stat / n),  # Both table sizes have two columns.
        "min_expected": expected.min(), "all_expected_ge_5": bool(expected.min() >= 5),
        "alpha": ALPHA, "critical_value": critical,
        "reject_raw_critical": stat > critical, "reject_raw_p": p < ALPHA,
    }
    return result, expected


def apply_holm(rows):
    """Adjust one family at a time and keep the raw decisions for comparison."""
    results = pd.DataFrame(rows)
    reject, adjusted, _, _ = multipletests(results["p_value"], alpha=ALPHA, method="holm")
    results["holm_family_size"] = len(rows)
    results["p_value_holm"] = adjusted
    results["reject_holm"] = reject
    return results


def chi_square_tests(rates):
    """H0: frequency and outcome are independent. H1: they are associated."""
    global_rows, detail_rows = [], []
    for label in LATE_LABELS.values():
        part = rates.loc[rates["late_column"] == label].set_index("times_late")
        part = part.loc[GROUP_ORDER]
        yes = part["delinquent"].to_numpy()
        observed = np.column_stack((part["borrowers"].to_numpy() - yes, yes))
        test, expected = pearson_test(observed)
        global_rows.append({"late_column": label, **test})

        cells = (observed - expected) ** 2 / expected
        contributions = cells.sum(axis=1)
        if not np.isclose(contributions.sum(), test["chi2"]):
            raise ValueError(f"Contributions do not sum to Pearson statistic for {label}")

        for i, group in enumerate(GROUP_ORDER):
            # A row describes part of the global statistic. A new 2 x 2 table
            # tests this group against the combined remaining groups.
            rest = observed.sum(axis=0) - observed[i]
            comparison, _ = pearson_test(np.vstack((observed[i], rest)))
            detail_rows.append({
                "late_column": label, "times_late": group,
                "observed_not_delinquent": observed[i, 0],
                "observed_delinquent": observed[i, 1],
                "expected_not_delinquent": expected[i, 0],
                "expected_delinquent": expected[i, 1],
                "contribution_not_delinquent": cells[i, 0],
                "contribution_delinquent": cells[i, 1],
                "row_contribution": contributions[i],
                "contribution_percent": 100 * contributions[i] / test["chi2"],
                "rest_not_delinquent": rest[0], "rest_delinquent": rest[1],
                **comparison,
            })

    # Separate families: three global tests and all twelve follow-up tests.
    global_tests = apply_holm(global_rows)
    details = apply_holm(detail_rows)
    test_columns = global_tests.columns.drop("late_column")
    details = details.rename(columns={c: "one_vs_rest_" + c for c in test_columns})
    return global_tests, details


def critical_values():
    """Upper-tail thresholds for unadjusted tests only."""
    rows = []
    for name, groups in [("Global", 4), ("One vs rest", 2)]:
        dof = (groups - 1) * (2 - 1)
        rows.append({
            "test": name, "table_size": f"{groups} x 2", "dof": dof, "alpha": ALPHA,
            "critical_value": chi2.ppf(1 - ALPHA, dof),
            "decision_rule": "Reject H0 if chi2 > critical_value (unadjusted)",
        })
    return pd.DataFrame(rows)


def logistic_regression(df):
    """Estimate the odds ratio for one more incident, holding other counts fixed."""
    data = df[LATE_COLUMNS + ["delinquent"]].dropna()
    X = sm.add_constant(data[LATE_COLUMNS])
    model = sm.Logit(data["delinquent"], X).fit(disp=False)
    if not model.mle_retvals["converged"]:
        raise RuntimeError("RQ1 logistic regression did not converge")
    beta = model.params[LATE_COLUMNS]
    # Two-sided Wald tests. Decimal keeps even very small p-values in the CSV.
    log_tails = norm.logsf(np.abs(model.tvalues[LATE_COLUMNS]))
    return pd.DataFrame({
        "variable": list(LATE_LABELS.values()), "n": len(data),
        "coefficient": beta.to_numpy(), "odds_ratio": np.exp(beta).to_numpy(),
        "p_value": [2 * Decimal(float(tail)).exp() for tail in log_tails],
    })


def plot_rates(rates, overall_rate):
    """Compare the same four counts on a common scale in all three bands."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.15), sharey=True)
    fig.subplots_adjust(left=.07, right=.99, top=.73, bottom=.20, wspace=.16)
    fig.text(.018, .91, "Serious delinquency by payment history",
             fontsize=16, weight="bold", color=TEXT_COLOUR)
    fig.text(.982, .92, f"Dashed line = overall rate ({overall_rate:.2f}%)",
             ha="right", fontsize=11, color=GREY_TEXT)
    for ax, label in zip(axes, LATE_LABELS.values()):
        values = rates.loc[rates["late_column"] == label, "rate_percent"]
        bars = ax.bar(GROUP_ORDER, values, color=BAR_COLOUR, width=.68)
        ax.axhline(overall_rate, color="#A3511A", ls="--", lw=1.4, zorder=0.7)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=11, color=TEXT_COLOUR,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": .2})
        ax.set_title(label.replace("-", "–"), fontsize=13, weight="bold", color=TEXT_COLOUR)
        ax.set_ylim(0, 73)
        ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID_COLOUR)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=GREY_TEXT, length=0, labelsize=12)
    fig.supxlabel("Number of late payments in each band", y=.018, color=GREY_TEXT)
    fig.savefig(FIGURE_DIR / "rq1_rate_by_late_payments.png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV).dropna(subset=["delinquent"])
    rates = rate_table(df)
    tests, details = chi_square_tests(rates)
    odds = logistic_regression(df)
    rates.to_csv(TABLE_DIR / "rq1_rates.csv", index=False)
    tests.to_csv(TABLE_DIR / "rq1_chi_square.csv", index=False)
    details.to_csv(TABLE_DIR / "rq1_chi_square_by_frequency.csv", index=False)
    critical_values().to_csv(TABLE_DIR / "rq1_chi_square_critical_values.csv", index=False)
    odds.to_csv(TABLE_DIR / "rq1_odds_ratios.csv", index=False)
    plot_rates(rates, 100 * df["delinquent"].mean())
    print(rates.to_string(index=False))
    print(tests[["late_column", "n", "chi2", "cramers_v", "reject_holm"]].to_string(index=False))
    print(odds.to_string(index=False))
    print("Saved RQ1 figure and five tables to report/")


if __name__ == "__main__":
    main()
