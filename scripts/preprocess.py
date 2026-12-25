# step 1: data cleaning for the "Give Me Some Credit" dataset
# unzip and load the data, check and fix the problems, then save the clean data and 2 figures
# missing values are not filled here, they are filled later in scripts/rq3_models.py
# using only the training data, so the test data does not leak into the model
# run from anywhere with: python scripts/preprocess.py

import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# file paths based on where this script is, so no one has to edit them
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
ZIP_FILE = RAW_DIR / "GiveMeSomeCredit.zip"
TRAIN_CSV = RAW_DIR / "cs-training.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "cs_training_clean.csv"
FIGURE_DIR = PROJECT_DIR / "report" / "figures"

# shorter column names that are easier to type later
NEW_COLUMN_NAMES = {
    "SeriousDlqin2yrs": "delinquent",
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

# colours for the figures
BAR_COLOUR = "#257de0"
TEXT_COLOUR = "#191919"
GREY_TEXT = "#666666"
GRID_COLOUR = "#e5e5e5"


# unzip the raw data only if the training CSV is not there yet
def unzip_data():
    if TRAIN_CSV.exists():
        print("Raw CSV files already unzipped.")
        return
    print("Unzipping", ZIP_FILE.name, "...")
    with zipfile.ZipFile(ZIP_FILE) as z:
        z.extractall(RAW_DIR)


# load the training data and rename the columns
def load_data():
    df = pd.read_csv(TRAIN_CSV)
    # drop the first column, it is just a row number from Kaggle
    df = df.drop(columns=["Unnamed: 0"])
    df = df.rename(columns=NEW_COLUMN_NAMES)
    return df


# print the data quality problems and return their counts
def check_data(df):
    print("\n--- Data quality check ---")
    print("Rows:", len(df), " Columns:", df.shape[1])

    # count each data problem
    missing_income = df["monthly_income"].isna().sum()
    missing_dependents = df["dependents"].isna().sum()
    duplicate_rows = df.duplicated().sum()
    # 96 and 98 are special codes in the late payment columns, not real counts
    code_96_98 = df["late_30_59_days"].isin([96, 98]).sum()
    age_zero = (df["age"] < 18).sum()
    huge_utilization = (df["credit_utilization"] > 10).sum()

    problems = {
        "Missing monthly income": missing_income,
        "Missing dependents": missing_dependents,
        "Duplicate rows": duplicate_rows,
        "Late payment codes 96/98": code_96_98,
        "Credit utilization above 10": huge_utilization,
        "Age below 18": age_zero,
    }
    # print each problem with its count and percentage
    for name, count in problems.items():
        percent = count / len(df) * 100
        print(f"{name:30s} {count:7d} rows ({percent:.2f}%)")

    # print the number of delinquent borrowers
    rate = df["delinquent"].mean() * 100
    print(f"\nDelinquent borrowers: {df['delinquent'].sum()} ({rate:.2f}%)")
    return problems


# fix the values that are clearly errors
def clean_data(df):
    df = df.copy()
    start_rows = len(df)

    # 1. remove exact duplicate rows
    df = df.drop_duplicates()

    # 2. remove borrowers younger than 18 (there is one row with age 0)
    df = df[df["age"] >= 18]

    # 3. mark codes 96 and 98 as missing since they are not real counts
    for col in LATE_COLUMNS:
        df.loc[df[col].isin([96, 98]), col] = np.nan

    # 4. credit utilization is balance / credit limit, so it should be around 0-1
    # a little above 1 is possible (over the limit), but above 10 is almost certainly an error
    df.loc[df["credit_utilization"] > 10, "credit_utilization"] = np.nan

    # 5. add a column for missing income, because it might be related to risk
    df["income_missing"] = df["monthly_income"].isna().astype(int)

    # print the rows removed and the missing values left
    print("\n--- Cleaning ---")
    print("Rows before:", start_rows, " Rows after:", len(df),
          " Removed:", start_rows - len(df))
    print("Missing values left (filled in later in the model pipeline):")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string())
    return df


# showing the bar chart of how many rows each data problem affects
def plot_data_problems(problems, n_rows):
    names = list(problems.keys())
    counts = list(problems.values())
    percents = [count / n_rows * 100 for count in counts]

    # sort so the biggest problem is at the top
    order = np.argsort(percents)
    names = [names[i] for i in order]
    counts = [counts[i] for i in order]
    percents = [percents[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.barh(names, percents, color=BAR_COLOUR, height=0.6)
    # label each bar with the number of rows and the percentage
    for bar, count, value in zip(bars, counts, percents):
        if count == 1:
            label = "1 row"
        else:
            label = f"{count:,} rows ({value:.2f}%)"
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=9, color=TEXT_COLOUR)

    ax.set_title("Data quality problems in the training data",
                 loc="left", fontsize=12, color=TEXT_COLOUR)
    ax.set_xlabel("Rows affected (%)", color=GREY_TEXT)
    style_axes(ax)
    ax.grid(axis="x", color=GRID_COLOUR)
    ax.set_xlim(0, max(percents) * 1.4)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "data_quality_problems.png", dpi=200)
    plt.close(fig)


# showing the bar chart of delinquent and not delinquent borrowers
def plot_class_balance(df):
    counts = df["delinquent"].value_counts().sort_index()
    labels = ["Not delinquent (0)", "Delinquent (1)"]
    percents = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(labels, counts.values, color=BAR_COLOUR, width=0.5)
    # label each bar with the count and the percentage
    for bar, count, pct in zip(bars, counts.values, percents.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3000,
                f"{count:,}\n({pct:.1f}%)", ha="center", va="bottom",
                fontsize=9, color=TEXT_COLOUR)

    ax.set_title("Serious delinquency within 2 years",
                 loc="left", fontsize=12, color=TEXT_COLOUR)
    ax.set_ylabel("Number of borrowers", color=GREY_TEXT)
    # show the y-axis numbers with commas, e.g. 140,000
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, pos: f"{value:,.0f}"))
    style_axes(ax)
    ax.grid(axis="y", color=GRID_COLOUR)
    ax.set_ylim(0, counts.max() * 1.2)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "class_balance.png", dpi=200)
    plt.close(fig)


# simple, clean look for all our charts
def style_axes(ax):
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY_TEXT)
    ax.tick_params(colors=GREY_TEXT, length=0)


# run all the steps in order
def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # load, check and clean the data
    unzip_data()
    df = load_data()
    problems = check_data(df)
    clean_df = clean_data(df)

    # save the cleaned data
    clean_df.to_csv(CLEAN_CSV, index=False)
    print("\nSaved cleaned data to", CLEAN_CSV.relative_to(PROJECT_DIR))

    # save the figures for the report
    plot_data_problems(problems, len(df))
    plot_class_balance(clean_df)
    print("Saved figures to", FIGURE_DIR.relative_to(PROJECT_DIR))


if __name__ == "__main__":
    main()