# Data

## Source
The data comes from the Kaggle competition **"Give Me Some Credit"** (2011):
https://www.kaggle.com/competitions/GiveMeSomeCredit/data

It was downloaded from Kaggle and is stored here as `raw/GiveMeSomeCredit.zip`.
The data is used only for this university course project, under the Kaggle competition rules.
Kaggle does not say which lender, country or time period the data comes from.

## Files inside `raw/GiveMeSomeCredit.zip`

| File | What it is |
|---|---|
| `cs-training.csv` | 150,000 borrowers with the target column filled in. This is the file we use. |
| `cs-test.csv` | 101,503 borrowers **without** the target. We cannot use it to check our models. |
| `sampleEntry.csv` | Example Kaggle submission file (not used). |
| `Data Dictionary.xls` | Short description of each column. |

The scripts unzip the CSV files into `data/raw/` automatically, so nothing has to be unzipped by hand.

## Columns in `cs-training.csv`
The first column is an unnamed row number, which we drop. The other 11 columns are:

| Column | Meaning | Type |
|---|---|---|
| `SeriousDlqin2yrs` | **Target.** 1 = the person was 90+ days past due in the next 2 years | 0/1 |
| `RevolvingUtilizationOfUnsecuredLines` | Credit card and personal line balances divided by their credit limits | ratio |
| `age` | Age of the borrower in years | integer |
| `NumberOfTime30-59DaysPastDueNotWorse` | Times 30–59 days past due (not worse) in the last 2 years | count |
| `DebtRatio` | Monthly debt payments and living costs divided by monthly income | ratio |
| `MonthlyIncome` | Monthly income | number |
| `NumberOfOpenCreditLinesAndLoans` | Number of open loans and lines of credit | count |
| `NumberOfTimes90DaysLate` | Times 90 days or more past due | count |
| `NumberRealEstateLoansOrLines` | Number of mortgage and real estate loans | count |
| `NumberOfTime60-89DaysPastDueNotWorse` | Times 60–89 days past due (not worse) in the last 2 years | count |
| `NumberOfDependents` | Number of dependents in the family, not counting the borrower | count |

## Known data quality problems
These are checked and handled in `scripts/preprocess.py`:

- `MonthlyIncome` is missing for about 20% of rows.
- `NumberOfDependents` is missing for about 2.6% of rows.
- The three past-due columns contain the values 96 and 98. These are special codes, not real counts.
- One borrower has `age` = 0.
- `RevolvingUtilizationOfUnsecuredLines` and `DebtRatio` have some extremely large values.
- Only about 6.7% of borrowers have `SeriousDlqin2yrs` = 1, so the classes are very imbalanced.
