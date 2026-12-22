---
title: "Credit Risk Assessment: Predicting Serious Delinquency"
subtitle: "DATA2010 – Data Science Programming | Phase 2 Final Report"
author: "Team 3-1"
fontsize: 12pt
mainfont: "Times New Roman"
geometry: margin=2.5cm
---

# Credit Risk Assessment: Predicting Serious Delinquency

**Course:** DATA2010 – Data Science Programming  
**Team:** Team 3-1  
**Team Leader:** [Name]  
**Team Members:**

- Hoàng Thanh An – Data Collection and Preprocessing
- Đặng Gia Hân – Data Analysis (RQ1, RQ2)
- Nguyễn Thị Diệp Chi – Data Modelling (RQ3)
- Nguyễn Duy Hiếu – Model Deployment (Pilot and Streamlit App)

**GitHub Repository:** [Insert GitHub URL]  
**Reproduce this report:** `python generate_report.py`

---

<!-- MAIN REPORT: Sections 1–7, minimum 5 pages, maximum 10 pages, including all figures and tables -->

# 1. Introduction

## 1.1 Background and Motivation

When a lender approves a loan, it takes the risk that the borrower will not
repay on time. A borrower who becomes 90 or more days past due, called
*serious delinquency* in this report, is very likely to default. This causes
direct losses for the lender. It can also hurt the borrower, whose credit
record and future access to credit are damaged. For this reason, lenders try
to estimate the risk of each applicant before they make a decision.

Credit risk assessment is therefore a typical data science problem. Lenders
hold large amounts of information about their borrowers, such as past
repayment behaviour, income and existing debt. If we can understand which of
these characteristics are linked to serious delinquency, and use them to
estimate the probability of it, lenders can make faster and more consistent
decisions. Borrowers who are likely to struggle can also be identified early
and offered support. This project studies these questions on real
anonymised borrower data and follows the full Data Science Life Cycle, from
cleaning the data to a working prediction pilot.

## 1.2 Dataset Overview

We use the **"Give Me Some Credit"** dataset from a Kaggle competition held
in 2011 (Kaggle, 2011). It is used only for this course project, under the
competition rules. We use the training file `cs-training.csv`, which contains
**150,000 borrowers** and **11 variables**: one target variable and ten
borrower characteristics (Table 1). A first unnamed column only holds row
numbers and is removed. The second file, `cs-test.csv` (101,503 borrowers),
has no target values. We therefore use it only to demonstrate the prediction
pilot, not to evaluate the models. The full metadata is in `data/README.md`.

The target variable, `SeriousDlqin2yrs`, equals 1 if the borrower became
90+ days past due within the next two years. This happened to
**10,026 borrowers (6.68%)**.

Table 1: Variables in `cs-training.csv`

| Variable | Description | Type |
|---|---|---|
| `SeriousDlqin2yrs` | **Target.** 1 = 90+ days past due within 2 years | binary |
| `RevolvingUtilizationOfUnsecuredLines` | Credit card and personal line balances divided by their limits | ratio |
| `age` | Age of the borrower in years | integer |
| `NumberOfTime30-59DaysPastDueNotWorse` | Times 30–59 days past due in the last 2 years | count |
| `NumberOfTime60-89DaysPastDueNotWorse` | Times 60–89 days past due in the last 2 years | count |
| `NumberOfTimes90DaysLate` | Times 90+ days past due | count |
| `DebtRatio` | Monthly debt payments and living costs divided by monthly income | ratio |
| `MonthlyIncome` | Monthly income | numeric |
| `NumberOfOpenCreditLinesAndLoans` | Number of open loans and credit lines | count |
| `NumberRealEstateLoansOrLines` | Number of mortgage and real estate loans | count |
| `NumberOfDependents` | Number of dependents, not counting the borrower | count |

## 1.3 Dataset Limitations

- **Unknown context.** Kaggle does not say which lender, country or time
  period the data comes from, so our results may not apply to other
  markets or to today's lending conditions.
- **Strong class imbalance.** Only 6.68% of borrowers are seriously
  delinquent. Accuracy is therefore a misleading measure, and we need
  metrics that focus on the rare class.
- **Missing and invalid values.** `MonthlyIncome` is missing for 19.82% of
  borrowers and `NumberOfDependents` for 2.62%. The late payment columns
  contain the special codes 96 and 98, and some ratios have extreme values.
  These problems are handled in Section 2.
- **Limited and observational data.** The dataset has no information on the
  loan itself (amount, purpose, interest rate) or on employment. Because
  the data is observational, our analysis can show associations but not
  causes.

## 1.4 Project Objectives and Research Questions

Our aim is to understand which borrower characteristics are linked to
serious delinquency and to build a model that can estimate this risk for
new borrowers. We answer three research questions:

- **RQ1:** How does a borrower's past payment history relate to their risk
  of serious delinquency within the next two years?
- **RQ2:** Which financial and demographic characteristics are associated
  with serious delinquency?
- **RQ3:** How accurately can machine learning models predict serious
  delinquency, and which model performs best?

RQ1 and RQ2 describe and test relationships in the data. RQ3 builds on them
by using all characteristics together to predict risk. The final model is
used in a command-line pilot that scores new borrowers.

---

# 2. Data Collection and Preprocessing
<!-- Writer: An | ~1 page -->

## 2.1 Data Collection

[Downloaded from Kaggle, stored as `data/raw/GiveMeSomeCredit.zip`,
unzipped automatically by the script.]

## 2.2 Data Quality Assessment

[Missing `MonthlyIncome` (~20%) and `NumberOfDependents` (~2.6%);
special codes 96/98 in the late payment columns; age = 0;
extreme `RevolvingUtilizationOfUnsecuredLines` values; class imbalance.]

![Figure 1: Data quality problems in the training data](figures/data_quality_problems.png){width=75%}

## 2.3 Data Cleaning and Preprocessing

[Steps: drop row number column and rename columns; remove duplicates;
remove age < 18; codes 96/98 → missing; utilization > 10 → missing;
add `income_missing` flag. Missing values are imputed later inside the
model pipeline to avoid data leakage.
Result: 149,390 borrowers.]

```python
[Short code snippet of the key cleaning step]
```

*Code: `scripts/preprocess.py` → output `data/processed/cs_training_clean.csv`*

![Figure 2: Class balance of the target variable](figures/class_balance.png){width=55%}

---

# 3. RQ1: Payment History and Serious Delinquency
<!-- Writer: Hân | ~1.5 pages -->

## 3.1 Introduction

Past repayment behaviour is an important indicator of credit risk
because lenders can use it to identify borrowers who may struggle
with future repayments.

This research question examines how the frequency and severity of
past late payments relate to serious delinquency within the next
two years.

The analysis uses three payment-history features:
`late_30_59_days`, `late_60_89_days`, and `late_90_days`,
with `delinquent` as the binary outcome variable.

## 3.2 Approach

**Descriptive analysis and visualisation.** Borrowers were grouped
by the number of late payments (0, 1, 2, and 3+). Higher frequencies
were combined into the 3+ category to avoid sparse observations.

Serious delinquency rates were calculated for each frequency group
across the three delay-duration categories. A grouped visualisation
with a common y-axis scale was used in Figure 3 to facilitate
comparisons. Borrowers with zero delays in one category may have
delays in another.

A total of 225 borrowers with incomplete payment histories were
excluded from these comparisons and the regression, leaving 149,165
borrowers. They were retained when calculating the overall
delinquency rate (6.70%).

**Hypothesis testing.** For each delay-duration category, a 4 × 2
contingency table was constructed using four late-payment frequency
groups (0, 1, 2, and 3+) and two serious delinquency outcomes
(0 and 1).

Pearson's Chi-square test of independence was selected because both
variables are categorical. The following hypotheses were tested:

- $H_0$: Late-payment frequency and future serious delinquency
  are independent.
- $H_1$: Late-payment frequency and future serious delinquency
  are associated.

With 3 degrees of freedom and a significance level of
$\alpha = 0.05$, the unadjusted test rejects $H_0$ if
$\chi^2 > 7.815$ or, equivalently, $p < 0.05$.

To examine individual frequency groups, twelve one-vs-rest
Chi-square tests were conducted using 2 × 2 contingency tables
(df = 1, critical value = 3.841). Each frequency group was compared
with all remaining groups combined.

Holm's correction was applied separately to the three global tests
and twelve follow-up tests to control the family-wise error rate.

**Effect size and Chi-square contribution.** Cramér's V was used
to measure the strength of association, since statistical significance
alone does not indicate the magnitude of a relationship.

The percentage contribution of each frequency group to the global
Chi-square statistic was also calculated to identify which groups
accounted for the largest deviations from independence.

**Multiple logistic regression.** Logistic regression was selected
because serious delinquency is a binary outcome. All three original
late-payment counts were included in the same model to account for
overlapping payment histories.

Adjusted odds ratios were calculated to estimate the change in the
odds of serious delinquency associated with one additional late
payment in each delay-duration category, holding the other two
late-payment counts constant.

## 3.3 Analysis

The following code summarizes the main RQ1 analysis pipeline:

```python
df = pd.read_csv(CLEAN_CSV).dropna(subset=["delinquent"])
rates = rate_table(df)
tests, details = chi_square_tests(rates)
odds = logistic_regression(df)
plot_rates(rates, 100 * df["delinquent"].mean())
```

To reproduce all RQ1 results, run the following commands
from the repository root after installing the dependencies:

```bash
pip install -r requirements.txt
python scripts/preprocess.py
python scripts/rq1_analysis.py
```

*Full source code: [rq1_analysis.py](../scripts/rq1_analysis.py).*

*Generated outputs: `report/figures/rq1_rate_by_late_payments.png`
and `report/tables/rq1_*.csv`.*

![Serious delinquency by payment history](figures/rq1_rate_by_late_payments.png)

*Figure 3. Serious delinquency rate by late-payment frequency and delay duration.*

Figure 3 reveals a consistent increase in serious delinquency rates
as late-payment frequency increases across all three delay-duration
categories. All groups with at least one late payment exceed the
overall delinquency rate of 6.70%.

Even a single late payment is associated with substantial differences
in delinquency rates: 15.0% for 30–59 days, 31.0% for 60–89 days,
and 33.7% for 90+ days. Among borrowers with three or more late
payments, these rates reach 39.3%, 58.6%, and 61.7%, respectively.

These patterns suggest that both the frequency and severity of past
late payments are associated with future serious delinquency.

*Table 1: Global tests and adjusted odds ratios (149,165 borrowers)*

| Delay duration | $\chi^2$ | df | Cramér's V | Holm $p$ | Odds ratio |
|:----------|---------:|---:|-----------:|---------:|-----------:|
| 30–59 | 11,467.925 | 3 | 0.277 | < 0.001 | 1.780 |
| 60–89 | 11,596.445 | 3 | 0.279 | < 0.001 | 2.219 |
| 90+   | 18,057.115 | 3 | 0.348 | < 0.001 | 2.465 |

*Sources: [Global Chi-square tests](tables/rq1_chi_square.csv)
and [adjusted odds ratios](tables/rq1_odds_ratios.csv).*

All three global tests and twelve
[one-vs-rest follow-up tests](tables/rq1_chi_square_by_frequency.csv)
rejected independence (Holm-adjusted $p < 0.001$).

Cramér's V indicates that 90+ days late has the strongest association
with serious delinquency (0.348), compared with 30–59 days (0.277)
and 60–89 days (0.279).

The adjusted odds ratios show a similar pattern. Holding the other
two late-payment counts constant, one additional late payment is
associated with a 78.0%, 121.9%, and 146.5% increase in the odds of
serious delinquency for the three delay-duration categories,
respectively.

*Table: Percentage contribution to global Chi-square by late payment frequency.*

| Delay duration | 0 times | 1 time | 2 times | 3+ times |
|---|---:|---:|---:|---:|
| 30–59 days | 12.0% | 16.0% | 25.7% | **46.3%** |
| 60–89 days | 4.5% | **47.6%** | 29.6% | 18.4% |
| 90+ days | 4.9% | 34.4% | 26.1% | **34.5%** |

*Source: [Chi-square contribution by frequency](tables/rq1_chi_square_by_frequency.csv), `contribution_percent` column.*
The largest shares came from 3+ delays at 30–59 days (46.3%) and one delay at 60–89 days (47.6%). At 90+ days, one delay (34.4%) nearly matched 3+ (34.5%). The larger group size (5,232 versus 1,271) offset the lower rate (33.72% versus 61.68%).

## 3.4 Discussion

Payment history appears to be an important indicator of future credit
risk. Across all delay-duration categories, 21.99% of borrowers with
any late payment became seriously delinquent, compared with 2.74%
of those who were never late. This represents an approximately
eightfold difference in observed delinquency rates.

Both the frequency and severity of late payments are associated with
future serious delinquency. However, longer delays do not consistently
correspond to higher observed rates. For example, among borrowers
with two late payments, rates were similar for 60–89 and 90+ days
(50.18% and 49.90%, respectively).

The regression results further suggest that each delay-duration
category provides information about credit risk after accounting
for the other two late-payment counts. However, the regression does not control for other financial or demographic characteristics. Additionally, the excluded borrowers
with incomplete payment histories had a delinquency rate of 60.44%,
which may limit the generalizability of the findings.

Overall, past repayment behaviour is a useful indicator of future
serious delinquency, but the observed associations do not establish
causation.

---

# 4. RQ2: Financial and Demographic Characteristics

## 4.1 Introduction

This research question examines how borrowers' financial and demographic characteristics, including credit utilization, debt ratio,
monthly income, open credit lines, real estate loans, age and number
of dependents are associated with serious delinquency within the
next two years.


## 4.2 Approach

**Descriptive analysis and visualisation.** Borrowers were divided
into quintiles (Q1–Q5), representing five approximately equally sized
groups ordered from the lowest to the highest values. Identical values
were kept together to avoid separating borrowers with the same
characteristics.

Real estate loans and dependents were grouped by counts
(0, 1, 2, and 3+) because they are discrete variables with many
repeated values and zeros.

Serious delinquency rates were calculated for each group using
available observations. Figure 4 uses a common y-axis scale and
the overall delinquency rate of 6.70% as a reference to facilitate
comparisons.

**Hypothesis testing.** Two-sided Mann–Whitney U tests were selected
because several variables have skewed distributions and extreme
values. Unlike a mean-based test, this method compares ranks.

For each characteristic, the following hypotheses were tested:

- $H_0$: The distributions of the characteristic are identical
  between borrowers with and without serious delinquency.
- $H_1$: Values of the characteristic tend to rank differently
  between the two outcome groups.

Holm's correction was applied across the seven tests to control
the family-wise error rate at $\alpha = 0.05$.

**Effect size.** Rank-biserial correlation ($r$) was used to measure
the direction and magnitude of the marginal association. Positive
values indicate higher ranks among seriously delinquent borrowers,
while negative values indicate lower ranks.

**Multiple logistic regression.** Logistic regression was selected
because serious delinquency is a binary outcome. All seven
characteristics were included in the same model to estimate their
adjusted associations.

Credit utilization, debt ratio and monthly income were transformed
using $\log(1+x)$ to reduce right skew while retaining zero values.
All predictors were then standardized to make their units comparable.

Each adjusted odds ratio (OR) represents the change in the odds of
serious delinquency associated with a one-standard-deviation increase
on the fitted scale, holding the other six predictors constant.

The regression was restricted to 119,996 borrowers with complete
observations across all seven predictors.


## 4.3 Analysis

The following code summarizes the main RQ2 analysis pipeline:

```python
df = pd.read_csv(CLEAN_CSV).dropna(subset=["delinquent"])
rates = rate_by_group(df)
tests = mann_whitney_tests(df)
odds = logistic_regression(df)

plot_rates(rates, 100 * df["delinquent"].mean())
plot_odds_ratios(odds, tests)
```

To reproduce all RQ2 results, run the following commands from
the repository root:

```bash
pip install -r requirements.txt
python scripts/preprocess.py
python scripts/rq2_analysis.py
```

*Full source code: [rq2_analysis.py](../scripts/rq2_analysis.py).*

*Generated outputs: `report/figures/rq2_*.png` and
`report/tables/rq2_*.csv`.*

![Serious delinquency rates by financial and demographic characteristics](figures/rq2_rate_by_group.png){width=96%}

*Figure 4. Serious delinquency rates by quintile or count.*

*Source: [Grouped delinquency rates](tables/rq2_rates.csv).*


Figure 4 reveals several distinct patterns across borrowers'
financial and demographic characteristics.

Credit utilization shows the most pronounced increase, with the
delinquency rate rising from 6.95% in Q4 to 20.00% in Q5, nearly
three times the overall rate of 6.70%.

Monthly income and age exhibit consistent downward trends.
Delinquency rates decrease from 9.10% to 4.50% across income
quintiles and from 10.58% to 2.43% across age quintiles.
Conversely, rates increase from 5.88% among borrowers with no
dependents to 9.25% among those with three or more dependents.

Debt ratio, open credit lines and real estate loans exhibit
non-monotonic patterns. The highest delinquency rate for debt
ratio occurs in Q4 (9.91%), while the lowest rates for open
credit lines and real estate loans occur among borrowers with
8–9 credit lines (5.31%) and one real estate loan (5.25%),
respectively.


![Marginal rank correlations and adjusted odds ratios](figures/rq2_odds_ratios.png){width=82%}

*Figure 5. Rank-biserial correlations and adjusted odds ratios
per standard deviation on a logarithmic axis.*
*Sources: [Mann–Whitney U test results](tables/rq2_mann_whitney.csv)
and [adjusted odds ratios](tables/rq2_odds_ratios.csv).*

All seven Mann–Whitney U tests rejected their null hypotheses
(Holm-adjusted $p < 0.001$). However, the magnitude of the
associations varied considerably.

Credit utilization showed the strongest marginal association
($r = 0.558$), followed by age ($r = -0.271$). Median credit
utilization was 83.6% among seriously delinquent borrowers,
compared with 13.3% among non-delinquent borrowers.

Credit utilization also showed the strongest adjusted association
(OR = 2.648), corresponding to 164.8% higher odds of serious
delinquency per standard-deviation increase on the transformed
scale, holding the other predictors constant.

Higher age (OR = 0.822) and monthly income (OR = 0.832)
were associated with lower adjusted odds, while dependents
(OR = 1.093) showed a positive adjusted association.

Notably, debt ratio, open credit lines and real estate loans
changed association direction between the marginal rank analysis
and the adjusted regression.


## 4.4 Discussion

Credit utilization emerged as the most strongly associated
characteristic in both the marginal and adjusted analyses.
High utilization may reflect limited remaining borrowing capacity,
making it a useful indicator of potential financial pressure.

Age and monthly income showed consistent negative associations,
while a higher number of dependents was associated with greater
credit risk. These findings suggest that both financial resources
and household characteristics provide relevant information for
credit risk assessment.

However, the direction reversals observed for debt ratio, open
credit lines and real estate loans demonstrate that marginal
associations may differ from adjusted associations. Shared
information among predictors, differences in analysis samples
and nonlinear relationships may contribute to these discrepancies.

The logistic regression assumes a linear relationship between
each fitted predictor and the log-odds of serious delinquency,
which may not fully capture the non-monotonic patterns observed
in Figure 4.

Furthermore, the regression excludes borrowers with missing
predictors and does not control for past payment history.
Delinquency rates differed between borrowers with missing and
reported income (5.66% versus 6.95%), potentially limiting the
generalizability of the results.

Overall, credit utilization demonstrated the strongest association
with future serious delinquency among the seven characteristics
examined. These observational associations do not establish causation.

---

# 5. RQ3: Predicting Serious Delinquency
<!-- Writers: Chi (5.1–5.4), Hiếu (5.5) | ~2.5 pages -->

## 5.1 Introduction

[Why prediction matters for lending decisions. Features used: 11 features
including `income_missing`.]

## 5.2 Approach

[Models: logistic regression, random forest, gradient boosting, and why
each was chosen. 80/20 stratified split; 5-fold cross-validation;
imputation inside the pipeline; no class weights; threshold chosen by F1
on out-of-fold predictions. Metrics: ROC-AUC, PR-AUC, Brier score,
precision, recall, F1. Explain why accuracy is not used.]

## 5.3 Analysis

```python
[Short code snippet of the model pipelines]
```

*Code: `scripts/rq3_models.py` → output `models/credit_model.joblib`*

Table 2: Model performance on the test set (from `tables/rq3_test_results.csv`)

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Random forest | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Gradient boosting | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

![Figure 6: ROC and precision-recall curves](figures/rq3_roc_pr_curves.png){width=90%}

![Figure 7: SHAP values of the final model](figures/rq3_shap_beeswarm.png){width=75%}

## 5.4 Discussion

[Best model and why; confusion matrix interpretation; main features from
SHAP; limitations: class imbalance, small gap between models,
possible overfitting.]

## 5.5 Pilot

[Purpose: command-line tool that scores one borrower or a CSV file.
Workflow: input → validation → saved model → probability, risk grade,
suggested decision, top 3 reasons (SHAP).]

```bash
python scripts/predict.py --utilization 0.8 --age 35 --late-30-59 2 --late-60-89 0 --late-90 0 --debt-ratio 0.4 --income 4000 --open-lines 6 --real-estate 1 --dependents 2
```

```text
[Example output]
```

*Code: `scripts/predict.py` | Tests: `tests/test_predict.py`*

---

# 6. Conclusion
<!-- Writer: Chi | ~1 page -->

## 6.1 Key Findings

[One answer each for RQ1, RQ2 and RQ3.]

## 6.2 Limitations

[Dataset, analysis, modelling and pilot limitations.]

## 6.3 Future Improvements

[Realistic extensions.]

---

# 7. Data Science Life Cycle Reflection
<!-- Writer: Hiếu | ~1 page -->

| Stage | What we did | Files |
|---|---|---|
| 1. Problem Understanding | [ ] | `README.md` |
| 2. Data Collection | [ ] | `data/README.md` |
| 3. Data Preprocessing | [ ] | `scripts/preprocess.py` |
| 4. Data Analysis | [ ] | `scripts/rq1_analysis.py`, `scripts/rq2_analysis.py` |
| 5. Data Modelling | [ ] | `scripts/rq3_models.py` |
| 6. Model Deployment | [ ] | `scripts/predict.py`, `app/app.py` |

[Explain how the output of each stage supported the next stage.]

<!-- END OF MAIN REPORT -->

---

# 8. Team Information and Contribution Statement
<!-- Writer: Chi | max 1 page -->

**Team Leader:** [Name]

| Team Member | Role | Responsibilities | Contributions |
|---|---|---|---|
| Hoàng Thanh An | Data Collection and Preprocessing | [ ] | [ ] |
| Đặng Gia Hân | Data Analysis | [ ] | [ ] |
| Nguyễn Thị Diệp Chi | Data Modelling | [ ] | [ ] |
| Nguyễn Duy Hiếu | Model Deployment | [ ] | [ ] |

[Contribution issues, if any, including members not contributing to GitHub.]

---

# 9. References
<!-- max 1 page -->

[Kaggle dataset; pandas; scikit-learn; statsmodels; SciPy; SHAP;
Streamlit; other sources, in one consistent citation style.]
Kaggle. (2011). *Give Me Some Credit* [Data set]. https://www.kaggle.com/competitions/GiveMeSomeCredit/data
---

# 11. Appendix
<!-- optional | max 1 page -->

![Figure A1: Calibration of the three models](figures/rq3_calibration.png){width=70%}

![Figure A2: SHAP feature importance](figures/rq3_shap_importance.png){width=70%}

[Cross-validation results from `tables/rq3_cv_results.csv`.]

---

