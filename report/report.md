# Credit Risk Assessment: Predicting Serious Delinquency

**Course:** DATA2010 – Data Science Programming  
**Team:** Team 3-1  
**Team Leader:** [Name]  
**Team Members:** Đặng Gia Hân, Hoàng Thanh An, Nguyễn Thị Diệp Chi, Nguyễn Duy Hiếu
**GitHub Repository:** [Insert GitHub URL]  
**Reproduce this report:** `python generate_report.py`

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
--- 

# 3. RQ1: Payment History and Serious Delinquency

## 3.1 Introduction

A single long delay may signal as much risk as several shorter delays. To help lenders distinguish these histories, we compared serious delinquency within two years (`delinquent`) across three past payment counts (`late_30_59_days`, `late_60_89_days` and `late_90_days`).

## 3.2 Approach

**Descriptive analysis.** We grouped counts into 0, 1, 2 and 3+ within each delay-duration category to pool rare higher counts. A borrower with zero delays in one category could have delays in another. We used 149,165 complete histories for comparisons and retained all 149,390 borrowers for the overall rate (6.70%).

**Hypothesis testing.** For each delay-duration category, Pearson’s $\chi^2$ test assessed whether the proportion of borrowers who became seriously delinquent was the same across all four frequency groups ($H_0$) or differed in at least one group ($H_1$). Each follow-up test compared one group with the other three combined. To limit false positives, we applied Holm’s correction separately to the three overall tests and the twelve follow-up tests at the 5% level.

**Regression.** We modelled the binary outcome using logistic regression with all three original counts. Each odds ratio (OR) compares borrowers one delay apart in one delay-duration category, holding the other two counts fixed.

## 3.3 Analysis

Run these commands from the repository root to reproduce [RQ1](../scripts/rq1_analysis.py) and [RQ2](../scripts/rq2_analysis.py).

```bash
python -m pip install -r requirements.txt
python scripts/preprocess.py
python scripts/rq1_analysis.py
python scripts/rq2_analysis.py
```

![](figures/rq1_rate_by_late_payments.png){width=100%}

Figure 3. [Two-year delinquency rates](tables/rq1_rates.csv) by delay frequency on a common scale.

\newpage

Figure 3 shows that the delinquency rate rose in all three delay durations. Borrowers with one 90+ day delay had a higher observed rate (33.7%) than those with two 30–59 day delays (26.5%). Within the 90+ day band, the rate reached 61.7% for three or more delays.

Table 1. [Overall tests](tables/rq1_chi_square.csv) and [adjusted odds ratios](tables/rq1_odds_ratios.csv) per additional delay.

| Days late | $\chi^2$ | df | Cramér’s V | Holm $p$ | Adjusted OR |
|:-----------|----------:|---:|-----------:|---------:|------------:|
| 30–59 | 11,467.925 | 3 | 0.277 | < 0.001 | 1.780 |
| 60–89 | 11,596.445 | 3 | 0.279 | < 0.001 | 2.219 |
| 90+ | 18,057.115 | 3 | 0.348 | < 0.001 | 2.465 |

All three overall tests and all twelve [follow-up tests](tables/rq1_chi_square_by_frequency.csv) rejected independence (Holm-adjusted $p < 0.001$). Cramér’s V measures the strength of this association. It was highest for delays of 90+ days (0.348). Each additional delay of this duration was associated with 2.465 times the odds of serious delinquency, holding the other delay counts fixed.

Table 2. [Share of each band’s total $\chi^2$](tables/rq1_chi_square_by_frequency.csv) by number of late payments.

| Days late | 0 delays | 1 delay | 2 delays | 3+ delays |
|:-----------|---------:|--------:|---------:|----------:|
| 30–59 | 12.0% | 16.0% | 25.7% | **46.3%** |
| 60–89 | 4.5% | **47.6%** | 29.6% | 18.4% |
| 90+ | 4.9% | 34.4% | 26.1% | **34.5%** |

Table 2 shows how much each group contributed to the difference between observed counts and those expected under independence. For delays of 90+ days, the contributions of the one-delay and 3+ groups were nearly equal (34.4% and 34.5%). The one-delay group had a lower delinquency rate (33.72% versus 61.68%) but contained over four times as many borrowers (5,232 versus 1,271).

## 3.4 Discussion

Among borrowers with complete histories, 21.99% of those with any late payment became seriously delinquent, about eight times the rate among those who were never late (2.74%). Frequency showed a consistent pattern. Severity was less clear for two delays, where rates were similar for 60–89 and 90+ days (50.18% and 49.90%).

These comparisons involve overlapping groups as borrowers could appear in several duration categories. The regression accounts for this overlap but omits age and income. The excluded borrowers had a delinquency rate of 60.44%, so the results may not apply to borrowers with incomplete payment histories.

# 4. RQ2: Financial and Demographic Characteristics

## 4.1 Introduction

This research question examines how borrowers’ financial and demographic characteristics, including credit utilization, debt ratio, monthly income, open credit lines, real estate loans, age and number of dependents are associated with serious delinquency within the next two years.
## 4.2 Approach

**Descriptive analysis.** We grouped credit utilization, debt ratio, monthly income, open credit lines and age into quintiles from lowest to highest. Tied values stayed together, so group sizes varied. Many borrowers had no real estate loans or no dependents, so we grouped these counts as 0, 1, 2 or 3+. Figure 4 uses the same scale for all seven characteristics.

**Hypothesis testing.** For each characteristic, a two-sided Mann–Whitney U test compared borrowers who became seriously delinquent with those who did not. Ranks limit the influence of extreme values. We used all available values for each test and applied Holm’s correction across the seven tests at the 5% level. A positive rank-biserial correlation ($r$) means that borrowers who later became seriously delinquent tended to have higher values. A negative value indicates the reverse.

**Regression.** We fitted all seven predictors in a logistic regression model for the binary outcome using 119,996 complete records. We applied $\log(1+x)$ to utilization, debt ratio and income to reduce the influence of very large values while retaining zeros. We standardized each predictor so that its OR represents a one-standard-deviation (SD) increase after any transformation, holding the other six predictors fixed.

## 4.3 Analysis

The [RQ2 script](../scripts/rq2_analysis.py) in Section 3.3 generates both figures and the three linked tables.

![](figures/rq2_rate_by_group.png){width=100%}

Figure 4. [Delinquency rates](tables/rq2_rates.csv) by quintile (blue) or count (green).

The largest difference between adjacent quintiles was in credit utilization. The delinquency rate rose from 6.95% in Q4 to 20.00% in Q5, which is nearly three times the overall rate.

Rates fell steadily from the lowest to highest quintiles of age (10.58% to 2.43%) and income (9.10% to 4.50%). They rose from 5.88% for borrowers with no dependents to 9.25% for those with three or more.

![](figures/rq2_odds_ratios.png){width=100%}

Figure 5. [Rank-biserial correlations](tables/rq2_mann_whitney.csv) and [adjusted ORs](tables/rq2_odds_ratios.csv) per SD. The dashed line marks equal odds on the logarithmic scale.

All seven rank tests yielded Holm-adjusted $p < 0.001$, but their effect sizes varied. Credit utilization had the largest absolute rank-biserial correlation ($r=0.558$), followed by age ($r=-0.271$). Median utilization was 83.6% among borrowers who became seriously delinquent and 13.3% among those who did not.

Holding the other six characteristics fixed, a one-SD increase in log-transformed utilization corresponded to 2.648 times the odds of serious delinquency. Higher age (OR 0.822) and income (OR 0.832) remained associated with lower odds.

## 4.4 Discussion

Credit utilization showed the strongest association in both analyses. It captures how much of a borrower’s credit limit is already in use. Two borrowers with the same balance may therefore have very different amounts of credit available.

Debt ratio illustrates why a single OR can obscure the pattern across groups. Its marginal association was weakly positive ($r=0.045$), yet its adjusted OR was 0.838. The observed rate peaked in Q4 (9.91%) and fell in Q5 (5.53%). Open credit lines and real estate loans showed the opposite sign reversal, with rates lowest at 8–9 credit lines and one real estate loan.

A single OR assumes a constant change in log-odds per SD. This can hide changes in direction. For example, delinquency peaked at 9.91% in debt-ratio Q4 and fell to 5.53% in Q5. Rates were lowest for borrowers with 8–9 open credit lines or one real estate loan.

The regression also used a smaller sample than the rank tests. Borrowers with missing income had a lower delinquency rate than those reporting income (5.66% versus 6.95%). Excluding them may limit how well the results apply to all borrowers. The model omits payment history, and neither study establishes causation.

---

# 5. RQ3: Predicting Serious Delinquency
<!-- Writers: Chi (5.1–5.4), Hiếu (5.5) | ~2.5 pages -->

## 5.1 Introduction
RQ1 and RQ2 showed that several borrower characteristics are linked to
serious delinquency, but each was studied separately. A lender needs one
number for each applicant: the probability that this person will become
90+ days past due. RQ3 asks how accurately machine learning models can
estimate this probability, and which model performs best. All models use
the same 11 features: the ten borrower characteristics from Table 1 and the
`income_missing` flag created in Section 2.
## 5.2 Approach
**Models.** We compare three models of increasing flexibility:

- **Logistic regression** is a simple and easy to explain baseline. Each
  feature gets one weight. Income, debt ratio and the other skewed
  features are log-transformed and standardised first.
- **Random forest** averages 200 decision trees, each trained on a random
  sample of the data. It can capture non-linear effects and interactions
  between features. Each leaf needs at least 20 borrowers to limit
  overfitting.
- **Gradient boosting** (`HistGradientBoostingClassifier`) builds up to
  300 trees one after another. Each new tree corrects the errors of the
  trees before it. A small learning rate (0.05) makes the model learn
  slowly and reduces overfitting.

**Training and validation.** The cleaned data is split into a training set
(80%, 119,512 borrowers) and a test set (20%, 29,878 borrowers). The split
is stratified, so both sets keep the 6.70% delinquency rate. It uses
`random_state=42`, so the results are identical on every run. The models
are compared with 5-fold stratified cross-validation on the training set,
and the model with the highest mean ROC-AUC is selected. The test set is
used only once, at the end.

**Avoiding data leakage.** Missing values are filled with the median
inside each model pipeline. The median is therefore learned from the
training folds only, and no information from the validation or test data
enters the model.

**Class imbalance and threshold.** Only 6.7% of borrowers are delinquent.
A model that predicts "not delinquent" for everyone would reach 93.3%
accuracy but find no risky borrowers, so we do not use accuracy. We also
do not reweight the classes, because this would make the predicted
probabilities too high, and the pilot needs realistic probabilities.
Instead, we choose the decision threshold that gives the highest F1 score
on the out-of-fold training predictions. This gives a threshold of
**0.20**.

**Metrics.**

- **ROC-AUC:** how well the model ranks risky borrowers above safe ones.
- **PR-AUC:** how well the model finds the rare delinquent class.
- **Brier score:** the error of the predicted probabilities. Lower is
  better.
- **Precision and recall at the 0.20 threshold:** how many flagged
  borrowers are truly delinquent, and how many delinquent borrowers are
  flagged.

**Explanation.** We use SHAP values (Lundberg & Lee, 2017) on 2,000 test
borrowers to show which features drive the final model's predictions.

## 5.3 Analysis
*Code: `scripts/rq3_models.py` → output `models/credit_model.joblib`*

Table 3: Model performance on the test set 
| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.852 | 0.388 | 0.0502 | **0.430** | 0.439 | 0.434 |
| Random forest | 0.863 | 0.403 | 0.0490 | 0.375 | **0.549** | 0.446 |
| **Gradient boosting** | **0.865** | **0.409** | **0.0488** | 0.387 | 0.541 | **0.451** |

![Figure 6: ROC and precision-recall curves of the three models on the test set](figures/rq3_roc_pr_curves.png){width=90%}

Table 4: Confusion matrix of the gradient boosting model on the test set
| | Predicted not delinquent | Predicted delinquent |
|---|---|---|
| **Actually not delinquent** | 26,156 | 1,720 |
| **Actually delinquent** | 918 | 1,084 |
![Figure 7: SHAP values of the gradient boosting model for 2,000 test borrowers](figures/rq3_shap_beeswarm.png){width=75%}

The most important feature is credit utilization (mean |SHAP| = 0.727),
followed by times 30–59 days late (0.311), age (0.245) and times 90+ days
late (0.204). Monthly income (0.076), dependents (0.019) and the
`income_missing` flag (0.013) matter least.
## 5.4 Discussion
**Best model.** Gradient boosting is the best model on almost every
metric. It has the highest ROC-AUC, PR-AUC and F1 and the lowest Brier
score, so it is used in the pilot. The gap to random forest is very small
(0.002 ROC-AUC). It is also similar to the spread between the
cross-validation folds, so the two tree models perform about equally well.
Logistic regression is only about 0.013 ROC-AUC lower and is much easier
to explain. The flexible models therefore give a real but modest
improvement.

**What the numbers mean in practice.** At the 0.20 threshold, the model
flags 9.4% of test borrowers. It finds 1,084 of the 2,002 delinquent
borrowers (recall 54.1%). About 2 out of 5 flagged borrowers are truly
delinquent (precision 38.7%). This is almost six times the base rate of
6.7%, but 918 delinquent borrowers are still missed and 1,720 safe
borrowers are flagged. The Brier score of 0.0488 is lower than 0.0625,
the score of always predicting the average rate, so the probabilities are
informative. Logistic regression has higher precision only because it
flags fewer borrowers (6.8%), which also lowers its recall.

**Consistency with RQ1 and RQ2.** SHAP confirms the earlier findings.
Past late payments and high credit utilization push the predicted risk up
the most, and older age pushes it down. Income adds little once these
features are known.

**Limitations.**

- PR-AUC is only about 0.41, so the model is far from perfect at finding
  the rare delinquent class.
- The threshold of 0.20 maximises F1, which treats a missed delinquent
  borrower and a false alarm as equally costly. A real lender would set
  the threshold from its own costs.
- The cross-validation and test results are very close, so we see no sign
  of overfitting. However, all results come from one dataset with an
  unknown time period, so performance on new borrowers is not guaranteed.
- SHAP explains what the model uses, not what causes delinquency.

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

Kaggle. (2011). *Give Me Some Credit* [Data set]. https://www.kaggle.com/competitions/GiveMeSomeCredit/data

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774.
---

# 11. Appendix
<!-- optional | max 1 page -->

![Figure A1: Calibration of the three models](figures/rq3_calibration.png){width=70%}

![Figure A2: SHAP feature importance](figures/rq3_shap_importance.png){width=70%}

[Cross-validation results from `tables/rq3_cv_results.csv`.]

---

