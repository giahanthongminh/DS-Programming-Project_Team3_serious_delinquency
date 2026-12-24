# Credit Risk Assessment: Predicting Serious Delinquency

**Course:** DATA2010 – Data Science Programming  
**Team:** Team 3-1  
**Team Leader:** Đặng Gia Hân 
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
The data was downloaded from Kaggle and is stored unchanged in the repository
as `data/raw/GiveMeSomeCredit.zip`. The preprocessing script unzips it
automatically, so no manual step is needed. We drop the row number column and
give the variables shorter names, for example `credit_utilization` instead of
`RevolvingUtilizationOfUnsecuredLines`.
## 2.2 Data Quality Assessment
We checked the 150,000 raw records for missing values, duplicates and
impossible values. Figure 1 shows that missing monthly income is by far the
largest problem, affecting almost one in five borrowers. The other problems
each affect less than 3% of the records.

![Figure 1: Data quality problems in the training data](figures/data_quality_problems.png){width=65%}

## 2.3 Data Cleaning and Preprocessing
The [Preprocess Script](../scripts/preprocess.py) handled cleaning and preprocessing steps. Table 2 shows how each problem was handled. We removed only records that were
clearly wrong or repeated. Other invalid values were marked as missing, so
that the rest of the borrower's information could still be used.

Table 2: Data quality problems and how they were handled

| Problem | Rows | Treatment |
|----------------------|---------|------------------------------------|
| Duplicate rows | 609 | Removed |
| Age below 18 (age = 0) | 1 | Removed |
| Codes 96/98 in the late payment columns | 269 | Set to missing, because they are special codes and not real counts |
| Credit utilization above 10 | 241 | Set to missing, because the value should normally be between 0 and 1 |
| Missing monthly income | 29,731 | Kept, and marked with a new `income_missing` column |
| Missing dependents | 3,924 | Kept as missing |

Missing values are not filled in at this stage. For RQ3, they are filled with
the training median inside the model pipeline, so that no information from the
test data leaks into the models. Very large debt ratios were left unchanged,
because we could not tell whether they were errors.

The cleaned dataset contains **149,390 borrowers**, 610 fewer than the raw
data. Figure 2 shows that the classes are very imbalanced: only 6.7% of
borrowers are seriously delinquent. This affects how the models are evaluated
in Section 5.

![Figure 2: Class balance after cleaning](figures/class_balance.png)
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
## 5.1 Introduction

RQ1 and RQ2 studied borrower characteristics mostly one at a time. A lender
needs a single number for each applicant: the probability of serious
delinquency. RQ3 asks how accurately machine learning models can estimate it,
and which model performs best. We use the ten borrower characteristics in
Table 1 and the `income_missing` flag from Section 2. 

## 5.2 Approach

We compare three models: **logistic regression**, a simple baseline that is
easy to explain; **random forest**, which averages 200 independent decision
trees; and **gradient boosting**, which builds trees one after another, each
correcting the errors of the previous ones. The two tree models can capture
non-linear effects and interactions. [RQ3 Script](../scripts/rq3_models.py) trains and compares three models that predict serious delinquency, then saves the best one.

The data is split into 80% training and 20% test data, keeping the same
delinquency rate in both. We select the model with the highest ROC-AUC in
5-fold cross-validation on the training data, and use the test set only for
the final evaluation. Missing values are filled with the training median
inside each model pipeline to avoid data leakage.

Only 6.7% of borrowers are delinquent, so a model that flags nobody would
already reach 93.3% accuracy. We therefore use ROC-AUC, PR-AUC, the Brier
score, precision, recall and F1 instead. Borrowers are flagged when their
predicted probability is at least **0.20**, the threshold with the best F1 in
cross-validation. A calibration plot checks whether the probabilities are
realistic, and SHAP values (Lundberg & Lee, 2017) show which features drive
the predictions.

## 5.3 Analysis

Gradient boosting had the best cross-validated ROC-AUC (0.864), ahead of
random forest (0.862) and logistic regression (0.852). Table 3 and Figure 6
show the results on the test set.

Table 3: Model performance on the test set (threshold 0.20)

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.852 | 0.388 | 0.0502 | **0.430** | 0.439 | 0.434 |
| Random forest | 0.863 | 0.403 | 0.0490 | 0.375 | **0.549** | 0.446 |
| **Gradient boosting** | **0.865** | **0.409** | **0.0488** | 0.387 | 0.541 | **0.451** |

![Figure 6: ROC and precision-recall curves on the test set](figures/rq3_roc_pr_curves.png)

Figure 7 compares predicted probabilities with real delinquency rates. All
three models stay close to the diagonal, so their probabilities are realistic.
In the highest-risk group, gradient boosting predicts about 37% and the real
rate is also about 37%.

![Figure 7: Calibration of the three models on the test set](figures/rq3_calibration.png)

Figure 8 shows that credit utilization is by far the most important feature
(0.73), followed by times 30–59 days late (0.31), age (0.24) and times 90+
days late (0.20). Dependents and missing income matter very little.

![Figure 8: SHAP feature importance of the gradient boosting model](figures/rq3_shap_importance.png)
## 5.4 Discussion

Gradient boosting performs best overall and is used in the pilot. However, it
is only slightly better than random forest, and logistic regression is just
0.013 ROC-AUC lower while being easier to explain.

On the test set, the final model finds 1,084 of the 2,002 delinquent borrowers
(54.1%). Of the borrowers it flags, 38.7% are truly delinquent, almost six
times the average rate of 6.7%. It still misses 918 delinquent borrowers and
wrongly flags 1,720 others, so it should support human decisions, not replace
them. The important features agree with RQ1 and RQ2: late payments and high
credit utilization raise the predicted risk, while older age mostly lowers it
(Figure A1).

There are three main limitations. The threshold maximises F1 and does not
consider the real costs of errors to a lender. All results come from one
dataset with an unknown time period. SHAP explains what the model uses, not
what causes delinquency.

## 5.5 Pilot
The [pilot](../scripts/predict.py) is a command-line program that uses the saved
model to score one borrower or a whole CSV file. It returns the probability of
serious delinquency, a risk grade (Low under 5%, Medium, High from 20%) and a
suggested decision. For a single borrower, it also gives the three main reasons.

For example, a 35-year-old borrower who uses 80% of their credit limit and has
been 30–59 days late twice gets a probability of **21.6%**, a **High** risk
grade and the suggestion "Review carefully". For the 101,503 borrowers in the
Kaggle test file, the pilot grades 69.7% as Low, 21.0% as Medium and 9.3% as
High risk.

# 6. Conclusion
## 6.1 Key Findings

- **RQ1:** Past late payments are strongly associated with serious
  delinquency. Only 4.6% of borrowers who had never been 90+ days late became
  seriously delinquent, compared with 61.7% of those who had been 90+ days
  late three or more times.
- **RQ2:** Credit utilization has the strongest association among the
  financial and demographic characteristics (odds ratio 2.65 per standard
  deviation). Older borrowers have lower risk: the rate falls from 10.6% in
  the youngest fifth of borrowers to 2.4% in the oldest fifth.
- **RQ3:** Gradient boosting performed best, with a test ROC-AUC of 0.865,
  but only slightly better than random forest (0.863). At the 0.20 threshold,
  it finds 54.1% of delinquent borrowers, and 38.7% of the borrowers it flags
  are truly delinquent.

Overall, repayment history and credit utilization are the clearest warning
signs, and they are also among the most important features in the final model.

## 6.2 Limitations

- The lender, country and time period of the data are unknown, so the results
  may not apply to other borrowers.
- The analysis shows associations, not causes.
- The logistic regression in RQ2 used only the 119,996 borrowers with complete
  data, out of 149,390.
- The final model misses 45.9% of delinquent borrowers, so the pilot can only
  support a loan officer's decision, not replace it.

## 6.3 Future Improvements
- Test the model on newer data from a known lender.
- Choose the threshold from the real costs of missed delinquent borrowers and
  false alarms, instead of F1.
- Check whether the model treats age groups fairly, because age is one of its
  most important features.
- Add information about the loan, such as its amount, purpose and interest rate.

# 7. Data Science Life Cycle Reflection

The project followed the six stages of the Data Science Life Cycle. Each stage
produced an output that the next stages used.

| Stage | What we did | Output |
|----------------|--------------------------------|---------------------|
| 1. Identifying Problems and Understanding Business | Defined serious delinquency as the problem and set three research questions | RQ1, RQ2, RQ3 |
| 2. Data Collection | Downloaded the Kaggle dataset and documented its source and variables | [Dataset](../data/raw/GiveMeSomeCredit.zip), [README](../data/README.md) |
| 3. Data Preprocessing | Removed duplicates and invalid records, and marked invalid values as missing | Cleaned data (149,390 borrowers) |
| 4. Data Analysis | Used statistical tests and logistic regression for RQ1 and RQ2 | Figures and tables for RQ1 and RQ2 |
| 5. Data Modelling | Compared three models, chose a threshold and explained the final model with SHAP | `models/credit_model.joblib` (created by [RQ3 Script](../scripts/rq3_models.py) |
| 6. Model Deployment | Built a command-line pilot and a Streamlit app that use the saved model | [pilot](../scripts/predict.py), [Streamlit app](../app/app.py) |

The stages are closely connected. The research questions determined which
variables and methods we used. The quality checks in stage 3 showed that many
incomes were missing, so we added the `income_missing` feature, which the
models use in stage 5. The class imbalance found in the data is the reason we
did not evaluate the models with accuracy and chose a threshold of 0.20 instead
of 0.50. The features highlighted in stage 4, such as late payments and credit
utilization, were also important in the final model. Finally, the pilot and the
app load the same saved model, so they give the same predictions.

The whole process is reproducible. [run_all Script](../scripts/run_all.py) runs stages 3 to 5 and the
pilot in order, and `generate_report.py` also creates this report.

# 8. Team Information and Contribution Statement

**Team Leader:** Đặng Gia Hân

| Team Member | Role | Responsibilities | Contributions |
|-----------|-----------|----------------------|----------------------|
| Hoàng Thanh An | Data Collection and Preprocessing | Dataset documentation, data quality checks, [cleaning rules](../scripts/preprocess.py) | Reviewed and tested the cleaning script; checked the cleaning rules against the report |
| Đặng Gia Hân | Data Analysis | Statistical analysis, figures and tables for [RQ1](../scripts/rq1_analysis.py) and [RQ2](../scripts/rq2_analysis.py) | Uploaded the original dataset to the team repository. Reviewed the RQ1 and RQ2 analysis and checked the results |
| Nguyễn Thị Diệp Chi | Data Modelling | Model training, comparison and explanation for [RQ3](../scripts/rq3_models.py) | Reviewed the three models and checked the evaluation results |
| Nguyễn Duy Hiếu | Model Deployment | Prediction pilot, Streamlit app, tests and [Orchestration](../scripts/run_all.py) | Prepared the first version of the project code, including the pilot, app and tests |

# 9. Individual Reflections

# 10. References
<!-- max 1 page -->

Kaggle. (2011). *Give Me Some Credit* [Data set]. https://www.kaggle.com/competitions/GiveMeSomeCredit/data

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774.


# 11. Appendix {.page-break}

![Figure A1: SHAP values for 2,000 test borrowers (right = higher risk)](figures/rq3_shap_beeswarm.png)


---

