<h1 align="center">Credit Risk Assessment: Predicting Serious Delinquency</h1>

<div align="left">

**Course:** DATA2010 – Data Science Programming &nbsp;&nbsp;&nbsp;&nbsp; **Team:** 3-1

**Team Members:** Đặng Gia Hân (Team Leader), Hoàng Thanh An, Nguyễn Thị Diệp Chi, Nguyễn Duy Hiếu

**GitHub Repository:** [HERE](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency)
</div>

# 1. Introduction

## 1.1 Background and Motivation

When approving a loan, lenders face the risk that borrowers may fail to repay on time. Borrowers who become 90 or more days past due, defined as *serious delinquency* in this report, are at high risk of default. This can cause financial losses for lenders and damage borrowers' credit records and future access to credit. Therefore, assessing credit risk before approval is essential.

Credit risk assessment is a typical data science application. By analysing borrowers' repayment history, income and existing debt, lenders can identify factors associated with serious delinquency and predict its likelihood. This supports faster, more consistent lending decisions and helps identify borrowers who may need early support. This project applies the full Data Science Life Cycle, from data cleaning to a prediction pilot, using real anonymised borrower data.

## 1.2 Dataset Overview

This project uses the **Give Me Some Credit** dataset from a 2011 Kaggle competition (Kaggle, 2011), under its competition rules. The training file, `cs-training.csv`, contains **150,000 borrowers** and **11 variables**: one target and ten borrower characteristics (Table 1). An unnamed row-number column is removed.

The test file, `cs-test.csv`, contains **101,503 borrowers** without target values, so it is used only for the prediction pilot, not model evaluation. Full metadata is provided in `data/README.md`.

The target, `SeriousDlqin2yrs`, indicates whether a borrower became 90+ days past due within two years. This applies to **10,026 borrowers (6.68%)**.

<p align="center" style="font-size: 0.9em; margin-bottom: 4px;"><strong>Table 1:</strong> Variables in <code>cs-training.csv</code></p>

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

- **Unknown context:** Kaggle provides no information about the lender, country or period, limiting the generalisability of our findings.
- **Class imbalance:** Only 6.68% of borrowers are seriously delinquent, making accuracy misleading and requiring metrics focused on the minority class.
- **Missing and invalid values:** `MonthlyIncome` and `NumberOfDependents` have 19.82% and 2.62% missing values, respectively. Late payment columns contain special codes (96 and 98), while some ratios have extreme values. These are addressed in Section 2.
- **Limited observational data:** Loan details (amount, purpose, interest rate) and employment information are unavailable. Therefore, findings show associations, not causation.

## 1.4 Project Objectives and Research Questions

This project aims to identify borrower characteristics associated with serious delinquency and develop a model to predict this risk for new borrowers. We address three research questions:

- **RQ1:** How does past payment history relate to the risk of serious delinquency within two years?
- **RQ2:** Which financial and demographic characteristics are associated with serious delinquency?
- **RQ3:** How accurately can machine learning models predict serious delinquency, and which performs best?

RQ1 and RQ2 examine relationships in the data, while RQ3 combines borrower characteristics to predict risk. The final model is deployed in a command-line pilot to score new borrowers.


# 2. Data Collection and Preprocessing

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

<div style="width: 100%; text-align: center; margin: 12px 0;">
  <img src="figures/data_quality_problems.png" alt="Data quality problems in the training data" style="display: block; width: 75%; height: auto; margin: 0 auto;" />
  <p style="font-size: 0.9em; margin-top: 6px; margin-bottom: 0; text-align: center;"><strong>Figure 1:</strong> Data quality problems in the training data</p>
</div>

## 2.3 Data Cleaning and Preprocessing
The [Preprocess Script](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/preprocess.py) handled cleaning and preprocessing steps. Table 2 shows how each problem was handled. We removed only records that were
clearly wrong or repeated. Other invalid values were marked as missing, so
that the rest of the borrower's information could still be used.

<p align="center" style="font-size: 0.9em; margin-bottom: 4px;"><strong>Table 2:</strong> Data quality problems and how they were handled</p>

| Problem | Rows | Treatment |
|----------------------|---------|------------------------------------|
| Duplicate rows | 609 | Removed |
| Age below 18 (age = 0) | 1 | Removed |
| Codes 96/98 in the late payment columns | 269 | Set to missing, because they are special codes and not real counts |
| Credit utilization above 10 | 241 | Set to missing, because the value should normally be between 0 and 1 |
| Missing monthly income | 29,731 | Kept, and marked with a new `income_missing` column |
| Missing dependents | 3,924 | Kept as missing |

<div style="float: right; width: 35%; margin-left: 16px; margin-bottom: 8px; text-align: center; break-inside: avoid; page-break-inside: avoid;">
  <img src="figures/class_balance.png" alt="Class balance after cleaning" style="width: 100%; height: auto;" />
  <div style="font-size: 0.85em; margin-top: 4px;"><strong>Figure 2:</strong> Class balance after cleaning</div>
</div>

Missing values are not filled in at this stage. For RQ3, they are filled with
the training median inside the model pipeline, so that no information from the
test data leaks into the models. Very large debt ratios were left unchanged,
because we could not tell whether they were errors.

The cleaned dataset contains **149,390 borrowers**, 610 fewer than the raw
data. Figure 2 shows that the classes are very imbalanced: only 6.7% of
borrowers are seriously delinquent. This affects how the models are evaluated
in Section 5.

<div style="clear: both;"></div>

# 3. RQ1: Payment History and Serious Delinquency

## 3.1 Introduction

A single long delay may signal as much risk as several shorter delays. To help lenders distinguish these histories, we compared serious delinquency within two years (`delinquent`) across three past payment counts (`late_30_59_days`, `late_60_89_days` and `late_90_days`).

## 3.2 Approach

**Descriptive analysis.** We grouped counts into 0, 1, 2 and 3+ within each delay-duration category to pool rare higher counts. A borrower with zero delays in one category could have delays in another. We used 149,165 complete histories for comparisons and retained all 149,390 borrowers for the overall rate (6.70%).

**Hypothesis testing.** For each delay-duration category, Pearson’s $\chi^2$ test assessed whether the proportion of borrowers who became seriously delinquent was the same across all four frequency groups ($H_0$) or differed in at least one group ($H_1$). Each follow-up test compared one group with the other three combined. To limit false positives, we applied Holm’s correction separately to the three overall tests and the twelve follow-up tests at the 5% level.

**Regression.** We modelled the binary outcome using logistic regression with all three original counts. Each odds ratio (OR) compares borrowers one delay apart in one delay-duration category, holding the other two counts fixed.

## 3.3 Analysis
![**Figure 3**: Two-year delinquency rates by delay frequency on a common scale.](figures/rq1_rate_by_late_payments.png){width=100%}

<div style="float: right; width: 55%; margin-left: 16px; margin-bottom: 10px; font-size: 0.85em; line-height: 1.3;">

<div style="break-inside: avoid; page-break-inside: avoid;">
<p style="margin-top: 0; margin-bottom: 3px;"><strong>Table 3.</strong> Overall Tests and Adjusted Odds Ratios</p>
<div style="margin-bottom: 6px;">[Overall tests](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/report/tables/rq1_chi_square.csv) and [adjusted odds ratios](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/report/tables/rq1_odds_ratios.csv) per additional delay.</div>

| Days late | $\chi^2$ | df | Cramér’s V | Holm $p$ | Adjusted OR |
|:---|---:|:---|---:|:---|---:|
| <span style="white-space: nowrap;">30–59</span> | <span style="white-space: nowrap;">11,467.925</span> | 3 | 0.277 | <span style="white-space: nowrap;">< 0.001</span> | 1.780 |
| <span style="white-space: nowrap;">60–89</span> | <span style="white-space: nowrap;">11,596.445</span> | 3 | 0.279 | <span style="white-space: nowrap;">< 0.001</span> | 2.219 |
| <span style="white-space: nowrap;">90+</span> | <span style="white-space: nowrap;">18,057.115</span> | 3 | 0.348 | <span style="white-space: nowrap;">< 0.001</span> | 2.465 |
</div>

<div style="break-inside: avoid; page-break-inside: avoid; margin-top: 16px;">
<p style="margin-top: 0; margin-bottom: 3px;"><strong>Table 4.</strong> Share of Each Band’s Total $\chi^2$</p>
<div style="margin-bottom: 6px;">[Share of each band’s total $\chi^2$](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/report/tables/rq1_chi_square_by_frequency.csv) by number of late payments.</div>

| Days late | 0 delays | 1 delay | 2 delays | 3+ delays |
|:---|---:|---:|---:|---:|
| <span style="white-space: nowrap;">30–59</span> | 12.0% | 16.0% | 25.7% | **46.3%** |
| <span style="white-space: nowrap;">60–89</span> | 4.5% | **47.6%** | 29.6% | 18.4% |
| <span style="white-space: nowrap;">90+</span> | 4.9% | 34.4% | 26.1% | **34.5%** |
</div>

</div>

Figure 3 shows that the delinquency rate rose in all three delay durations. Borrowers with one 90+ day delay had a higher observed rate (33.7%) than those with two 30–59 day delays (26.5%). Within the 90+ day band, the rate reached 61.7% for three or more delays.

All three overall tests and all twelve [follow-up tests](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/report/tables/rq1_chi_square_by_frequency.csv) rejected independence (Holm-adjusted $p < 0.001$). Cramér’s V measures the strength of this association. It was highest for delays of 90+ days (0.348). Each additional delay of this duration was associated with 2.465 times the odds of serious delinquency, holding the other delay counts fixed.

Table 4 shows how much each group contributed to the difference between observed counts and those expected under independence. For delays of 90+ days, the contributions of the one-delay and 3+ groups were nearly equal (34.4% and 34.5%). The one-delay group had a lower delinquency rate (33.72% versus 61.68%) but contained over four times as many borrowers (5,232 versus 1,271).

<div style="clear: both;"></div>

## 3.4 Discussion

Among borrowers with complete histories, 21.99% of those with any late payment became seriously delinquent, about eight times the rate among those who were never late (2.74%). Frequency showed a consistent pattern. Severity was less clear for two delays, where rates were similar for 60–89 and 90+ days (50.18% and 49.90%).

These comparisons involve overlapping groups as borrowers could appear in several duration categories. The regression accounts for this overlap but omits age and income. The excluded borrowers had a delinquency rate of 60.44%, so the results may not apply to borrowers with incomplete payment histories.

# 4. RQ2: Financial and Demographic Characteristics

## 4.1 Introduction

This research question examines how borrowers’ financial and demographic characteristics, including credit utilization, debt ratio, monthly income, open credit lines, real estate loans, age and number of dependents are associated with serious delinquency within the next two years.

## 4.2 Approach

**Descriptive analysis.** We grouped five continuous variables into quintiles, keeping tied values together. Real estate loans and dependents were grouped as 0, 1, 2 or 3+. Figure 4 uses a consistent scale across all seven characteristics.

**Hypothesis testing.** Two-sided Mann–Whitney U tests compared delinquent and non-delinquent borrowers using available values. Holm’s correction was applied at the 5% level. Rank-biserial correlation ($r$) indicates the direction of differences: positive means higher values among delinquent borrowers.

**Regression.** We fitted logistic regression using seven predictors and 119,996 complete records. Utilization, debt ratio and income were transformed using $\log(1+x)$. All predictors were standardized, so each OR represents a one-SD increase, holding the other six predictors constant.

## 4.3 Analysis

The [RQ2 script](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/rq2_analysis.py) in Section 3.3 generates both figures and the three linked tables.

![](figures/rq2_rate_by_group.png){width=100%}

<p align="center"><strong>Figure 4.</strong> <a href="https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/report/tables/rq2_rates.csv">Delinquency rates</a> by quintile (blue) or count (green).</p>

The largest difference between adjacent quintiles was in credit utilization. The delinquency rate rose from 6.95% in Q4 to 20.00% in Q5, which is nearly three times the overall rate.

Rates fell steadily from the lowest to highest quintiles of age (10.58% to 2.43%) and income (9.10% to 4.50%). They rose from 5.88% for borrowers with no dependents to 9.25% for those with three or more.

![](figures/rq2_odds_ratios.png){width=100%}

<p align="center"><strong>Figure 5.</strong> <a href="https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/report/tables/rq2_mann_whitney.csv">Rank-biserial correlations</a> and <a href="https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/report/tables/rq2_odds_ratios.csv">adjusted ORs</a> per SD. The dashed line marks equal odds on the logarithmic scale.</p>

All seven rank tests yielded Holm-adjusted $p < 0.001$, but their effect sizes varied. Credit utilization had the largest absolute rank-biserial correlation ($r=0.558$), followed by age ($r=-0.271$). Median utilization was 83.6% among borrowers who became seriously delinquent and 13.3% among those who did not.

Holding the other six characteristics fixed, a one-SD increase in log-transformed utilization corresponded to 2.648 times the odds of serious delinquency. Higher age (OR 0.822) and income (OR 0.832) remained associated with lower odds.

## 4.4 Discussion

Credit utilization showed the strongest association in both analyses, highlighting the importance of how much available credit borrowers have already used, rather than balance alone.

Debt ratio revealed a key insight: its marginal association was weakly positive ($r=0.045$), but its adjusted OR was 0.838. Delinquency peaked at Q4 (9.91%) before dropping sharply at Q5 (5.53%). Open credit lines and real estate loans also showed non-linear patterns, with the lowest delinquency rates at 8–9 credit lines and one real estate loan. These reversals suggest that a single OR, which assumes a constant effect per SD, can hide important group-level patterns.

The regression used fewer records than the rank tests. Borrowers with missing income had lower delinquency (5.66% vs. 6.95%), so excluding them may limit generalizability. The model also omits payment history, and the findings do not establish causation.


# 5. RQ3: Predicting Serious Delinquency
## 5.1 Introduction

RQ1 and RQ2 studied borrower characteristics mostly one at a time. A lender
needs a single number for each applicant: the probability of serious
delinquency. RQ3 asks how accurately machine learning models can estimate it,
and which model performs best. We use the ten borrower characteristics in
Table 1 and the `income_missing` flag from Section 2. 

## 5.2 Approach

We compare three models: **logistic regression** as an interpretable baseline, **random forest** (200 trees), and **gradient boosting**, which builds trees sequentially to correct previous errors. The tree models capture non-linear relationships and interactions. The [RQ3 script](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/rq3_models.py) trains, compares and saves the best model.

Data is split into **80% training and 20% testing**, preserving the delinquency rate. Model selection uses the highest ROC-AUC from 5-fold cross-validation on training data, while the test set is reserved for final evaluation. Missing values are imputed with training medians within each pipeline to prevent data leakage.

Due to class imbalance (only 6.7% delinquent), accuracy is insufficient. We evaluate models using **ROC-AUC, PR-AUC, Brier score, precision, recall and F1**. A borrower is classified as delinquent at a predicted probability of **0.20**, selected to maximise cross-validation F1. Calibration plots assess probability reliability, while SHAP values (Lundberg & Lee, 2017) explain feature contributions.

## 5.3 Analysis

Gradient boosting had the best cross-validated ROC-AUC (0.864), ahead of
random forest (0.862) and logistic regression (0.852). Table 5 and Figure 6
show the results on the test set.

<p align="center" style="font-size: 0.9em; margin-bottom: 4px;"><strong>Table 5.</strong> Model Performance on the Test Set (Threshold 0.20)</p>

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.852 | 0.388 | 0.0502 | **0.430** | 0.439 | 0.434 |
| Random forest | 0.863 | 0.403 | 0.0490 | 0.375 | **0.549** | 0.446 |
| **Gradient boosting** | **0.865** | **0.409** | **0.0488** | 0.387 | 0.541 | **0.451** |

<div style="width: 100%; text-align: center; margin: 12px 0; break-inside: avoid; page-break-inside: avoid;">
  <img src="figures/rq3_roc_pr_curves.png" alt="ROC and precision-recall curves on the test set" style="display: block; width: 100%; height: auto; margin: 0 auto;" />
  <p style="width: 100%; text-align: center; font-size: 0.9em; margin-top: 6px; margin-bottom: 0;"><strong>Figure 6:</strong> ROC and precision-recall curves on the test set</p>
</div>

::: {.columns}
::: {.column width="48%"}
<div align="center">
  <img src="figures/rq3_calibration.png" alt="Calibration of the three models on the test set" style="height: 250px; width: 100%; object-fit: contain;" />
  <p style="font-size: 0.9em; margin-top: 6px;"><strong>Figure 7:</strong> Calibration of the three models on the test set</p>
</div>
:::

::: {.column width="52%"}
<div align="center">
  <img src="figures/rq3_shap_importance.png" alt="SHAP feature importance of the gradient boosting model" style="height: 250px; width: 100%; object-fit: contain;" />
  <p style="font-size: 0.9em; margin-top: 6px;"><strong>Figure 8:</strong> SHAP feature importance of the gradient boosting model</p>
</div>
:::
:::

Figure 7 compares predicted probabilities with real delinquency rates. All three models stay close to the diagonal, so their probabilities are realistic. In the highest-risk group, gradient boosting predicts about 37% and the real rate is also about 37%.

Figure 8 shows that credit utilization is by far the most important feature (0.73), followed by times 30–59 days late (0.31), age (0.24) and times 90+ days late (0.20). Dependents and missing income matter very little.

## 5.4 Discussion

Gradient boosting performs best and is selected for the pilot, although its advantage over random forest is small. Logistic regression achieves a ROC-AUC only 0.013 lower while offering greater interpretability.

On the test set, the model detects 1,084 of 2,002 delinquent borrowers (54.1%). Of those flagged, 38.7% are truly delinquent, nearly six times the overall rate (6.7%). However, it misses 918 delinquent borrowers and falsely flags 1,720 others, so predictions should support rather than replace human decisions. Key predictors align with RQ1 and RQ2: late payments and high credit utilization increase predicted risk, while older age generally reduces it (Figure A1).

Limitations include the F1-based threshold not reflecting actual lending costs, the use of a single dataset with an unknown time period, and SHAP explaining predictions rather than causation.

## 5.5 Pilot
The [pilot](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/predict.py) is a command-line program that uses the saved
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
| 2. Data Collection | Downloaded the Kaggle dataset and documented its source and variables | [Dataset](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/data/raw/GiveMeSomeCredit.zip), [README](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/data/README.md) |
| 3. Data Preprocessing | Removed duplicates and invalid records, and marked invalid values as missing | Cleaned data (149,390 borrowers) |
| 4. Data Analysis | Used statistical tests and logistic regression for RQ1 and RQ2 | Figures and tables for RQ1 and RQ2 |
| 5. Data Modelling | Compared three models, chose a threshold and explained the final model with SHAP | `models/credit_model.joblib` (created by [RQ3 Script](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/rq3_models.py)) |
| 6. Model Deployment | Built a command-line pilot and a Streamlit app that use the saved model | [pilot](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/predict.py), [Streamlit app](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/app/app.py) |

The stages are closely connected. The research questions determined which variables and methods we used. The quality checks in stage 3 showed that many incomes were missing, so we added the `income_missing` feature, which the models use in stage 5. The class imbalance found in the data is the reason we did not evaluate the models with accuracy and chose a threshold of 0.20 instead of 0.50. The features highlighted in stage 4, such as late payments and credit utilization, were also important in the final model. Finally, the pilot and the app load the same saved model, so they give the same predictions.

The whole process is reproducible. [run_all Script](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/run_all.py) runs stages 3 to 5 and the
pilot in order, and [this code](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/generate_report.py) also creates this report.

# 8. Team Information and Contribution Statement
| Team Member | Role | Responsibilities | Contributions |
|-----------|-----------|----------------------|----------------------|
| Hoàng Thanh An | Data Collection and Preprocessing | Dataset documentation, data quality checks, [cleaning rules](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/preprocess.py) | Reviewed and tested the cleaning script; checked the cleaning rules against the report |
| Đặng Gia Hân | Data Analysis | Statistical analysis, figures and tables for [RQ1](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/rq1_analysis.py) and [RQ2](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/rq2_analysis.py) | Uploaded the original dataset to the team repository. Reviewed the RQ1 and RQ2 analysis and checked the results |
| Nguyễn Thị Diệp Chi | Data Modelling | Model training, comparison and explanation for [RQ3](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/scripts/rq3_models.py) | Reviewed the three models and checked the evaluation results |
| Nguyễn Duy Hiếu | Model Deployment | Prediction pilot, Streamlit app, tests and [Orchestration](https://github.com/giahanthongminh/DS-Programming-Project_Team3_serious_delinquency/blob/main/run_all.py) | Prepared the first version of the project code, including the pilot, app and tests |

# 9. Individual Reflections
## Đặng Gia Hân – V202502987

My primary responsibility in this project was conducting statistical analysis, creating visualizations, and writing the report sections for RQ1 and RQ2.

For RQ1, I investigated the relationship between borrowers’ late payment history and serious delinquency. I conducted delinquency rate comparisons, Chi-square tests, Cramér’s V analysis, and logistic regression to examine the statistical significance, strength, and direction of these relationships. I also contributed to refining the analytical methodology and ensuring consistency between the results, visualizations, and final report.

My biggest challenge was interpreting statistical results correctly. Initially, I found it difficult to distinguish statistical significance from association strength and to interpret regression coefficients. I overcame these difficulties by revisiting statistical concepts and cross-checking results across different analytical methods.

Through this project, I developed a deeper understanding of statistical analysis, hypothesis testing, data visualization, and reproducible programming. I also improved my ability to communicate analytical findings and collaborate with teammates through GitHub.

For future projects, I would establish a clearer analytical framework and standardized reporting guidelines earlier to reduce revisions and improve collaboration. I would also dedicate more time to model diagnostics and robustness checks to strengthen the reliability of our findings.

## Nguyễn Thị Diệp Chi - V202502100
I was responsible for data modelling (RQ3). I worked on the three models, logistic regression, random forest and gradient boosting, checked their evaluation results, got the insights as well as chose the best model. I also compiled everyone’s sections into the main report and prepared the script that exports it to PDF.

The most important thing I learned is that accuracy can be misleading. Only 6.7% of borrowers were seriously delinquent, so a model that predicts "no delinquency" for everyone would still be about 93% accurate. This helped me understand why we used ROC-AUC, PR-AUC and F1, and a threshold of 0.20 instead of 0.50. I also learned that a more complex model is not always much better: gradient boosting scored only 0.013 higher in ROC-AUC than logistic regression.

Compiling the report was challenging because figures, tables and links that worked in Markdown did not always work in the PDF. I learned to check the final output, not only the source file.

If I continued this project, I would like to choose the threshold using real lending costs, because missing a delinquent borrower and wrongly flagging a reliable one do not have the same consequences.

## Nguyễn Duy Hiếu – V202502909

I was responsible for model deployment: the prediction pilot, the Streamlit app, 18 automated tests, and run_all.py, which runs the whole project from the raw data with one command.

The most important thing I learned is that a saved model is only useful if new data reaches it in the same form as the training data. New data can have the same problems as the Kaggle data, such as missing incomes and the codes 96 and 98 in the late-payment columns, so the pilot cleans it before predicting. We save the model, its features and the 0.20 threshold in one file, so the pilot and the app use exactly the model evaluated in this report.

My biggest challenge was making the results repeatable. I ran a fresh copy of the project on another computer and the pilot gave the same predictions, but the random forest's recall went from 0.549 to 0.548. I had fixed the package versions and random seeds, so I did not expect any change at all. Now I test on a clean copy in a virtual environment instead of relying on my usual setup.

If I have a chance to continue this project, I would like to turn it into something useful for real banks in Vietnam. This project helped me discover that I enjoy building models and choosing the right one for each task, and I would love to do this with real data sets on real problems.

## Hoàng Thanh An - V202502760

I was responsible for Data Collection and Data Preprocessing - Downloaded the Dataset from Kaggle, Worked on Script which check 150,000 Raw Record, Fix the Clear Errors, and Save the Clean Dataset and Two Figures for Report.

One thing I learn the most was cleaning data doesn't mean drop all the row that have issue. There are almost 20% of borrower don't have any monthly income, if we drop all of those we will lose a lot of valuable information. So we only drop 610 rows which are duplicated or obviously incorrect, set others invalid value to be missing, and keep the rest of information for each borrower.

The biggest challenge was what to do when found missing values. It was easy to fill the missing values at cleaning stage, however, it will cause leaking information from test data to the models if we use all dataset. Therefore, we keep it as empty value, but add new column for income_missing then fill the missing value with training median at inside the model pipline.

If I have time to continue this project, I want to dig more into 609 duplicate rows that we dropped. Since this dataset doesn't have any borrower id, it's possible that even though two rows are identical, they're not from the same person. It's possible that they are two different borrowers that happen to have the same values. So I would train the model once with these rows, and once without, then compare the results to see if dropping them was safe or not.

# 10. References

Kaggle. (2011). *Give Me Some Credit* [Data set]. https://www.kaggle.com/competitions/GiveMeSomeCredit/data

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774.

Anthropic. (2026). *Claude* [Large language model]. https://claude.ai

**Use of AI tools.** We used Claude (Anthropic, 2026) to help with Markdown formatting and report layout, to write the script that exports the report to PDF.

# 11. Appendix 

![Figure A1: SHAP values for 2,000 test borrowers (right = higher risk)](figures/rq3_shap_beeswarm.png)



