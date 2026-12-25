# Credit Risk Assessment: Predicting Serious Delinquency

DATA2010 Data Science Programming project, Team 3.

We use the Kaggle "Give Me Some Credit" data (150,000 borrowers) to study which borrowers become
90+ days past due within two years, and to build a model that estimates this probability.

## Research questions
1. How does a borrower's past payment history relate to their risk of serious delinquency?
2. Which financial and demographic characteristics are associated with serious delinquency?
3. How accurately can machine learning models predict serious delinquency, and which model performs best?

## Team
| Member | Main role |
|---|---|
| Hoàng Thanh An | Data collection and data preprocessing |
| Đặng Gia Hân | Data analysis (RQ1 and RQ2) |
| Nguyễn Thị Diệp Chi | Data modelling (RQ3) |
| Nguyễn Duy Hiếu | Model deployment (prediction pilot and Streamlit app) |

## Folders
```
data/      raw data (zip) and data/README.md describing the dataset
scripts/   Python scripts for cleaning, analysis, modelling and the prediction pilot
models/    saved trained model (created by the scripts)
app/       Streamlit app (bonus)
report/    report files and figures
```

## Setup
Python 3.12 or newer is needed.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (on Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## How to reproduce
The easiest way is to run everything with one command (about 1 minute):

```bash
python run_all.py
```

Or run the scripts one by one from the project folder, in this order:

```bash
python scripts/preprocess.py     # Step 1: unzip, check and clean the data
python scripts/rq1_analysis.py   # RQ1: payment history and delinquency
python scripts/rq2_analysis.py   # RQ2: financial and demographic factors
python scripts/rq3_models.py     # RQ3: train, compare and explain the models (about 1 minute)
python scripts/predict.py --csv data/raw/cs-test.csv   # pilot: predict the Kaggle test file
```

| Script | Output |
|---|---|
| `scripts/preprocess.py` | `data/processed/cs_training_clean.csv`, `report/figures/data_quality_problems.png`, `report/figures/class_balance.png` |
| `scripts/rq1_analysis.py` | `report/figures/rq1_rate_by_late_payments.png`, `report/tables/rq1_*.csv` |
| `scripts/rq2_analysis.py` | `report/figures/rq2_rate_by_group.png`, `report/figures/rq2_odds_ratios.png`, `report/tables/rq2_*.csv` |
| `scripts/rq3_models.py` | `models/credit_model.joblib`, `report/figures/rq3_roc_pr_curves.png`, `report/figures/rq3_calibration.png`, `report/figures/rq3_shap_importance.png`, `report/figures/rq3_shap_beeswarm.png`, `report/tables/rq3_*.csv` |
| `scripts/predict.py --csv ...` | `data/processed/predictions.csv` (probability, risk grade and decision for each borrower) |

The data is split 80% training / 20% test (stratified, `random_state=42`), so the results are the same on every run.

## Prediction pilot
`scripts/predict.py` uses the saved model to score new borrowers.

One borrower (leave out `--income` if it is unknown):
```bash
python scripts/predict.py --utilization 0.8 --age 35 --late-30-59 2 --late-60-89 0 --late-90 0 --debt-ratio 0.4 --income 4000 --open-lines 6 --real-estate 1 --dependents 2
```
It prints the probability of serious delinquency, a risk grade
(Low under 5%, Medium, High at the model threshold of 20% or more), a suggested decision
and the three features that affect this borrower's risk the most (from SHAP values).
Impossible inputs (for example age 12, or a negative income) are rejected with a message.

Many borrowers: `python scripts/predict.py --csv yourfile.csv --output results.csv`.
The CSV can use our short column names or the original Kaggle column names.

## Streamlit app (bonus)
Live app: https://dsp-final-project-team3.streamlit.app/ (if it is asleep, click the button to wake it up and wait a moment)

After running `python run_all.py` (or at least `scripts/rq3_models.py`), start the app with:
```bash
streamlit run app/app.py
```
It opens in the browser at http://localhost:8501 and has four tabs:

| Tab | What it does |
|---|---|
| Check a borrower | Enter the borrower's details on the left (or click an example: Safe, Some risk, Risky) and see on the right the probability, risk grade, a risk bar, a plain-English summary and a chart of which details raise or lower the risk (SHAP) |
| What if | Pick one detail (for example credit utilization) and see how the probability changes when only that detail changes |
| Many borrowers (CSV) | Upload a CSV file (for example `data/raw/cs-test.csv`) and download the predictions |
| About the model | Test results, figures and the limits of the pilot |

The app uses the same functions as `scripts/predict.py`, so both give the same answer.

## Tests
```bash
python -m pytest tests
```
`tests/test_predict.py` tests the pilot and `tests/test_app.py` tests the Streamlit app
(with Streamlit's built-in `AppTest`, no browser needed).
