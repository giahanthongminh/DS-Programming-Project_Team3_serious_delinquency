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
Run the scripts from the project folder, in this order:

```bash
python scripts/preprocess.py     # Step 1: unzip, check and clean the data
python scripts/rq1_analysis.py   # RQ1: payment history and delinquency
python scripts/rq2_analysis.py   # RQ2: financial and demographic factors
python scripts/rq3_models.py     # RQ3: train, compare and explain the models (about 1 minute)
```

| Script | Output |
|---|---|
| `scripts/preprocess.py` | `data/processed/cs_training_clean.csv`, `report/figures/data_quality_problems.png`, `report/figures/class_balance.png` |
| `scripts/rq1_analysis.py` | `report/figures/rq1_rate_by_late_payments.png`, `report/tables/rq1_*.csv` |
| `scripts/rq2_analysis.py` | `report/figures/rq2_rate_by_group.png`, `report/figures/rq2_odds_ratios.png`, `report/tables/rq2_*.csv` |
| `scripts/rq3_models.py` | `models/credit_model.joblib`, `report/figures/rq3_roc_pr_curves.png`, `report/figures/rq3_calibration.png`, `report/figures/rq3_shap_importance.png`, `report/figures/rq3_shap_beeswarm.png`, `report/tables/rq3_*.csv` |

The data is split 80% training / 20% test (stratified, `random_state=42`), so the results are the same on every run.

More steps will be added as the analysis and modelling scripts are written.
