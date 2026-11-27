# Predicting Monetary Relief in US Consumer-Finance Complaints

Coursework 1 — **6COSC017C Machine Learning and Data Analytics** (WIUT, 2026/27) · Student ID **00018223**

An end-to-end machine-learning project that predicts, at the moment a complaint is received, whether a US
financial company will close a consumer complaint **with monetary relief** (i.e. pay the consumer). It contains a
reproducible Jupyter notebook, a multi-page Streamlit dashboard, and the code to download and rebuild the data.

**Live app:** https://cfpb-relief-predictor.streamlit.app  ·  **Repository:** https://github.com/LEGI0306/cfpb-complaints-ml

## Data

| Source | Content | Licence |
|---|---|---|
| [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) — [bulk CSV](https://files.consumerfinance.gov/ccdb/complaints.csv.zip) | 325,538 complaints received in 2025 for six products (mortgage, credit card, checking/savings, vehicle loan, student loan, money transfer) | Public domain (CC0) |
| [FRED](https://fred.stlouisfed.org/) `{ST}UR` / `{ST}PCPI` | Monthly state unemployment rate (BLS LAUS) and annual per-capita income (BEA), joined on state (+ month) | Public domain (US government series) |

Target: `company_response == "Closed with monetary relief"` (≈7 % of resolved complaints → imbalanced binary
classification).

## Project structure

```
├── app/                    Streamlit multi-page app
│   ├── Home.py             dashboard (entry point)
│   └── pages/              Data Explorer · Preprocessing · Model Training · Evaluation · Predict
├── data/
│   ├── raw/                downloaded files (large CFPB files are git-ignored)
│   └── processed/          app sample + test-set scores (built by the notebook)
├── models/                 trained pipelines (models.joblib) and metrics.json
├── notebooks/              CFPB_Monetary_Relief.ipynb  (the full analysis)
├── report/figures/         every figure used in the report (saved by the notebook)
├── scripts/
│   ├── download_data.py    downloads CFPB + FRED data
│   └── build_notebook.py   generates the notebook from source (diff-friendly)
├── src/
│   ├── features.py         cleaning, join, feature engineering, time split
│   └── modeling.py         pipelines, models, search spaces, metrics
├── requirements.txt        pinned direct dependencies
├── requirements-lock.txt   full pinned environment (lock)
└── Dockerfile              fully containerised environment
```

## Setup

Python 3.11 is required.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt          # or, for the exact environment: pip install -r requirements-lock.txt
```

## Reproduce the analysis

```bash
python scripts/download_data.py                    # ~370 MB download, creates data/raw/*
jupyter lab notebooks/CFPB_Monetary_Relief.ipynb   # run all cells (≈25 min, tuning included)
# or headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/CFPB_Monetary_Relief.ipynb
```

Running the notebook re-creates `models/`, `data/processed/` and `report/figures/`.

## Run the app

```bash
streamlit run app/Home.py
```

The app needs only the small files in `models/` and `data/processed/` (committed), not the raw data.

### Docker

```bash
docker build -t cfpb-relief .
docker run -p 8501:8501 cfpb-relief          # http://localhost:8501
```

## Method summary

* **Cleaning:** duplicates, unresolved complaints removed, impossible/extreme send lags corrected, missing sub-issue
  and state handled explicitly, leakage columns (public response, timeliness, outcome) excluded.
* **Join:** FRED unemployment (state × month, October 2025 interpolated because BLS did not publish it) and income.
* **Features:** consumer tags, masked-ZIP flag, timing, same-day company volume (mass-complaint detector), company
  volume and top-40 company grouping (fitted on training data only), Census region.
* **Split:** chronological — train Jan–Aug, validation Sep–Oct, test Nov–Dec 2025.
* **Models:** majority baseline, Logistic Regression (class weights), Logistic Regression + SMOTE, Random Forest,
  XGBoost; `RandomizedSearchCV` with 3-fold stratified CV optimising PR-AUC; thresholds chosen on validation.
* **Metrics:** PR-AUC (primary), ROC-AUC, precision, recall/TPR, TNR, F1, balanced accuracy, top-10 % capture.

## Results (test set, Nov–Dec 2025, 45,284 complaints)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Top-10% capture |
|---|---|---|---|---|---|---|
| Baseline (majority) | 0.101 | 0.500 | – | 0.000 | – | 0.097 |
| Logistic Regression | 0.318 | 0.816 | 0.329 | 0.447 | 0.379 | 0.357 |
| Logistic Regression + SMOTE | 0.321 | 0.817 | 0.329 | 0.464 | 0.385 | 0.358 |
| Random Forest | 0.336 | 0.826 | 0.327 | 0.511 | 0.399 | 0.372 |
| **XGBoost (selected)** | **0.340** | **0.831** | 0.307 | **0.574** | **0.400** | **0.373** |

XGBoost was selected on validation PR-AUC. Reviewing the 10 % highest-scored complaints finds 37 % of all
monetary-relief cases (30 % → 74 %). The joined FRED economic features did not improve the model (ablation).
Full results are in `models/metrics.json`, in the notebook and on the app's *Evaluation* page.

The coursework report is built with `python scripts/build_report.py` (then `scripts/update_toc.ps1` in Word).

## Licence

Code: MIT (see `LICENSE`). Data: CFPB and FRED public-domain data — see the sources above.
