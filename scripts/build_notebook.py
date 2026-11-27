"""Generates notebooks/CFPB_Monetary_Relief.ipynb (then execute it with nbconvert).

Keeping the notebook source in a script makes the analysis easy to diff in Git.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str):
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ============================================================================ title
md("""
# Predicting Monetary Relief in US Consumer-Finance Complaints
**Module:** 6COSC017C Machine Learning and Data Analytics — Coursework 1
**Student ID:** 00018223

**Business question.** When a consumer files a complaint with the Consumer Financial Protection Bureau (CFPB),
can we predict — *at the moment the complaint is received* — whether the company will end up paying the consumer
(closing the complaint "with monetary relief")? A reliable early score lets a regulator or a company's complaints team
prioritise cases that are likely to involve real financial harm, and lets consumer advocates spot companies or products
where harm is concentrated.

**Data sources (joined):**
1. CFPB Consumer Complaint Database — 2025 complaints for six products (public domain, CC0).
2. FRED (Federal Reserve Bank of St. Louis) — monthly state unemployment rate (BLS LAUS) and annual state
   per-capita personal income (BEA), joined on state and month.

Notebook structure: **A** Load data → **B** EDA → **C** Data preparation → **D** Model training (with tuning)
→ **E** Evaluation → **F** Export artefacts for the Streamlit app.
""")

code("""
# Imports and global settings
import json, sys, time, warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             precision_recall_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.features import (CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, LEAKAGE_COLUMNS,
                          apply_company_stats, clean, engineer, fit_company_stats, join_economic,
                          load_fred, load_raw_complaints, time_split)
from src.modeling import (RANDOM_STATE, SEARCH_SPACES, best_f1_threshold, evaluate, feature_names,
                          make_models, results_table, top_k_capture)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50, "display.width", 160)
sns.set_theme(style="whitegrid", palette="deep")
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)

def save(fig, name):
    \"\"\"Save every figure so the report uses exactly the notebook's output.\"\"\"
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()
""")

# ============================================================================ A
md("""
## A. Load dataset
The raw files are produced by `scripts/download_data.py` (official CFPB bulk export filtered to 2025 and six
products; FRED series for 50 states + DC). Two sources are loaded here and joined in section C.
""")
code("""
raw = load_raw_complaints()
unemp, income = load_fred()
print("Complaints:", raw.shape)
print("FRED unemployment:", unemp.shape, "| FRED income:", income.shape)
raw.head()
""")
code("""
# Data types and non-null counts
raw.info()
""")
code("""
unemp.head(3), income.head(3)
""")

# ============================================================================ B
md("""
## B. Exploratory Data Analysis
### B.1 Shape, types and missing values
Understanding which fields are missing (and *why*) decides the imputation strategy in section C.
""")
code("""
missing = (raw.isna().mean() * 100).round(2).sort_values(ascending=False).to_frame("% missing")
missing["n unique"] = raw.nunique()
missing
""")
md("""
*Sub-issue* is missing for ~26 % of rows because some issues have no sub-issue in the CFPB form — the absence is
informative rather than random. *Company public response* is missing for two thirds of rows, but it is written
**after** the company answers, so it is a leakage column and will be dropped anyway (as are *Timely response?* and the
outcome itself).
""")

md("### B.2 Target variable")
code("""
resp = raw["company_response"].value_counts()
display(resp.to_frame("count").assign(share=lambda d: (d["count"] / d["count"].sum()).round(4)))

fig, ax = plt.subplots(figsize=(8, 3.5))
resp.sort_values().plot.barh(ax=ax, color=["#bbb" if i != "Closed with monetary relief" else "#c0392b"
                                           for i in resp.sort_values().index])
ax.set_title("Company response to consumer (2025)"); ax.set_xlabel("complaints")
save(fig, "01_target_distribution")
""")
md("""
Only **~7 %** of complaints end with monetary relief: the problem is a **strongly imbalanced binary
classification**. Accuracy would therefore be misleading (a model predicting "no relief" for everyone is 93 %
accurate), which drives the choice of PR-AUC, recall, precision and F1 as metrics. "In progress" and "Untimely response"
have no final outcome and are removed in section C.
""")

md("### B.3 Cleaned analysis table and summary statistics")
code("""
df, clean_log = clean(raw)
df = engineer(join_economic(df))
print(clean_log)
df.shape
""")
code("""
# Measures of central tendency and dispersion (mean, variance, std, skewness) for numeric variables
num_cols = ["days_to_send", "company_day_log_volume", "unemployment_rate", "per_capita_income_k",
            "is_servicemember", "is_older_american", "zip_masked", "has_sub_issue", TARGET]
summary = df[num_cols].describe().T
summary["variance"] = df[num_cols].var()
summary["skewness"] = df[num_cols].skew()
summary["median"] = df[num_cols].median()
summary.round(3)
""")
code("""
# Categorical summary: cardinality and most frequent value
cat_summary = pd.DataFrame({
    "unique": df[["product", "sub_product", "issue", "sub_issue", "company", "state_clean", "submitted_via"]].nunique(),
    "top": df[["product", "sub_product", "issue", "sub_issue", "company", "state_clean", "submitted_via"]].mode().iloc[0],
})
cat_summary
""")
md("""
`days_to_send` is extremely right-skewed (median 0 days, a long tail of routing delays) — this justifies capping it
and using tree models / scaling. `company` has ~1,850 levels, so one-hot encoding every company is impractical: it will
be grouped (top companies + "Other") and complemented by a company-volume feature.
""")

md("### B.4 Relief rate by product, channel and consumer tags")
code("""
def rate_plot(col, name, top=None, figsize=(8, 4)):
    g = df.groupby(col)[TARGET].agg(["mean", "size"]).sort_values("mean")
    if top: g = g[g["size"] >= top]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(g.index.astype(str), g["mean"] * 100, color="#2e86c1")
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(m * 100 + 0.2, i, f"{m*100:.1f}%  (n={n:,})", va="center", fontsize=8)
    ax.axvline(df[TARGET].mean() * 100, color="#c0392b", ls="--", lw=1, label="overall rate")
    ax.set_xlabel("% closed with monetary relief"); ax.legend(loc="lower right")
    ax.set_title(f"Monetary-relief rate by {col}")
    save(fig, name)
    return g

rate_plot("product", "02_rate_by_product");
""")
code("""
rate_plot("submitted_via", "03_rate_by_channel", figsize=(8, 2.8));
tag_rate = df.groupby(["is_servicemember", "is_older_american"])[TARGET].agg(["mean", "size"])
tag_rate
""")
md("""
Credit-card and checking/savings complaints are 5–30× more likely to end in monetary relief than student-loan or
mortgage complaints — mostly because those products involve disputed charges and fees that can be refunded
directly. Product will therefore be a key predictor, but it also means a model could simply learn "product" —
the comparison in section E checks that the models add value **within** products.
""")

md("### B.5 Time pattern — the January 2025 surge")
code("""
monthly = df.set_index("date_received").resample("MS")[TARGET].agg(["size", "mean"])
fig, ax1 = plt.subplots(figsize=(9, 3.8))
ax1.bar(monthly.index.strftime("%b"), monthly["size"], color="#aed6f1", label="complaints")
ax2 = ax1.twinx(); ax2.plot(monthly.index.strftime("%b"), monthly["mean"] * 100, color="#c0392b", marker="o",
                             label="relief rate")
ax1.set_ylabel("complaints"); ax2.set_ylabel("% monetary relief"); ax2.grid(False)
ax1.set_title("Complaints and relief rate per month (2025)")
save(fig, "04_monthly_volume_rate")
jan = df[(df.date_received >= "2025-01-15") & (df.date_received < "2025-01-21")]
jan["company"].value_counts().head(5)
""")
md("""
January has ~4× the usual volume, concentrated on **15–20 January** against two payment-app operators
(Block, Inc. — Cash App; Early Warning Services — Zelle), and those complaints rarely ended in relief (2.7 %).
This looks like a coordinated mass-complaint episode. Two consequences: (1) a random split would leak this
episode into both train and test, so a **chronological split** is used; (2) a new feature, the number of complaints
against the same company on the same day (`company_day_log_volume`), lets the model recognise such bursts.
""")

md("### B.6 Companies")
code("""
top = df.groupby("company")[TARGET].agg(["size", "mean"]).sort_values("size", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(9, 5))
sns.scatterplot(data=top, x="size", y=top["mean"] * 100, s=80, ax=ax)
for name, r in top.iterrows():
    ax.annotate(name[:28], (r["size"], r["mean"] * 100), fontsize=7, xytext=(4, 2), textcoords="offset points")
ax.set_xlabel("complaints in 2025"); ax.set_ylabel("% monetary relief"); ax.set_title("Top-15 companies: volume vs relief rate")
save(fig, "05_companies")
print("Top-20 companies hold", round(df['company'].value_counts().head(20).sum() / len(df) * 100, 1), "% of complaints")
""")
md("""
Relief rates differ enormously between firms of similar size (e.g. some card issuers > 20 %, payment apps < 3 %).
Company identity is therefore highly predictive — but it also raises a fairness/ethics question discussed in the
report: the model partly learns *company policy*, not just complaint merit.
""")

md("### B.7 Distributions of numeric features (histograms and box plots)")
code("""
cols = ["days_to_send", "company_day_log_volume", "unemployment_rate", "per_capita_income_k"]
fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
for i, c in enumerate(cols):
    sns.histplot(df[c].dropna(), bins=40, ax=axes[0, i], color="#5dade2"); axes[0, i].set_title(c)
    sns.boxplot(data=df, x=TARGET, y=c, ax=axes[1, i], showfliers=False, palette=["#aed6f1", "#e74c3c"])
    axes[1, i].set_xlabel("monetary relief (0/1)")
fig.suptitle("Distributions (top) and by target (bottom, outliers hidden)")
fig.tight_layout(); save(fig, "06_numeric_distributions")
""")
code("""
# Mann-Whitney U test: does each numeric feature differ between relief and no-relief complaints?
rows = []
for c in cols:
    a, b = df.loc[df[TARGET] == 1, c].dropna(), df.loc[df[TARGET] == 0, c].dropna()
    u, p = stats.mannwhitneyu(a, b)
    rows.append({"feature": c, "median (relief)": a.median(), "median (no relief)": b.median(), "p-value": p})
pd.DataFrame(rows).round(4)
""")

md("### B.8 Correlation analysis")
code("""
corr_cols = ["days_to_send", "company_day_log_volume", "unemployment_rate", "per_capita_income_k",
             "is_servicemember", "is_older_american", "zip_masked", "has_sub_issue", "month", "day_of_week", TARGET]
corr = df[corr_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
ax.set_title("Spearman correlation matrix (numeric features and target)")
save(fig, "07_correlation_matrix")
""")
md("""
Spearman (rank) correlation is used rather than Pearson because several variables are skewed or binary.
No pair of predictors is strongly collinear (|ρ| < 0.6 except the expected link between unemployment and income
at state level), so all can be kept. Linear correlations with the target are weak, which is typical when the signal is
carried by **categorical** variables — measured next with Cramér's V.
""")
code("""
def cramers_v(x, y):
    ct = pd.crosstab(x, y); chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum(); r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1))), stats.chi2_contingency(ct)[1]

cv = pd.DataFrame([(c, *cramers_v(df[c], df[TARGET])) for c in
                   ["product", "sub_product", "issue", "sub_issue", "company", "state_clean", "submitted_via", "region"]],
                  columns=["feature", "Cramér's V", "chi² p-value"]).sort_values("Cramér's V", ascending=False)
fig, ax = plt.subplots(figsize=(7, 3.5)); sns.barplot(data=cv, y="feature", x="Cramér's V", ax=ax, color="#48c9b0")
ax.set_title("Association of categorical features with the target"); save(fig, "08_cramers_v")
cv.round(4)
""")

md("### B.9 State-level view of the joined economic data")
code("""
st = df[df.state_clean != "Other"].groupby("state_clean").agg(rate=(TARGET, "mean"), n=(TARGET, "size"),
                                                              unemp=("unemployment_rate", "mean"),
                                                              income=("per_capita_income_k", "first"))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, x in zip(axes, ["unemp", "income"]):
    sns.regplot(data=st, x=x, y=st["rate"] * 100, ax=ax, scatter_kws={"s": st["n"] / 300})
    r, p = stats.pearsonr(st[x], st["rate"]); ax.set_title(f"State relief rate vs {x} (r={r:.2f}, p={p:.3f})")
    ax.set_ylabel("% monetary relief")
save(fig, "09_state_economics")
""")
md("""
At state level, relief rates show only a weak relationship with unemployment and income. The economic join is kept
because it is cheap and lets the models test the hypothesis that consumers in economically stressed states are
treated differently — the feature-importance analysis in section E confirms how much it adds.
""")

# ============================================================================ C
md("""
## C. Data preparation
Steps already applied by `clean()` / `join_economic()` / `engineer()` (see `src/features.py`):

| Step | What | Why |
|---|---|---|
| Duplicates | drop repeated `Complaint ID` | one complaint must count once |
| Remove unresolved | drop "In progress" / "Untimely response" | target undefined |
| Correct errors | negative send lag → 0; lag capped at 60 days | impossible dates; extreme routing delays dominate scale |
| Missing values | sub-issue → "None" + `has_sub_issue` flag; state → "Other"; Oct-2025 unemployment interpolated per state; remaining numeric NaN → median (in pipeline) | absence is informative; BLS did not publish Oct-2025 state data |
| Leakage | drop `company_public_response`, `timely_response`, `company_response` | only known after the outcome |
| Join | FRED unemployment on (state, month), income on state | external economic context |
| Feature engineering | tags → 2 flags; masked-ZIP flag; month, weekday, weekend; same-day company volume; company volume (train only); top-40 company grouping; Census region | encode domain knowledge, control cardinality |
| Encoding | one-hot (rare < 50 → "infrequent") | linear models need numeric inputs |
| Scaling | StandardScaler for Logistic Regression only | LR is scale-sensitive; trees are not |
""")
code("""
print("Leakage columns removed from features:", LEAKAGE_COLUMNS)
print("Rows before/after cleaning:", clean_log["rows_in"], "->", clean_log["rows_out"])
print("Remaining missing (model features before imputation):")
df[[c for c in FEATURES if c in df]].isna().sum()[lambda s: s > 0]
""")
md("""
### C.1 Train / validation / test split (chronological)
* **Train:** Jan–Aug 2025 · **Validation:** Sep–Oct 2025 · **Test:** Nov–Dec 2025.

A time-based split mimics deployment (train on the past, score future complaints) and prevents the January surge
or company-specific episodes from leaking across sets. The validation set is used only to choose each model's
decision threshold and to compare models; the test set is touched once, at the end.
""")
code("""
train, val, test = time_split(df)
company_stats = fit_company_stats(train)          # learned on TRAIN only
train, val, test = [apply_company_stats(x, company_stats) for x in (train, val, test)]
split = pd.DataFrame({s: {"rows": len(d), "relief rate": d[TARGET].mean()} for s, d in
                      [("train", train), ("validation", val), ("test", test)]}).T
split
""")
code("""
X_tr, y_tr = train[FEATURES], train[TARGET]
X_va, y_va = val[FEATURES], val[TARGET]
X_te, y_te = test[FEATURES], test[TARGET]
pos_weight = (y_tr == 0).sum() / y_tr.sum()
print(f"Features: {len(FEATURES)} ({len(CATEGORICAL_FEATURES)} categorical, {len(NUMERIC_FEATURES)} numeric)")
print(f"Negative/positive ratio in train: {pos_weight:.1f}")
""")
md("""
The relief rate rises from 6.4 % (train) to 10.1 % (test) — a real drift in 2025 (partly the January episode).
Threshold-free metrics (PR-AUC, ROC-AUC) are compared alongside threshold-based ones because a fixed threshold is
sensitive to such prior shift.
""")

# ============================================================================ D
md("""
## D. Model training with hyper-parameter tuning
Candidate algorithms (all **supervised** classifiers):
* **Baseline** — predicts the class prior; any useful model must beat it.
* **Logistic Regression** — linear, interpretable coefficients; `class_weight="balanced"` for imbalance.
* **Logistic Regression + SMOTE** — same model, imbalance handled by synthetic oversampling instead of weights.
* **Random Forest** — bagged decision trees; captures interactions (e.g. company × issue) and is robust to outliers.
* **XGBoost** — gradient-boosted trees; usually the strongest on tabular data; `scale_pos_weight` for imbalance.

Tuning: `RandomizedSearchCV` with **3-fold stratified CV** on a stratified 80 k-row subsample of the training set
(for compute time), optimising **average precision (PR-AUC)**, the most informative ranking metric under imbalance.
The best configuration is then refitted on the full training set.
""")
code("""
models = make_models(pos_weight)
N_ITER = {"Logistic Regression": 15, "Logistic Regression + SMOTE": 8, "Random Forest": 8, "XGBoost": 30}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
sub = train.groupby(TARGET, group_keys=False).sample(frac=min(1, 80_000 / len(train)), random_state=RANDOM_STATE)

fitted, search_results, timings = {}, {}, {}
for name, pipe in models.items():
    t0 = time.time()
    if name in SEARCH_SPACES:
        search = RandomizedSearchCV(pipe, SEARCH_SPACES[name], n_iter=N_ITER[name], scoring="average_precision",
                                    cv=cv, random_state=RANDOM_STATE, n_jobs=1, refit=False)
        search.fit(sub[FEATURES], sub[TARGET])
        search_results[name] = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
        pipe.set_params(**search.best_params_)
        print(f"{name}: best CV PR-AUC={search.best_score_:.3f}  params={search.best_params_}")
    pipe.fit(X_tr, y_tr)                      # refit on the full training set
    fitted[name] = pipe
    timings[name] = time.time() - t0
pd.Series(timings, name="fit + tuning time (s)").round(1)
""")
code("""
# Top configurations explored for each tuned model (mean ± std CV PR-AUC)
for name, res in search_results.items():
    cols = [c for c in res.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score"]
    print("\\n", name); display(res[cols].head(5).round(4))
""")

# ============================================================================ E
md("""
## E. Model evaluation
1. **Validation set** — choose each model's decision threshold (max F1) and compare models.
2. **Test set** — final, unbiased estimate for all models with the thresholds fixed on validation.

Metrics: **PR-AUC** (primary; ranking quality focused on the rare class), ROC-AUC, Precision, Recall/TPR, TNR, F1,
balanced accuracy, plus the *capture rate in the top 10 %* — the share of all relief cases found if analysts review only
the 10 % highest-scored complaints (the operational use case).
""")
code("""
val_rows, test_rows, thresholds, test_proba = {}, {}, {}, {}
for name, pipe in fitted.items():
    pv = pipe.predict_proba(X_va)[:, 1]
    thresholds[name] = 0.5 if name.startswith("Baseline") else best_f1_threshold(y_va, pv)
    val_rows[name] = evaluate(y_va, pv, thresholds[name])
    pt = pipe.predict_proba(X_te)[:, 1]; test_proba[name] = pt
    test_rows[name] = evaluate(y_te, pt, thresholds[name]) | {"Top-10% capture": top_k_capture(y_te, pt, 0.10)}
val_table = results_table(val_rows)
test_table = results_table(test_rows)
print("VALIDATION"); display(val_table.drop(columns=["TP", "FP", "FN", "TN"]).astype(float).round(3))
print("TEST"); display(test_table.astype(float).round(3))
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, p in test_proba.items():
    if name.startswith("Baseline"): continue
    PrecisionRecallDisplay.from_predictions(y_te, p, name=name, ax=axes[0])
    RocCurveDisplay.from_predictions(y_te, p, name=name, ax=axes[1])
axes[0].axhline(y_te.mean(), ls="--", c="grey", label="baseline (prevalence)"); axes[0].legend(fontsize=8)
axes[1].plot([0, 1], [0, 1], ls="--", c="grey"); axes[0].set_title("Precision–Recall (test)"); axes[1].set_title("ROC (test)")
save(fig, "10_pr_roc_curves")
""")
code("""
names = [n for n in fitted if not n.startswith("Baseline")]
fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8))
for ax, name in zip(axes, names):
    ConfusionMatrixDisplay.from_predictions(y_te, (test_proba[name] >= thresholds[name]).astype(int), ax=ax,
                                            display_labels=["no relief", "relief"], colorbar=False, values_format=",")
    ax.set_title(f"{name}\\n(threshold {thresholds[name]:.2f})", fontsize=9)
fig.tight_layout(); save(fig, "11_confusion_matrices")
""")
md("### E.1 Final model selection")
code("""
# Selection rule: highest validation PR-AUC (never the test set); ties broken by simplicity.
candidates = val_table.drop(index="Baseline (majority)")
best_name = candidates["PR-AUC"].astype(float).idxmax()
best = fitted[best_name]
print("Selected model:", best_name)
test_table.loc[[best_name, "Baseline (majority)"]].astype(float).round(3)
""")
code("""
# Threshold trade-off for the selected model on the test set
p, r, t = precision_recall_curve(y_te, test_proba[best_name])
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, p[:-1], label="precision"); ax.plot(t, r[:-1], label="recall")
ax.axvline(thresholds[best_name], c="k", ls="--", label=f"chosen threshold {thresholds[best_name]:.2f}")
ax.set_xlabel("decision threshold"); ax.set_title(f"{best_name}: precision/recall vs threshold (test)"); ax.legend()
save(fig, "12_threshold_tradeoff")

# Lift / capture curve
order = np.argsort(-test_proba[best_name]); cum = np.cumsum(y_te.values[order]) / y_te.sum()
frac = np.arange(1, len(order) + 1) / len(order)
fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(frac * 100, cum * 100, label=best_name)
ax.plot([0, 100], [0, 100], ls="--", c="grey", label="random review")
ax.set_xlabel("% of complaints reviewed (highest score first)"); ax.set_ylabel("% of relief cases found")
ax.set_title("Cumulative gains (test)"); ax.legend(); save(fig, "13_gains_curve")
""")
code("""
# Calibration: are predicted probabilities meaningful as probabilities?
fig, ax = plt.subplots(figsize=(5.5, 4.5))
for name in names:
    fp_, mp_ = calibration_curve(y_te, test_proba[name], n_bins=10, strategy="quantile")
    ax.plot(mp_, fp_, marker="o", label=name)
ax.plot([0, 1], [0, 1], ls="--", c="grey"); ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed rate")
ax.set_title("Calibration (test)"); ax.legend(fontsize=7); save(fig, "14_calibration")
""")
md("""
Class-weighting and SMOTE push predicted probabilities upwards (they train on an artificially balanced problem),
so the scores are **rankings**, not calibrated probabilities. This is acceptable for triage (we rank and review the top
cases) but would need calibration (e.g. isotonic regression) if probabilities were reported to users.
""")

md("### E.2 Interpretation — what drives monetary relief?")
code("""
xgb = fitted["XGBoost"]
imp = pd.Series(xgb.named_steps["clf"].feature_importances_, index=feature_names(xgb))
imp.index = imp.index.str.replace("num__", "").str.replace("cat__", "")
top_imp = imp.sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(8, 6)); top_imp[::-1].plot.barh(ax=ax, color="#8e44ad")
ax.set_title("XGBoost — top-20 feature importances (gain)"); save(fig, "15_xgb_importance")

lr = fitted["Logistic Regression"]
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=feature_names(lr))
coef.index = coef.index.str.replace("num__", "").str.replace("cat__", "")
coef_top = pd.concat([coef.nlargest(10), coef.nsmallest(10)]).sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
coef_top.plot.barh(ax=ax, color=["#c0392b" if v < 0 else "#27ae60" for v in coef_top])
ax.set_title("Logistic Regression — largest coefficients (log-odds)"); save(fig, "16_lr_coefficients")
""")
code("""
# Does the model add value WITHIN products (beyond simply knowing the product)?
from sklearn.metrics import average_precision_score, roc_auc_score
within = []
for prod, g in test.assign(score=test_proba[best_name]).groupby("product"):
    if g[TARGET].nunique() == 2:
        within.append({"product": prod, "n": len(g), "relief rate": g[TARGET].mean(),
                       "ROC-AUC": roc_auc_score(g[TARGET], g["score"]),
                       "PR-AUC": average_precision_score(g[TARGET], g["score"])})
pd.DataFrame(within).round(3)
""")
code("""
# Ablation: how much do the FRED economic features and the engineered burst feature add?
from sklearn.metrics import average_precision_score
xgb_params = {k: v for k, v in fitted["XGBoost"].get_params().items() if k.startswith("clf__")}
abl = {}
for drop in [[], ["unemployment_rate", "per_capita_income_k"], ["company_day_log_volume"], ["company_log_volume"]]:
    keep_num = [c for c in NUMERIC_FEATURES if c not in drop]
    pipe = make_models(pos_weight, num=keep_num)["XGBoost"].set_params(**xgb_params)
    cols = CATEGORICAL_FEATURES + keep_num
    pipe.fit(train[cols], y_tr)
    label = "all features" if not drop else "without " + ", ".join(drop)
    abl[label] = average_precision_score(y_va, pipe.predict_proba(val[cols])[:, 1])
pd.Series(abl, name="validation PR-AUC (XGBoost)").round(4)
""")

# ============================================================================ F
md("""
## F. Export artefacts for deployment
The Streamlit app (`app/`) loads these files, so the dashboard shows exactly the notebook's results.
""")
code("""
joblib.dump({"models": {n: fitted[n] for n in names}, "thresholds": thresholds, "best": best_name,
             "company_stats": company_stats}, MODELS / "models.joblib", compress=3)
(MODELS / "metrics.json").write_text(json.dumps({
    "validation": val_table.astype(float).round(4).to_dict(orient="index"),
    "test": test_table.astype(float).round(4).to_dict(orient="index"),
    "best": best_name, "cleaning_log": clean_log,
    "split": split.round(4).to_dict(orient="index")}, indent=2))

# Compact sample of the modelling table for the app (stratified, 60k rows) + test-set scores
app_cols = ["complaint_id", "date_received"] + FEATURES + ["company", TARGET]
proc = ROOT / "data" / "processed"; proc.mkdir(exist_ok=True)
sample = pd.concat([train, val, test])[app_cols].groupby(TARGET, group_keys=False).sample(
    frac=60_000 / len(df), random_state=RANDOM_STATE)
sample.to_parquet(proc / "app_sample.parquet", index=False)
test.assign(score=test_proba[best_name])[["complaint_id", "product", "company", TARGET, "score"]].to_parquet(
    proc / "test_scores.parquet", index=False)
pd.concat([train, val, test]).drop(columns=["company_public_response", "timely_response"]).to_csv(
    proc / "model_table.csv.gz", index=False, compression="gzip")
print("Saved models, metrics and processed data.")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "CFPB_Monetary_Relief.ipynb"
nbf.write(nb, out)
print("Wrote", out)
