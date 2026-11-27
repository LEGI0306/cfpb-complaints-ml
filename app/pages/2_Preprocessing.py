"""Shows every preprocessing decision and lets the user try alternatives."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, load_metrics, load_sample, page_setup, split_label

page_setup("Preprocessing", "🧹")
st.title("Preprocessing & feature engineering")

metrics = load_metrics()
log = metrics["cleaning_log"]
df = load_sample()

st.subheader("1 · Cleaning log (full dataset)")
steps = pd.DataFrame([
    ("Rows in raw 2025 extract", log["rows_in"], "CFPB bulk export, six products"),
    ("Duplicate complaint IDs removed", log["duplicates_removed"], "primary key must be unique"),
    ("Removed: no final outcome", log["no_outcome_removed"], "'In progress' / 'Untimely response' → target undefined"),
    ("Negative send lags corrected", log["negative_send_lag_fixed"], "sent-before-received is impossible"),
    ("Send lags capped at 60 days", log["send_lag_capped"], "extreme routing delays"),
    ("Missing sub-issue → 'None'", log["missing_sub_issue"], "absence is informative (issue has no sub-issue)"),
    ("Missing / non-US state → 'Other'", log["missing_state"], "territories & military codes grouped"),
    ("Rows used for modelling", log["rows_out"], ""),
], columns=["step", "rows", "rationale"])
st.dataframe(steps, use_container_width=True, hide_index=True)

st.info("**Leakage control:** `Company public response`, `Timely response?` and the response itself are written "
        "*after* the company answers, so they are excluded from the features.")

st.subheader("2 · Data join")
st.markdown("""
| Source | Key | Columns added |
|---|---|---|
| FRED `{ST}UR` — BLS state unemployment (monthly) | state + month of complaint | `unemployment_rate` (Oct-2025 interpolated: not published) |
| FRED `{ST}PCPI` — BEA per-capita income (annual) | state | `per_capita_income_k` |
""")
st.write(f"Rows with economic data after the join: "
         f"{df['unemployment_rate'].notna().mean():.1%} (the rest are territories → median imputation).")

st.subheader("3 · Engineered features")
st.markdown("""
* `is_servicemember`, `is_older_american` — from the *Tags* field
* `zip_masked` — CFPB masks ZIP codes for small areas / privacy
* `month`, `day_of_week`, `is_weekend` — timing of the complaint
* `company_day_log_volume` — log(#complaints vs the same company that day): detects mass-complaint campaigns
* `company_log_volume` — log(#complaints vs the company in the **training** period)
* `company_grouped` — top-40 companies by training volume, everything else → "Other"
* `region` — US Census region of the state
""")

st.subheader("4 · Try it: company grouping")
top_n = st.slider("Keep the top-N companies as their own category", 5, 200, 40, step=5)
counts = df[df["date_received"].dt.month <= 8]["company"].value_counts()
covered = counts.head(top_n).sum() / counts.sum()
c1, c2 = st.columns(2)
c1.metric("One-hot columns for company", top_n + 1)
c2.metric("Training complaints covered by named companies", f"{covered:.1%}")
cum = (counts.cumsum() / counts.sum()).reset_index(drop=True)
fig = px.line(x=cum.index + 1, y=cum.values * 100, labels={"x": "number of companies kept", "y": "% complaints covered"},
              title="Coverage vs number of named companies (diminishing returns)")
fig.add_vline(x=top_n, line_dash="dash")
st.plotly_chart(fig, use_container_width=True)

st.subheader("5 · Try it: scaling")
col = st.selectbox("Numeric feature", ["days_to_send", "company_day_log_volume", "unemployment_rate",
                                       "per_capita_income_k"])
how = st.radio("Transformation", ["none", "standardise (z-score)", "min-max", "log1p"], horizontal=True)
x = df[col].fillna(df[col].median())
if how == "standardise (z-score)":
    x = (x - x.mean()) / x.std()
elif how == "min-max":
    x = (x - x.min()) / (x.max() - x.min())
elif how == "log1p":
    x = x.clip(lower=0).pipe(lambda s: s.apply(lambda v: __import__("math").log1p(v)))
fig = px.histogram(x, nbins=50, title=f"{col} after: {how}")
fig.update_layout(showlegend=False)
st.plotly_chart(fig, use_container_width=True)
st.caption("The final pipeline standardises numerics for Logistic Regression only; tree models are "
           "scale-invariant so they receive unscaled values.")

st.subheader("6 · Chronological split")
split = df.assign(split=df["date_received"].dt.month.map(split_label))
s = split.groupby("split").agg(complaints=(TARGET, "size"), relief_rate=(TARGET, "mean")).reindex(
    ["train", "validation", "test"])
st.dataframe(s.style.format({"relief_rate": "{:.2%}", "complaints": "{:,}"}), use_container_width=True)
st.caption("Train Jan–Aug · Validation Sep–Oct (threshold & model choice) · Test Nov–Dec (final evaluation). "
           "Time-based so that the model is always evaluated on complaints from the future.")

st.subheader("7 · Final feature set")
st.write(f"**{len(CATEGORICAL_FEATURES)} categorical** (one-hot, rare levels <50 merged): "
         + ", ".join(f"`{c}`" for c in CATEGORICAL_FEATURES))
st.write(f"**{len(NUMERIC_FEATURES)} numeric** (median-imputed): " + ", ".join(f"`{c}`" for c in NUMERIC_FEATURES))
