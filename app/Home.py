"""Home / dashboard page.  Run with:  streamlit run app/Home.py"""
import plotly.express as px
import streamlit as st

from utils import TARGET, load_metrics, load_sample, page_setup, pct

page_setup("Dashboard", "🏦")

st.title("Will this complaint end in monetary relief?")
st.markdown(
    """
Every year the US **Consumer Financial Protection Bureau (CFPB)** forwards hundreds of thousands of consumer
complaints to banks, card issuers, lenders and payment apps. Only a small share end with the company **paying
the consumer** ("closed with monetary relief"). This app shows a machine-learning pipeline that predicts — at the
moment a complaint arrives — how likely that outcome is, so that complaint teams and regulators can prioritise
cases with real financial harm.

**Data:** CFPB Consumer Complaint Database, 2025 (six products), joined with FRED state unemployment and income.
Use the pages in the sidebar: *Data Explorer → Preprocessing → Model Training → Evaluation → Predict*.
"""
)

metrics = load_metrics()
df = load_sample()
best = metrics["best"]
test = metrics["test"][best]
base = metrics["test"]["Baseline (majority)"]
log = metrics["cleaning_log"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Complaints analysed", f"{log['rows_out']:,}")
c2.metric("Monetary-relief rate", pct(df[TARGET].mean()))
c3.metric("Best model", best)
c4.metric("Test PR-AUC", f"{test['PR-AUC']:.3f}", f"+{test['PR-AUC'] - base['PR-AUC']:.3f} vs baseline")
c5.metric("Test ROC-AUC", f"{test['ROC-AUC']:.3f}")

st.divider()
left, right = st.columns(2)
with left:
    g = df.groupby("product")[TARGET].mean().sort_values().reset_index()
    g["relief %"] = g[TARGET] * 100
    fig = px.bar(g, x="relief %", y="product", orientation="h", title="Relief rate by product",
                 color="relief %", color_continuous_scale="Blues")
    fig.update_layout(coloraxis_showscale=False, yaxis_title=None, height=360)
    st.plotly_chart(fig, use_container_width=True)
with right:
    m = df.set_index("date_received").resample("MS")[TARGET].agg(["size", "mean"]).reset_index()
    m["relief %"] = m["mean"] * 100
    fig = px.line(m, x="date_received", y="relief %", markers=True, title="Relief rate by month (sample)")
    fig.update_layout(height=360, xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Model comparison on the held-out test set (Nov–Dec 2025)")
import pandas as pd  # noqa: E402

table = pd.DataFrame(metrics["test"]).T[["PR-AUC", "ROC-AUC", "Precision", "Recall (TPR)", "TNR", "F1",
                                         "Top-10% capture"]]
st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#d6eaf8"), use_container_width=True)
st.caption("PR-AUC is the primary metric: with only ~7–10% positives it measures how well the model ranks "
           "relief cases above the rest. Top-10% capture = share of all relief cases found by reviewing the "
           "10% highest-scored complaints.")
