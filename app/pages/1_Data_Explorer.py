"""Interactive exploratory data analysis on a stratified 60k-row sample."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import TARGET, load_sample, page_setup, pct

page_setup("Data Explorer", "🔎")
st.title("Data Explorer")
st.caption("Stratified 60,000-complaint sample of the cleaned and joined 2025 data (same class balance as the full set).")

df = load_sample()

# ------------------------------------------------------------------ filters
with st.sidebar:
    st.header("Filters")
    products = st.multiselect("Product", sorted(df["product"].unique()), default=sorted(df["product"].unique()))
    months = st.slider("Months (2025)", 1, 12, (1, 12))
    channels = st.multiselect("Submitted via", sorted(df["submitted_via"].unique()),
                              default=sorted(df["submitted_via"].unique()))
f = df[df["product"].isin(products) & df["date_received"].dt.month.between(*months) & df["submitted_via"].isin(channels)]
if f.empty:
    st.warning("No complaints match the filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Complaints", f"{len(f):,}")
c2.metric("Relief rate", pct(f[TARGET].mean()))
c3.metric("Companies", f"{f['company'].nunique():,}")
c4.metric("Median days to send", f"{f['days_to_send'].median():.1f}")

tab_overview, tab_dist, tab_corr, tab_geo, tab_table = st.tabs(
    ["Overview", "Distributions", "Correlations", "Geography & economy", "Raw table"])

# ------------------------------------------------------------------ overview
with tab_overview:
    dim = st.selectbox("Break down relief rate by", ["product", "sub_product", "issue", "submitted_via",
                                                     "company_grouped", "region"], index=0)
    g = f.groupby(dim)[TARGET].agg(rate="mean", n="size").reset_index()
    g = g[g["n"] >= 30].sort_values("rate").tail(25)
    g["relief %"] = g["rate"] * 100
    fig = px.bar(g, x="relief %", y=dim, orientation="h", hover_data=["n"], color="relief %",
                 color_continuous_scale="Blues", title=f"Monetary-relief rate by {dim} (groups with ≥30 complaints)")
    fig.update_layout(height=max(350, 22 * len(g)), coloraxis_showscale=False, yaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

    m = f.set_index("date_received").resample("W")[TARGET].agg(["size", "mean"]).reset_index()
    fig = px.bar(m, x="date_received", y="size", title="Weekly complaint volume — note the mid-January surge")
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ distributions
with tab_dist:
    num = st.selectbox("Numeric variable", ["days_to_send", "company_day_log_volume", "company_log_volume",
                                            "unemployment_rate", "per_capita_income_k"])
    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.histogram(f, x=num, nbins=50, title=f"Histogram of {num}")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        fig = px.box(f.assign(relief=f[TARGET].map({0: "no relief", 1: "relief"})), x="relief", y=num,
                     points=False, title=f"{num} by outcome")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Summary statistics**")
    desc = f[["days_to_send", "company_day_log_volume", "company_log_volume", "unemployment_rate",
              "per_capita_income_k", TARGET]].describe().T
    desc["variance"] = f[desc.index].var()
    desc["skew"] = f[desc.index].skew()
    st.dataframe(desc.style.format("{:.3f}"), use_container_width=True)

# ------------------------------------------------------------------ correlations
with tab_corr:
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True)
    cols = ["days_to_send", "company_day_log_volume", "company_log_volume", "unemployment_rate",
            "per_capita_income_k", "is_servicemember", "is_older_american", "zip_masked", "has_sub_issue",
            "month", "day_of_week", TARGET]
    corr = f[cols].corr(method=method)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title=f"{method.title()} correlation matrix")
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    x = st.selectbox("Scatter: x", cols[:-1], index=0)
    y = st.selectbox("Scatter: y", cols[:-1], index=4)
    s = f.sample(min(5000, len(f)), random_state=0)
    fig = px.scatter(s, x=x, y=y, color=s[TARGET].astype(str), opacity=0.5, title=f"{y} vs {x} (5k points)")
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ geography
with tab_geo:
    us = f[f["state_clean"] != "Other"]
    st_g = us.groupby("state_clean").agg(rate=(TARGET, "mean"), n=(TARGET, "size"),
                                         unemployment=("unemployment_rate", "mean"),
                                         income_k=("per_capita_income_k", "first")).reset_index()
    metric = st.radio("Colour states by", ["rate", "unemployment", "income_k", "n"], horizontal=True)
    fig = px.choropleth(st_g, locations="state_clean", locationmode="USA-states", color=metric, scope="usa",
                        hover_data=["n", "rate", "unemployment", "income_k"], color_continuous_scale="Blues",
                        title=f"{metric} by state")
    st.plotly_chart(fig, use_container_width=True)
    xvar = st.radio("Economic variable", ["unemployment", "income_k"], horizontal=True)
    fig = px.scatter(st_g, x=xvar, y=st_g["rate"] * 100, size="n", hover_name="state_clean",
                     labels={"y": "relief %"}, title=f"State relief rate vs {xvar} (joined FRED data)")
    r = np.corrcoef(st_g[xvar].fillna(st_g[xvar].median()), st_g["rate"])[0, 1]
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Pearson correlation across states: r = {r:.2f}")

# ------------------------------------------------------------------ table
with tab_table:
    st.dataframe(f.drop(columns=["month_name"]).head(500), use_container_width=True)
    st.download_button("Download filtered sample (CSV)", f.to_csv(index=False).encode(), "cfpb_filtered.csv")
