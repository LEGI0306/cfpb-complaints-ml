"""Inference: score a single new complaint or a CSV batch with the trained models."""
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import FEATURES, REGION, ROOT, US_STATES, load_economics, load_models, load_sample, page_setup

sys.path.insert(0, str(ROOT))
from src.features import apply_company_stats  # noqa: E402

page_setup("Predict", "🔮")
st.title("Score a new complaint")

bundle = load_models()
df = load_sample()
model_name = st.selectbox("Model", list(bundle["models"]), index=list(bundle["models"]).index(bundle["best"]))
model = bundle["models"][model_name]
threshold = bundle["thresholds"][model_name]
unemp, income = load_economics()


def build_row(product, sub_product, issue, sub_issue, company, state, via, date, lag, sm, older, masked, day_vol):
    row = pd.DataFrame([{
        "product": product, "sub_product": sub_product, "issue": issue, "sub_issue": sub_issue or "None",
        "company": company, "state_clean": state if state in US_STATES else "Other",
        "submitted_via": via, "days_to_send": float(min(lag, 60)), "is_servicemember": int(sm),
        "is_older_american": int(older), "zip_masked": int(masked), "has_sub_issue": int(bool(sub_issue)),
        "month": date.month, "day_of_week": date.weekday(), "is_weekend": int(date.weekday() >= 5),
        "company_day_log_volume": np.log1p(day_vol),
    }])
    row["region"] = row["state_clean"].map(REGION).fillna("Other")
    month = pd.Timestamp(date).to_period("M").to_timestamp()
    u = unemp[(unemp["state"] == row.at[0, "state_clean"]) & (unemp["date"] == month)]["unemployment_rate"]
    inc = income[(income["state"] == row.at[0, "state_clean"]) & (income["date"].dt.year == 2025)]["per_capita_income"]
    row["unemployment_rate"] = u.iloc[0] if len(u) else np.nan
    row["per_capita_income_k"] = inc.iloc[0] / 1000 if len(inc) else np.nan
    return apply_company_stats(row, bundle["company_stats"])


tab_one, tab_batch = st.tabs(["Single complaint", "Batch (CSV)"])
with tab_one:
    c1, c2 = st.columns(2)
    product = c1.selectbox("Product", sorted(df["product"].unique()))
    sub = df[df["product"] == product]
    sub_product = c1.selectbox("Sub-product", sorted(sub["sub_product"].unique()))
    issue = c1.selectbox("Issue", sorted(sub["issue"].unique()))
    sub_issue = c1.selectbox("Sub-issue", ["(none)"] + sorted(sub[sub["issue"] == issue]["sub_issue"].unique()))
    companies = list(bundle["company_stats"]["top_companies"]) + ["Other company"]
    company = c2.selectbox("Company", companies)
    state = c2.selectbox("State", sorted(US_STATES) + ["Other"], index=sorted(US_STATES).index("NY"))
    via = c2.selectbox("Submitted via", ["Web", "Phone", "Referral", "Postal mail"])
    date = c2.date_input("Date received", pd.Timestamp("2025-11-15"))
    lag = c2.number_input("Days until sent to company", 0, 60, 0)
    d1, d2, d3, d4 = st.columns(4)
    sm = d1.checkbox("Servicemember")
    older = d2.checkbox("Older American")
    masked = d3.checkbox("ZIP masked")
    day_vol = d4.number_input("Complaints vs this company today", 1, 50000, 30)

    row = build_row(product, sub_product, issue, None if sub_issue == "(none)" else sub_issue,
                    company if company != "Other company" else "__other__", state, via, date, lag, sm, older, masked,
                    day_vol)
    p = float(model.predict_proba(row[FEATURES])[:, 1][0])
    flagged = p >= threshold
    g1, g2 = st.columns([1, 1])
    with g1:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": " score"},
                                     gauge={"axis": {"range": [0, 100]},
                                            "threshold": {"line": {"color": "red", "width": 3}, "value": threshold * 100},
                                            "bar": {"color": "#c0392b" if flagged else "#2e86c1"}}))
        fig.update_layout(height=280, margin=dict(t=30, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        st.metric("Decision", "Likely monetary relief → prioritise" if flagged else "Unlikely monetary relief")
        st.caption(f"Model: {model_name}. Red line = threshold {threshold:.2f} chosen on the validation set. "
                   "Scores rank complaints; because of class-weighting they are not calibrated probabilities.")
        with st.expander("Feature vector sent to the model"):
            st.dataframe(row[FEATURES].T.rename(columns={0: "value"}), use_container_width=True)

with tab_batch:
    st.write("Upload a CSV with the model feature columns (for example the file downloaded from *Data Explorer*).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        batch = pd.read_csv(up)
        if "company_grouped" not in batch or "company_log_volume" not in batch:
            batch = apply_company_stats(batch, bundle["company_stats"])
        missing = [c for c in FEATURES if c not in batch]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            batch["score"] = model.predict_proba(batch[FEATURES])[:, 1]
            batch["flag"] = batch["score"] >= threshold
            st.write(f"{batch['flag'].mean():.1%} of rows flagged for review.")
            st.dataframe(batch.sort_values("score", ascending=False).head(200), use_container_width=True)
            st.download_button("Download scored CSV", batch.to_csv(index=False).encode(), "scored.csv")
