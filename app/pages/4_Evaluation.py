"""Evaluation dashboard for the models trained in the notebook."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from utils import FIGURES, TARGET, load_metrics, load_test_scores, page_setup

page_setup("Evaluation", "📈")
st.title("Model evaluation")

metrics = load_metrics()
best = metrics["best"]
st.markdown(f"Selected model: **{best}** (highest validation PR-AUC). Test set = complaints received Nov–Dec 2025.")

which = st.radio("Results on", ["test", "validation"], horizontal=True)
table = pd.DataFrame(metrics[which]).T
show = [c for c in ["PR-AUC", "ROC-AUC", "Precision", "Recall (TPR)", "TNR", "F1", "Balanced acc.",
                    "Top-10% capture", "Threshold"] if c in table]
st.dataframe(table[show].style.format("{:.3f}").highlight_max(axis=0, subset=show[:-1], color="#d6eaf8"),
             use_container_width=True)

metric = st.selectbox("Compare models on", show[:-1])
fig = px.bar(table.drop(index="Baseline (majority)", errors="ignore").reset_index(), x="index", y=metric,
             text_auto=".3f", title=f"{metric} by model ({which})")
fig.update_layout(xaxis_title=None)
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader(f"Choose the operating threshold — {best}")
scores = load_test_scores()
y, s = scores[TARGET].values, scores["score"].values
default = float(metrics["test"][best]["Threshold"])
thr = st.slider("Decision threshold", 0.01, 0.99, round(default, 2), 0.01)
pred = (s >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Precision", f"{tp / max(tp + fp, 1):.3f}")
c2.metric("Recall (TPR)", f"{tp / max(tp + fn, 1):.3f}")
c3.metric("TNR", f"{tn / max(tn + fp, 1):.3f}")
c4.metric("Flagged for review", f"{pred.mean():.1%}")

left, right = st.columns(2)
with left:
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["actual: no relief", "actual: relief"],
                      columns=["pred: no relief", "pred: relief"])
    st.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale="Blues", title="Confusion matrix (test)"),
                    use_container_width=True)
with right:
    p, r, t = precision_recall_curve(y, s)
    fig = go.Figure()
    fig.add_scatter(x=t, y=p[:-1], name="precision")
    fig.add_scatter(x=t, y=r[:-1], name="recall")
    fig.add_vline(x=thr, line_dash="dash")
    fig.update_layout(title="Precision / recall vs threshold", xaxis_title="threshold", height=420)
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    fpr, tpr, _ = roc_curve(y, s)
    fig = px.area(x=fpr, y=tpr, labels={"x": "false positive rate", "y": "true positive rate"},
                  title="ROC curve (test)")
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dash")
    st.plotly_chart(fig, use_container_width=True)
with right:
    order = np.argsort(-s)
    gains = np.cumsum(y[order]) / y.sum()
    frac = np.arange(1, len(y) + 1) / len(y)
    idx = np.linspace(0, len(y) - 1, 200).astype(int)
    fig = px.line(x=frac[idx] * 100, y=gains[idx] * 100, labels={"x": "% complaints reviewed", "y": "% relief found"},
                  title="Cumulative gains (test)")
    fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line_dash="dash")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Performance within each product")
rows = []
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

for prod, g in scores.groupby("product"):
    if g[TARGET].nunique() == 2:
        rows.append({"product": prod, "complaints": len(g), "relief rate": g[TARGET].mean(),
                     "ROC-AUC": roc_auc_score(g[TARGET], g["score"]), "PR-AUC": average_precision_score(g[TARGET], g["score"])})
st.dataframe(pd.DataFrame(rows).style.format({"relief rate": "{:.2%}", "ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}",
                                              "complaints": "{:,}"}), use_container_width=True, hide_index=True)

st.subheader("Interpretation (from the notebook)")
c1, c2 = st.columns(2)
for col, name, cap in [(c1, "15_xgb_importance.png", "XGBoost feature importance"),
                       (c2, "16_lr_coefficients.png", "Logistic Regression coefficients")]:
    if (FIGURES / name).exists():
        col.image(str(FIGURES / name), caption=cap)
