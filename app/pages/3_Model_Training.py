"""Interactive training: pick an algorithm and hyper-parameters, train on the sample, see validation metrics."""
import sys
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

from utils import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, ROOT, TARGET, load_sample, page_setup

sys.path.insert(0, str(ROOT))
from src.features import apply_company_stats, fit_company_stats  # noqa: E402
from src.modeling import best_f1_threshold, evaluate, make_models  # noqa: E402

page_setup("Model Training", "🏋️")
st.title("Train a model interactively")
st.caption("Trains on the Jan–Aug part of the 60k sample and evaluates on Sep–Oct (validation). "
           "The production models in *Evaluation* were trained on the full 232k-row training set in the notebook.")

df = load_sample()
train = df[df["date_received"].dt.month <= 8]
val = df[df["date_received"].dt.month.between(9, 10)]
stats = fit_company_stats(train)
train, val = apply_company_stats(train, stats), apply_company_stats(val, stats)
pos_weight = (train[TARGET] == 0).sum() / train[TARGET].sum()

algo = st.selectbox("Algorithm", ["Logistic Regression", "Logistic Regression + SMOTE", "Random Forest", "XGBoost"])
params = {}
c1, c2, c3 = st.columns(3)
if algo.startswith("Logistic"):
    params["clf__C"] = c1.select_slider("C (inverse regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0], value=0.1)
    if algo == "Logistic Regression":
        params["clf__penalty"] = c2.radio("Penalty", ["l2", "l1"], horizontal=True)
        if not c3.checkbox("class_weight='balanced'", value=True):
            params["clf__class_weight"] = None
    else:
        params["smote__k_neighbors"] = c2.select_slider("SMOTE k-neighbours", [3, 5, 9], value=5)
elif algo == "Random Forest":
    params["clf__n_estimators"] = c1.slider("n_estimators", 50, 300, 150, step=50)
    params["clf__max_depth"] = c2.slider("max_depth", 4, 30, 16)
    params["clf__min_samples_leaf"] = c3.slider("min_samples_leaf", 1, 50, 5)
else:
    params["clf__n_estimators"] = c1.slider("n_estimators", 50, 800, 300, step=50)
    params["clf__learning_rate"] = c2.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.05)
    params["clf__max_depth"] = c3.slider("max_depth", 2, 12, 6)
    if not st.checkbox("Use scale_pos_weight for imbalance", value=True):
        params["clf__scale_pos_weight"] = 1.0

drop = st.multiselect("Drop features (ablation)", FEATURES, default=[])


@st.cache_resource(show_spinner=False, max_entries=8)
def train_model(algo: str, params_items: tuple, drop: tuple):
    num = [c for c in NUMERIC_FEATURES if c not in drop]
    cat = [c for c in CATEGORICAL_FEATURES if c not in drop]
    pipe = make_models(pos_weight, num=num, cat=cat)[algo].set_params(**dict(params_items))
    t = time.time()
    pipe.fit(train[cat + num], train[TARGET])
    proba = pipe.predict_proba(val[cat + num])[:, 1]
    return proba, time.time() - t


if st.button("Train", type="primary"):
    with st.spinner(f"Training {algo}…"):
        proba, secs = train_model(algo, tuple(sorted(params.items())), tuple(drop))
    thr = best_f1_threshold(val[TARGET], proba)
    m = evaluate(val[TARGET], proba, thr)
    st.success(f"Trained in {secs:.1f}s on {len(train):,} complaints.")
    cols = st.columns(6)
    for col, k in zip(cols, ["PR-AUC", "ROC-AUC", "Precision", "Recall (TPR)", "TNR", "F1"]):
        col.metric(k, f"{m[k]:.3f}")
    st.caption(f"Threshold chosen to maximise F1 on validation: {thr:.3f}  ·  "
               f"TP {m['TP']:,} · FP {m['FP']:,} · FN {m['FN']:,} · TN {m['TN']:,}")
    p, r, _ = precision_recall_curve(val[TARGET], proba)
    fig = go.Figure(go.Scatter(x=r, y=p, mode="lines", name=algo))
    fig.add_hline(y=val[TARGET].mean(), line_dash="dash", annotation_text="random")
    fig.update_layout(title="Precision–Recall curve (validation)", xaxis_title="recall", yaxis_title="precision",
                      height=420)
    st.plotly_chart(fig, use_container_width=True)
    hist = st.session_state.setdefault("runs", [])
    hist.append({"algorithm": algo, **{k.replace("clf__", ""): v for k, v in params.items()},
                 "dropped": ", ".join(drop) or "-", "PR-AUC": m["PR-AUC"], "ROC-AUC": m["ROC-AUC"], "F1": m["F1"],
                 "seconds": secs})

if st.session_state.get("runs"):
    st.subheader("Your runs this session")
    st.dataframe(pd.DataFrame(st.session_state["runs"]).round(4), use_container_width=True)
