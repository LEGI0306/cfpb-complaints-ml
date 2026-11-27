"""Shared helpers for the Streamlit pages: cached loaders and small plotting utilities."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, REGION, TARGET,  # noqa: E402
                          US_STATES, load_fred)

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "report" / "figures"

PRIMARY = "#2e86c1"
ACCENT = "#c0392b"


def page_setup(title: str, icon: str = "📊"):
    st.set_page_config(page_title=f"{title} · CFPB Relief Predictor", page_icon=icon, layout="wide")
    st.sidebar.markdown("**CFPB Monetary-Relief Predictor**  \n6COSC017C · CW1 · ID 00018223")


@st.cache_data(show_spinner="Loading complaint sample…")
def load_sample() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "app_sample.parquet")
    df["date_received"] = pd.to_datetime(df["date_received"])
    df["month_name"] = df["date_received"].dt.strftime("%b")
    return df


@st.cache_data
def load_test_scores() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "test_scores.parquet")


@st.cache_data
def load_metrics() -> dict:
    return json.loads((MODELS / "metrics.json").read_text())


@st.cache_resource(show_spinner="Loading trained models…")
def load_models() -> dict:
    return joblib.load(MODELS / "models.joblib")


@st.cache_data
def load_economics() -> tuple[pd.DataFrame, pd.DataFrame]:
    unemp, income = load_fred()
    unemp = unemp.sort_values(["state", "date"])
    unemp["unemployment_rate"] = unemp.groupby("state")["unemployment_rate"].transform(
        lambda s: s.interpolate(limit_area="inside"))
    return unemp, income


def split_label(month: int) -> str:
    return "train" if month <= 8 else ("validation" if month <= 10 else "test")


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


__all__ = [
    "CATEGORICAL_FEATURES", "FEATURES", "NUMERIC_FEATURES", "REGION", "TARGET", "US_STATES",
    "page_setup", "load_sample", "load_test_scores", "load_metrics", "load_models", "load_economics",
    "split_label", "pct", "PRIMARY", "ACCENT", "FIGURES", "ROOT",
]
