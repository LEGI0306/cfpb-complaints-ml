"""Shared data loading, cleaning, joining and feature engineering.

Used by the notebook, the dataset build script and the Streamlit app so that every
part of the project applies exactly the same transformations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

TARGET = "monetary_relief"

# Columns renamed to snake_case for convenience.
RENAME = {
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Company public response": "company_public_response",
    "Company": "company",
    "State": "state",
    "ZIP code": "zip_code",
    "Tags": "tags",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent",
    "Company response to consumer": "company_response",
    "Timely response?": "timely_response",
    "Complaint ID": "complaint_id",
}

# Columns that are only known AFTER the company has answered -> target leakage.
LEAKAGE_COLUMNS = ["company_public_response", "timely_response", "company_response"]

# 50 states + DC. Territories and military post codes are grouped as "Other".
US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
    "VT", "VA", "WA", "WV", "WI", "WY",
}

CATEGORICAL_FEATURES = [
    "product", "sub_product", "issue", "sub_issue", "company_grouped", "state_clean",
    "submitted_via", "region",
]
NUMERIC_FEATURES = [
    "days_to_send", "company_log_volume", "company_day_log_volume", "is_servicemember",
    "is_older_american", "zip_masked", "month", "day_of_week", "is_weekend",
    "unemployment_rate", "per_capita_income_k", "has_sub_issue",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TOP_COMPANIES = 40  # companies outside the top-N (by training volume) become "Other"

REGION = {  # US Census regions
    **dict.fromkeys(["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"], "Northeast"),
    **dict.fromkeys(["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"], "Midwest"),
    **dict.fromkeys(["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "AL", "KY", "MS", "TN",
                     "AR", "LA", "OK", "TX"], "South"),
    **dict.fromkeys(["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"], "West"),
}


# --------------------------------------------------------------------------- loading
def load_raw_complaints(path: Path | None = None) -> pd.DataFrame:
    path = path or RAW / "cfpb_complaints_2025.csv"
    df = pd.read_csv(path, dtype=str).rename(columns=RENAME)
    return df


def load_fred() -> tuple[pd.DataFrame, pd.DataFrame]:
    unemp = pd.read_csv(RAW / "fred_state_unemployment.csv", parse_dates=["date"])
    income = pd.read_csv(RAW / "fred_state_income.csv", parse_dates=["date"])
    return unemp, income


# --------------------------------------------------------------------------- cleaning
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Correct types, fix erroneous values and build the target. Returns (df, log)."""
    log: dict[str, int] = {"rows_in": len(df)}
    df = df.copy()

    # 1. duplicates on the primary key
    before = len(df)
    df = df.drop_duplicates("complaint_id")
    log["duplicates_removed"] = before - len(df)

    # 2. type conversion
    df["date_received"] = pd.to_datetime(df["date_received"], utc=True, errors="coerce").dt.tz_localize(None)
    df["date_sent"] = pd.to_datetime(df["date_sent"], utc=True, errors="coerce").dt.tz_localize(None)

    # 3. keep only complaints with a final outcome (target is undefined otherwise)
    before = len(df)
    df = df[~df["company_response"].isin(["In progress", "Untimely response"])]
    log["no_outcome_removed"] = before - len(df)

    # 4. erroneous data: sent-before-received dates are impossible
    days = (df["date_sent"] - df["date_received"]).dt.total_seconds() / 86400
    bad = days < 0
    log["negative_send_lag_fixed"] = int(bad.sum())
    df["days_to_send"] = days.mask(bad, 0).clip(upper=60)  # cap extreme routing delays at 60 days
    log["send_lag_capped"] = int((days > 60).sum())

    # 5. missing values (categorical) -> explicit category, since "no sub-issue" is informative
    log["missing_sub_issue"] = int(df["sub_issue"].isna().sum())
    df["has_sub_issue"] = df["sub_issue"].notna().astype(int)
    df["sub_issue"] = df["sub_issue"].fillna("None")
    log["missing_state"] = int(df["state"].isna().sum())
    df["state_clean"] = df["state"].where(df["state"].isin(US_STATES), "Other")
    df["region"] = df["state_clean"].map(REGION).fillna("Other")

    # 6. target
    df[TARGET] = (df["company_response"] == "Closed with monetary relief").astype(int)
    log["rows_out"] = len(df)
    return df.reset_index(drop=True), log


# --------------------------------------------------------------------------- joining
def join_economic(df: pd.DataFrame) -> pd.DataFrame:
    """Left-join FRED state economics: monthly unemployment rate and annual income."""
    unemp, income = load_fred()
    df = df.copy()
    df["month_start"] = df["date_received"].dt.to_period("M").dt.to_timestamp()
    # October 2025 is missing for every state in the source series -> linear interpolation
    # within each state's monthly time series (Sep and Nov values are available).
    unemp = unemp.sort_values(["state", "date"])
    unemp["unemployment_rate"] = unemp.groupby("state")["unemployment_rate"].transform(
        lambda s: s.interpolate(limit_area="inside"))
    unemp = unemp.rename(columns={"date": "month_start", "state": "state_clean"})
    df = df.merge(unemp, on=["month_start", "state_clean"], how="left", validate="many_to_one")

    income = income.assign(year=income["date"].dt.year).rename(columns={"state": "state_clean"})
    income = income[income["year"] == 2025][["state_clean", "per_capita_income"]]
    df = df.merge(income, on="state_clean", how="left", validate="many_to_one")
    df["per_capita_income_k"] = df["per_capita_income"] / 1000
    return df.drop(columns=["month_start", "per_capita_income"])


# --------------------------------------------------------------------------- features
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level features that do not depend on the training split."""
    df = df.copy()
    tags = df["tags"].fillna("")
    df["is_servicemember"] = tags.str.contains("Servicemember").astype(int)
    df["is_older_american"] = tags.str.contains("Older American").astype(int)
    df["zip_masked"] = df["zip_code"].fillna("XXXXX").str.contains("X").astype(int)
    df["month"] = df["date_received"].dt.month
    df["day_of_week"] = df["date_received"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    # Same-day volume against the same company: captures mass-complaint campaigns
    day = df["date_received"].dt.date
    df["company_day_log_volume"] = np.log1p(df.groupby([df["company"], day])["complaint_id"].transform("count"))
    return df


def fit_company_stats(train: pd.DataFrame) -> dict:
    """Statistics learned on the TRAINING split only (avoids leakage into val/test)."""
    counts = train["company"].value_counts()
    return {"top_companies": counts.head(TOP_COMPANIES).index.tolist(), "company_counts": counts.to_dict()}


def apply_company_stats(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    df["company_grouped"] = df["company"].where(df["company"].isin(stats["top_companies"]), "Other")
    df["company_log_volume"] = np.log1p(df["company"].map(stats["company_counts"]).fillna(0))
    return df


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split: train Jan-Aug, validation Sep-Oct, test Nov-Dec 2025."""
    m = df["date_received"].dt.month
    return df[m <= 8].copy(), df[(m >= 9) & (m <= 10)].copy(), df[m >= 11].copy()


def build_model_table(raw: pd.DataFrame | None = None):
    """Full pipeline: raw -> cleaned -> joined -> engineered. Returns (df, cleaning_log)."""
    raw = load_raw_complaints() if raw is None else raw
    df, log = clean(raw)
    df = join_economic(df)
    df = engineer(df)
    return df, log
