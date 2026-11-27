"""Download the raw data used in the project.

Source 1: CFPB Consumer Complaint Database (public API, CC0)
          https://www.consumerfinance.gov/data-research/consumer-complaints/
          2025 complaints for six consumer-credit / banking products.
Source 2: FRED (Federal Reserve Bank of St. Louis) state-level economic series
          - {ST}UR   : monthly unemployment rate by state (BLS LAUS)
          - {ST}PCPI : annual per-capita personal income by state (BEA)

Run from the project root:  python scripts/download_data.py
"""
from __future__ import annotations

import io
import time

from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

CFPB_BULK = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
PRODUCTS = [
    "Mortgage",
    "Credit card",
    "Checking or savings account",
    "Vehicle loan or lease",
    "Student loan",
    "Money transfer, virtual currency, or money service",
]
STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
    "VT", "VA", "WA", "WV", "WI", "WY",
]
HEADERS: dict = {}  # library default headers


def download_cfpb() -> Path:
    """Download the official bulk export and keep 2025 complaints for the six products.

    The complaint narrative and consumer-consent columns are dropped to keep the file
    small (the narrative is free text that is out of scope for this tabular study).
    """
    out = RAW / "cfpb_complaints_2025.csv"
    zip_path = RAW / "complaints.csv.zip"
    if not zip_path.exists():
        print("Downloading", CFPB_BULK)
        with requests.get(CFPB_BULK, headers=HEADERS, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
    keep = None
    frames = []
    for chunk in pd.read_csv(zip_path, dtype=str, chunksize=500_000):
        if keep is None:
            keep = [c for c in chunk.columns
                    if c not in ("Consumer complaint narrative", "Consumer consent provided?")]
        chunk = chunk[keep]
        mask = chunk["Date received"].str.startswith("2025") & chunk["Product"].isin(PRODUCTS)
        frames.append(chunk[mask])
    data = pd.concat(frames, ignore_index=True).drop_duplicates("Complaint ID")
    data.to_csv(out, index=False)
    print("Saved", out, data.shape)
    print(data["Product"].value_counts())
    return out


def fred_series(series_id: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd=2023-01-01&coed=2025-12-31"
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def download_fred() -> None:
    unemp, income = [], []
    for st in STATES:
        u = fred_series(f"{st}UR")
        u.columns = ["date", "unemployment_rate"]
        u["state"] = st
        unemp.append(u)
        p = fred_series(f"{st}PCPI")
        p.columns = ["date", "per_capita_income"]
        p["state"] = st
        income.append(p)
        time.sleep(0.2)
    pd.concat(unemp).to_csv(RAW / "fred_state_unemployment.csv", index=False)
    pd.concat(income).to_csv(RAW / "fred_state_income.csv", index=False)
    print("Saved FRED state series for", len(STATES), "states")


if __name__ == "__main__":
    download_cfpb()
    download_fred()
