"""NHS Waiting List Minimum Data Set (WLMDS) connector.

Usage:
  python nhs_wlmds_connector.py --url "<csv_url>" --out data/nhs/wlmds.csv
"""

from __future__ import annotations

import argparse
import io
import os
import re
from typing import Optional

import pandas as pd
import requests


DEFAULT_WLMDS_URL = (
    "https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2026/02/"
    "WLMDS-Demographics-Timeseries-to-25-January-2026-v1.csv"
)


def _normalize_column_name(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower())
    return normalized.strip("_")


def _tokenize(value: object, max_len: int = 18) -> str:
    token = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower())
    token = token.strip("_")
    if not token:
        return "unknown"
    return token[:max_len]


def _extract_year(value: object) -> Optional[int]:
    text = str(value).strip()
    if not text:
        return None

    match = re.search(r"(19|20)\d{2}", text)
    if match:
        try:
            return int(match.group(0))
        except ValueError:
            return None

    parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    if pd.isna(parsed):
        return None
    return int(parsed.year)


def _select_first_column(columns: list[str], candidates: list[str]) -> Optional[str]:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def fetch_wlmds_csv(url: str = DEFAULT_WLMDS_URL, timeout: int = 60) -> pd.DataFrame:
    """Download one WLMDS CSV and return a raw dataframe."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return pd.read_csv(io.BytesIO(response.content))


def normalize_wlmds_rows(
    df: pd.DataFrame,
    indicator_prefix: str = "nhs_wlmds",
    country_code: str = "GBR",
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Normalize WLMDS raw rows into indicator rows used by ETL contracts.

    Output columns:
      country, indicator, year, value, period, metric, category, waiting_band
    """
    empty = pd.DataFrame(
        columns=["country", "indicator", "year", "value", "period", "metric", "category", "waiting_band"]
    )
    if df is None or df.empty:
        return empty

    frame = df.copy()
    frame.columns = [_normalize_column_name(col) for col in frame.columns]
    if max_rows is not None and int(max_rows) > 0:
        frame = frame.head(int(max_rows))

    cols = list(frame.columns)
    count_col = _select_first_column(cols, ["count", "value", "total", "number"])
    if not count_col:
        # Fallback: choose the first column that can be mostly parsed as numeric.
        best_col = None
        best_score = -1
        for col in cols:
            numeric = pd.to_numeric(frame[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
            score = int(numeric.notna().sum())
            if score > best_score:
                best_col = col
                best_score = score
        count_col = best_col
    if not count_col:
        return empty

    period_col = _select_first_column(
        cols,
        [
            "week_ending_date",
            "week_ending",
            "reporting_period",
            "period",
            "month_ending",
            "date",
            "time",
        ],
    )
    metric_col = _select_first_column(cols, ["metric", "measure"])
    category_col = _select_first_column(cols, ["category", "demographic", "group"])
    waiting_band_col = _select_first_column(cols, ["waiting_bands", "waiting_band", "wait_band"])

    frame["value"] = pd.to_numeric(
        frame[count_col].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    frame = frame[frame["value"].notna()].copy()
    if frame.empty:
        return empty

    if period_col:
        frame["period"] = frame[period_col].astype(str).str.strip()
    else:
        frame["period"] = ""
    frame["year"] = frame["period"].apply(_extract_year)
    frame = frame[frame["year"].notna()].copy()
    if frame.empty:
        return empty
    frame["year"] = frame["year"].astype(int)

    def build_indicator(row: pd.Series) -> str:
        tokens = [_tokenize(indicator_prefix, max_len=24)]
        if metric_col:
            tokens.append(_tokenize(row.get(metric_col), max_len=16))
        if waiting_band_col:
            tokens.append(_tokenize(row.get(waiting_band_col), max_len=14))
        if category_col:
            tokens.append(_tokenize(row.get(category_col), max_len=14))
        return ".".join(tokens)[:96]

    frame["indicator"] = frame.apply(build_indicator, axis=1)
    frame["country"] = str(country_code).strip().upper() or "GBR"
    frame["metric"] = frame[metric_col].astype(str) if metric_col else None
    frame["category"] = frame[category_col].astype(str) if category_col else None
    frame["waiting_band"] = frame[waiting_band_col].astype(str) if waiting_band_col else None

    output = frame[
        ["country", "indicator", "year", "value", "period", "metric", "category", "waiting_band"]
    ].copy()
    output = output.sort_values(["country", "indicator", "year", "period"]).drop_duplicates(
        subset=["country", "indicator", "year", "period"],
        keep="last",
    )
    return output.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_WLMDS_URL, help="WLMDS CSV URL")
    parser.add_argument("--indicator-prefix", default="nhs_wlmds", help="Indicator prefix for normalized rows")
    parser.add_argument("--country-code", default="GBR", help="ISO3 country code")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional row cap for fast sampling")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    print(f"Fetching WLMDS from {args.url} ...")
    raw = fetch_wlmds_csv(args.url)
    normalized = normalize_wlmds_rows(
        raw,
        indicator_prefix=args.indicator_prefix,
        country_code=args.country_code,
        max_rows=args.max_rows if args.max_rows > 0 else None,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    normalized.to_csv(args.out, index=False)
    print(f"Saved {len(normalized)} normalized rows to {args.out}")


if __name__ == "__main__":
    main()
