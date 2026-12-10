"""WHO GHO OData API fetcher.

Usage:
  python who_gho_connector.py --indicator GDO_q35 --out data/who/depression_prevalence.json
  python who_gho_connector.py --indicator GHO/GDO_q35 --out data/who/depression_prevalence.csv

Docs: https://www.who.int/data/gho/info/gho-odata-api
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd
import requests


WHO_GHO_API_BASE = "https://ghoapi.azureedge.net/api"


def normalize_indicator_code(indicator: str) -> str:
    """Normalize an indicator argument to the WHO entity set code."""
    normalized = indicator.strip()
    if not normalized:
        raise ValueError("Indicator code cannot be empty.")
    if "/" in normalized:
        normalized = normalized.split("/")[-1]
    return normalized


def fetch_gho(indicator: str, top: Optional[int] = None) -> dict:
    """Fetch WHO GHO indicator payload via OData endpoint."""
    code = normalize_indicator_code(indicator)
    url = f"{WHO_GHO_API_BASE}/{code}"
    params = {"$top": int(top)} if top and top > 0 else None
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and "indicator" not in payload:
        payload["indicator"] = code
    return payload


def to_indicator_rows(data: Dict[str, Any], indicator: str) -> pd.DataFrame:
    """Normalize WHO payload to country, indicator, year, value rows."""
    values = data.get("value", [])
    rows: List[Dict[str, Any]] = []

    if isinstance(values, list):
        for item in values:
            if not isinstance(item, dict):
                continue
            country = item.get("SpatialDim") or item.get("Country") or item.get("country")
            year = item.get("TimeDim") or item.get("Year") or item.get("year")
            value = item.get("NumericValue")
            if value is None:
                value = item.get("Value")
            rows.append(
                {
                    "country": country,
                    "indicator": indicator,
                    "year": int(year) if year is not None and str(year).isdigit() else year,
                    "value": value,
                }
            )
    elif isinstance(values, dict):
        for key, value in values.items():
            rows.append(
                {
                    "country": key,
                    "indicator": indicator,
                    "year": None,
                    "value": value,
                }
            )

    return pd.DataFrame(rows, columns=["country", "indicator", "year", "value"])


def save_data(data: dict, out_path: str) -> None:
    """Save as JSON or CSV depending on extension."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if out_path.endswith(".csv"):
        indicator = str(data.get("indicator", "who_gho"))
        df = to_indicator_rows(data, indicator=indicator)
        df.to_csv(out_path, index=False)
    else:
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--indicator", required=True, help="WHO indicator code (e.g., GDO_q35 or GHO/GDO_q35)")
    parser.add_argument("--top", type=int, default=0, help="Optional OData $top limit (0 means no limit)")
    parser.add_argument("--out", required=True, help="Output file path (.json or .csv)")
    args = parser.parse_args()

    indicator = normalize_indicator_code(args.indicator)
    print(f"Fetching WHO GHO {indicator}...")
    data = fetch_gho(indicator, top=args.top if args.top > 0 else None)
    data["indicator"] = indicator
    save_data(data, args.out)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
