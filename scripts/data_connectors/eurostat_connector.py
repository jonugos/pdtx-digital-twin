"""Eurostat connector with SDMX + HTTP fallback.

Usage:
  python eurostat_connector.py --code demo_r_pjangrp3 --out data/eurostat/demo_r_pjangrp3.csv
  python eurostat_connector.py --code hlth_silc_05 --out data/eurostat/health_insurance.csv

Docs:
  - https://ec.europa.eu/eurostat/web/user-guides/data-browser/api-data-access/api-introduction
  - https://pandasdmx.readthedocs.io/
"""

import argparse
import os
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

EUROSTAT_SDMX_BASE = "https://ec.europa.eu/eurostat/sdmx/rest"
EUROSTAT_STATS_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"


def fetch_eurostat(code: str, *, filters: Optional[Dict[str, str]] = None) -> object:
    """Fetch dataset via pandasdmx when available, otherwise return JSON payload."""
    try:
        import pandasdmx as sdmx  # type: ignore[import-not-found]

        client = sdmx.Client("EUROSTAT", backend=EUROSTAT_SDMX_BASE)
        key = {"FREQ": "A"}
        dataset = client.get(f"data/{code}", key=key)
        return dataset
    except Exception:
        return fetch_eurostat_json(code, filters=filters)


def fetch_eurostat_json(code: str, *, filters: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Fetch dataset from official Eurostat statistics API."""
    params: Dict[str, str] = {"format": "JSON"}
    if filters:
        for key, value in filters.items():
            if value is None:
                continue
            normalized = str(value).strip()
            if normalized:
                params[key] = normalized

    url = f"{EUROSTAT_STATS_BASE}/{code}"
    response = requests.get(url, params=params, timeout=45)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Eurostat response must be a JSON object")
    return payload


def _decode_position(position: int, sizes: List[int]) -> List[int]:
    coords: List[int] = []
    remainder = position
    for size in reversed(sizes):
        if size <= 0:
            coords.append(0)
        else:
            coords.append(remainder % size)
            remainder //= size
    coords.reverse()
    return coords


def _extract_dim_values(payload: Dict[str, Any], dim_name: str, expected_size: int) -> List[str]:
    dimension = (payload.get("dimension") or {}).get(dim_name, {})
    category = dimension.get("category", {}) if isinstance(dimension, dict) else {}
    index_map = category.get("index", {}) if isinstance(category, dict) else {}

    value_by_position: Dict[int, str] = {}
    if isinstance(index_map, dict):
        for key, value in index_map.items():
            try:
                value_by_position[int(value)] = str(key)
            except Exception:
                continue

    if not value_by_position:
        return [str(i) for i in range(expected_size)]

    values = []
    for idx in range(expected_size):
        values.append(value_by_position.get(idx, str(idx)))
    return values


def _rows_from_stats_payload(payload: Dict[str, Any], indicator: str) -> pd.DataFrame:
    ids = payload.get("id") or []
    sizes = payload.get("size") or []
    values = payload.get("value") or {}

    if not isinstance(ids, list) or not isinstance(sizes, list) or not isinstance(values, dict):
        return pd.DataFrame(columns=["country", "indicator", "year", "value"])

    if len(ids) != len(sizes) or len(ids) == 0:
        return pd.DataFrame(columns=["country", "indicator", "year", "value"])

    dim_values: Dict[str, List[str]] = {}
    for dim_name, dim_size in zip(ids, sizes):
        try:
            expected_size = int(dim_size)
        except Exception:
            expected_size = 0
        dim_values[dim_name] = _extract_dim_values(payload, str(dim_name), expected_size)

    rows: List[Dict[str, Any]] = []
    for key, raw_value in values.items():
        try:
            position = int(key)
        except Exception:
            continue
        coords = _decode_position(position, [int(size) for size in sizes])
        dims: Dict[str, str] = {}
        for dim_name, coord in zip(ids, coords):
            options = dim_values.get(str(dim_name), [])
            dims[str(dim_name)] = options[coord] if 0 <= coord < len(options) else str(coord)

        country = dims.get("geo") or dims.get("country")
        year_raw = dims.get("time") or dims.get("TIME_PERIOD")
        year_value: Any
        if year_raw is not None and str(year_raw).isdigit():
            year_value = int(year_raw)
        else:
            year_value = year_raw

        rows.append(
            {
                "country": country,
                "indicator": indicator,
                "year": year_value,
                "value": raw_value,
            }
        )

    return pd.DataFrame(rows, columns=["country", "indicator", "year", "value"])


def to_indicator_rows(data: Any, indicator: str) -> pd.DataFrame:
    """Normalize Eurostat payloads into country, indicator, year, value rows."""
    if data is None:
        return pd.DataFrame(columns=["country", "indicator", "year", "value"])

    if isinstance(data, dict):
        return _rows_from_stats_payload(data, indicator)

    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, pd.Series):
        if isinstance(data.index, pd.MultiIndex):
            rows: List[Dict[str, Any]] = []
            index_names = [name or f"dim_{idx}" for idx, name in enumerate(data.index.names)]
            for key_tuple, value in data.items():
                dims = dict(zip(index_names, key_tuple if isinstance(key_tuple, tuple) else (key_tuple,)))
                country = dims.get("geo") or dims.get("country") or dims.get("GEO")
                year = dims.get("time") or dims.get("TIME_PERIOD") or dims.get("year")
                rows.append(
                    {
                        "country": country,
                        "indicator": indicator,
                        "year": int(year) if year is not None and str(year).isdigit() else year,
                        "value": value,
                    }
                )
            return pd.DataFrame(rows, columns=["country", "indicator", "year", "value"])

        return pd.DataFrame(
            {
                "country": [None] * len(data),
                "indicator": [indicator] * len(data),
                "year": list(data.index),
                "value": list(data.values),
            }
        )
    else:
        return pd.DataFrame(columns=["country", "indicator", "year", "value"])

    lowered = {str(col).lower(): col for col in df.columns}
    country_col = lowered.get("country") or lowered.get("geo")
    year_col = lowered.get("year") or lowered.get("time") or lowered.get("time_period")
    value_col = lowered.get("value")

    if value_col and country_col and year_col:
        out = df[[country_col, year_col, value_col]].copy()
        out.columns = ["country", "year", "value"]
        out["indicator"] = indicator
        return out[["country", "indicator", "year", "value"]]

    if "value" not in df.columns:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if numeric_cols:
            df = df.rename(columns={numeric_cols[0]: "value"})
    if "country" not in df.columns:
        df["country"] = None
    if "year" not in df.columns:
        df["year"] = None
    df["indicator"] = indicator
    return df[["country", "indicator", "year", "value"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", required=True, help="Eurostat dataset code (e.g., demo_r_pjangrp3)")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    print(f"Fetching Eurostat dataset {args.code}...")
    try:
        fetched = fetch_eurostat(args.code)
        if hasattr(fetched, "data"):
            raw = fetched.data.to_pandas()
        else:
            raw = fetched
        df = to_indicator_rows(raw, args.code)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"Saved {len(df)} rows to {args.out}")
    except Exception as exc:
        print(f"Error: {exc}")
        raise


if __name__ == "__main__":
    main()
