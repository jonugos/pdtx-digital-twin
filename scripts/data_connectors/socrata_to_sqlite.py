"""Fetch a Socrata dataset and write to a local SQLite DB table.

Usage:
  python socrata_to_sqlite.py --domain data.cdc.gov --dataset 6jwg-4k37 --out-db data/socrata_pull/data.db --table public_health --limit 5000

Notes:
- Uses `sodapy` when available; otherwise falls back to direct SODA HTTP requests.
- Safe for scheduled runs; the script appends new rows by default or can replace the table.
"""

import argparse
import os
import sqlite3
from typing import Optional

import pandas as pd
import requests


def normalize_domain(domain: str) -> str:
    normalized = domain.strip()
    if normalized.startswith("http://"):
        normalized = normalized[len("http://"):]
    if normalized.startswith("https://"):
        normalized = normalized[len("https://"):]
    return normalized.split("/", 1)[0]


def _fetch_with_http(domain: str, dataset: str, limit: int = 1000, app_token: Optional[str] = None):
    base_domain = normalize_domain(domain)
    url = f"https://{base_domain}/resource/{dataset}.json"
    headers = {}
    if app_token:
        headers["X-App-Token"] = app_token
    response = requests.get(url, params={"$limit": int(limit)}, headers=headers, timeout=45)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("Socrata response payload must be a list")
    return payload


def fetch_socrata(domain: str, dataset: str, limit: int = 1000, app_token: Optional[str] = None):
    try:
        from sodapy import Socrata  # type: ignore[import-not-found]

        client = Socrata(normalize_domain(domain), app_token)
        return client.get(dataset, limit=limit)
    except Exception:
        return _fetch_with_http(domain, dataset, limit=limit, app_token=app_token)


def rows_to_dataframe(rows):
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col].where(pd.notnull(df[col])), errors="ignore")
        except Exception:
            pass
    return df


def ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def write_to_sqlite(df: pd.DataFrame, db_path: str, table: str, replace: bool = False):
    ensure_dir(db_path)
    conn = sqlite3.connect(db_path)
    try:
        if df.empty:
            print("No rows to write")
            return
        if replace:
            df.to_sql(table, conn, if_exists="replace", index=False)
        else:
            df.to_sql(table, conn, if_exists="append", index=False)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out-db", required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--app-token", default=None, help="Optional Socrata app token")
    parser.add_argument("--replace", action="store_true", help="Replace table instead of append")
    args = parser.parse_args()

    print(f"Fetching from {args.domain} dataset {args.dataset} (limit={args.limit})")
    rows = fetch_socrata(args.domain, args.dataset, args.limit, args.app_token)
    df = rows_to_dataframe(rows)
    print(f"Fetched {len(df)} rows; writing to {args.out_db} table {args.table} (replace={args.replace})")
    write_to_sqlite(df, args.out_db, args.table, replace=args.replace)
    print("Done")


if __name__ == "__main__":
    main()
