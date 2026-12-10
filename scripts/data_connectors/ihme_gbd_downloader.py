"""IHME GBD results fetcher via direct HTTP + stream download support.

Usage:
  python ihme_gbd_downloader.py --url "<csv_export_url>" --out data/gbd/depression_prevalence.csv

Note: IHME GBD Results tool allows CSV exports. Use --url with a direct export link.
Alternatively, check if data is available on IHME's data API or GBD Compare endpoints.

Example IHME GBD data sources:
  - GBD Results Tool: http://healthdata.org/gbd/results
  - GBD Compare API (beta): Check IHME documentation
"""
import argparse
import requests
import os
import pandas as pd
from typing import Optional


def download_url(url: str, out: str, timeout: int = 60):
    """Download file from URL with streaming."""
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(out, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    print(f'Downloaded {os.path.getsize(out)} bytes')


def infer_format(path: str) -> str:
    """Infer file format from extension."""
    if path.endswith('.csv'):
        return 'csv'
    elif path.endswith('.xlsx') or path.endswith('.xls'):
        return 'excel'
    return 'unknown'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', required=True, help='Direct URL to GBD export or data source')
    p.add_argument('--out', required=True, help='Output file path (csv, xlsx, etc.)')
    p.add_argument('--verify-ssl', action='store_true', default=True, help='Verify SSL certificates')
    args = p.parse_args()

    print(f'Downloading GBD data from {args.url}...')
    try:
        download_url(args.url, args.out, timeout=120)
        # Try to read and report shape if CSV/Excel
        fmt = infer_format(args.out)
        if fmt == 'csv':
            df = pd.read_csv(args.out, nrows=5)
            print(f'Sample: {df.shape[0]} rows (preview), {df.shape[1]} columns')
        print(f'Saved to {args.out}')
    except Exception as e:
        print(f'Error: {e}')
        raise


if __name__ == '__main__':
    main()
