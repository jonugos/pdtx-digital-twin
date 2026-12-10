"""Simple Socrata connector using sodapy.

Usage:
  python socrata_connector.py --domain data.cms.gov --dataset resource_identifier --out sample.csv --limit 1000

Note: install `sodapy` (`pip install sodapy`).
"""
import argparse
import csv


def fetch(domain: str, dataset: str, limit: int = 1000):
    try:
        from sodapy import Socrata
    except ImportError as exc:
        raise ImportError("sodapy required; install with: pip install sodapy") from exc
    client = Socrata(domain, None)
    return client.get(dataset, limit=limit)


def write_csv(rows, outpath: str):
    if not rows:
        print('No rows returned')
        return
    keys = list(rows[0].keys())
    with open(outpath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--domain', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, default=1000)
    args = p.parse_args()

    rows = fetch(args.domain, args.dataset, args.limit)
    write_csv(rows, args.out)
    print(f'Wrote {len(rows)} rows to {args.out}')


if __name__ == '__main__':
    main()
