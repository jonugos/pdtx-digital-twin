"""BPI Challenge event-log connector (XES).

Usage:
  python bpi_challenge_connector.py --source "<url_or_file>" --out data/bpi/events.csv
"""

from __future__ import annotations

import argparse
import os
import re
from contextlib import contextmanager
from typing import Any, BinaryIO, Iterator, Optional
from xml.etree import ElementTree as ET

import pandas as pd
import requests


DEFAULT_BPI_SOURCE = (
    "https://data.4tu.nl/file/35ed7122-966a-484e-a0e1-749b64e3366d/"
    "864493d1-3a58-47f6-ad6f-27f95f995828"
)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _event_payload(event_element: ET.Element) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for child in list(event_element):
        tag = _strip_ns(child.tag)
        key = str(child.attrib.get("key", "")).strip()
        if not key:
            continue
        value = child.attrib.get("value")
        if tag in {"float", "int"} and value is not None:
            try:
                payload[key] = float(value)
            except ValueError:
                payload[key] = value
        elif tag == "boolean" and value is not None:
            payload[key] = str(value).strip().lower() in {"1", "true", "yes"}
        else:
            payload[key] = value
    return payload


def _coerce_timestamp(value: Any) -> Optional[pd.Timestamp]:
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed


@contextmanager
def _open_xes_stream(source: str, timeout: int = 120) -> Iterator[BinaryIO]:
    source_value = str(source).strip()
    if re.match(r"^https?://", source_value):
        response = requests.get(source_value, stream=True, timeout=timeout, allow_redirects=True)
        response.raise_for_status()
        response.raw.decode_content = True
        try:
            yield response.raw
        finally:
            response.close()
        return

    with open(source_value, "rb") as handle:
        yield handle


def parse_bpi_xes(
    source: str = DEFAULT_BPI_SOURCE,
    max_traces: Optional[int] = None,
    max_events: Optional[int] = None,
    source_label: str = "bpi_challenge",
    timeout: int = 120,
) -> pd.DataFrame:
    """
    Parse a BPI XES log into normalized event rows.

    Output columns:
      case_key, event_index, event_name, event_timestamp, resource, user,
      cumulative_net_worth_eur, wait_hours_since_prev, case_duration_hours, year, source
    """
    rows: list[dict[str, Any]] = []
    traces_processed = 0
    events_processed = 0
    stop = False

    with _open_xes_stream(source, timeout=timeout) as stream:
        for _, elem in ET.iterparse(stream, events=("end",)):
            if _strip_ns(elem.tag) != "trace":
                continue

            case_key: Optional[str] = None
            event_nodes: list[ET.Element] = []
            for child in list(elem):
                child_tag = _strip_ns(child.tag)
                if (
                    child_tag == "string"
                    and str(child.attrib.get("key", "")).strip() == "concept:name"
                    and not case_key
                ):
                    case_key = str(child.attrib.get("value", "")).strip() or None
                elif child_tag == "event":
                    event_nodes.append(child)

            if not case_key:
                case_key = f"trace_{traces_processed + 1}"

            previous_ts: Optional[pd.Timestamp] = None
            for index, event_node in enumerate(event_nodes, start=1):
                event = _event_payload(event_node)
                ts = _coerce_timestamp(event.get("time:timestamp"))
                wait_hours_since_prev: Optional[float] = None
                if ts is not None and previous_ts is not None:
                    wait_hours_since_prev = max(0.0, (ts - previous_ts).total_seconds() / 3600.0)
                if ts is not None:
                    previous_ts = ts

                rows.append(
                    {
                        "case_key": case_key,
                        "event_index": index,
                        "event_name": event.get("concept:name"),
                        "event_timestamp": ts.isoformat() if ts is not None else event.get("time:timestamp"),
                        "resource": event.get("org:resource"),
                        "user": event.get("User"),
                        "cumulative_net_worth_eur": event.get("Cumulative net worth (EUR)"),
                        "wait_hours_since_prev": wait_hours_since_prev,
                        "source": source_label,
                    }
                )

                events_processed += 1
                if max_events is not None and max_events > 0 and events_processed >= max_events:
                    stop = True
                    break

            traces_processed += 1
            elem.clear()
            if stop:
                break
            if max_traces is not None and max_traces > 0 and traces_processed >= max_traces:
                break

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "case_key",
                "event_index",
                "event_name",
                "event_timestamp",
                "resource",
                "user",
                "cumulative_net_worth_eur",
                "wait_hours_since_prev",
                "case_duration_hours",
                "year",
                "source",
            ]
        )

    event_ts = pd.to_datetime(df["event_timestamp"], errors="coerce", utc=True)
    durations = (
        pd.DataFrame({"case_key": df["case_key"], "event_ts": event_ts})
        .dropna(subset=["event_ts"])
        .groupby("case_key", as_index=False)["event_ts"]
        .agg(min="min", max="max")
    )
    if not durations.empty:
        durations["case_duration_hours"] = (
            durations["max"] - durations["min"]
        ).dt.total_seconds() / 3600.0
        df = df.merge(
            durations[["case_key", "case_duration_hours"]],
            on="case_key",
            how="left",
        )
    else:
        df["case_duration_hours"] = None

    df["year"] = event_ts.dt.year
    df["cumulative_net_worth_eur"] = pd.to_numeric(df["cumulative_net_worth_eur"], errors="coerce")
    df["event_index"] = pd.to_numeric(df["event_index"], errors="coerce").fillna(0).astype(int)
    return df[
        [
            "case_key",
            "event_index",
            "event_name",
            "event_timestamp",
            "resource",
            "user",
            "cumulative_net_worth_eur",
            "wait_hours_since_prev",
            "case_duration_hours",
            "year",
            "source",
        ]
    ].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DEFAULT_BPI_SOURCE, help="BPI source URL or local XES file path")
    parser.add_argument("--max-traces", type=int, default=0, help="Optional max traces to parse")
    parser.add_argument("--max-events", type=int, default=0, help="Optional max events to parse")
    parser.add_argument("--source-label", default="bpi_challenge", help="Source label for output rows")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    print(f"Parsing BPI source {args.source} ...")
    df = parse_bpi_xes(
        source=args.source,
        max_traces=args.max_traces if args.max_traces > 0 else None,
        max_events=args.max_events if args.max_events > 0 else None,
        source_label=args.source_label,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
