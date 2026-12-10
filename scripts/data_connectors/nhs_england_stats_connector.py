"""Helpers for NHS England statistics pages that publish rolling CSV attachments."""

from __future__ import annotations

import html
import io
import re
from typing import Iterable, Optional
from urllib.parse import urljoin

import pandas as pd
import requests


def _strip_html(value: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", str(value or "")).split())


def _normalize_column_name(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower())
    return normalized.strip("_")


def _tokenize(value: object, max_len: int = 24) -> str:
    token = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower()).strip("_")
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


def resolve_latest_csv_attachment(
    page_html: str,
    page_url: str,
    *,
    label_pattern: str,
) -> tuple[str, str]:
    anchors = re.findall(
        r"<a[^>]+href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
        page_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    candidates: list[tuple[str, str]] = []
    for href, label_html in anchors:
        label = html.unescape(_strip_html(label_html))
        resolved = urljoin(page_url, html.unescape(href))
        if not resolved.lower().endswith(".csv"):
            continue
        if not re.search(label_pattern, label, flags=re.IGNORECASE):
            continue
        candidates.append((label, resolved))
    if not candidates:
        raise ValueError(f"No CSV attachment matched pattern '{label_pattern}' on {page_url}")
    return candidates[0]


def fetch_latest_csv_attachment(
    page_url: str,
    *,
    label_pattern: str,
    timeout: int = 60,
) -> tuple[pd.DataFrame, str, str]:
    page_response = requests.get(page_url, timeout=timeout)
    page_response.raise_for_status()
    label, csv_url = resolve_latest_csv_attachment(page_response.text, page_url, label_pattern=label_pattern)

    csv_response = requests.get(csv_url, timeout=timeout)
    csv_response.raise_for_status()
    dataframe = pd.read_csv(io.BytesIO(csv_response.content))
    return dataframe, csv_url, label


def _coerce_numeric(frame: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    usable: list[str] = []
    for column in columns:
        numeric = pd.to_numeric(frame[column].astype(str).str.replace(",", "", regex=False), errors="coerce")
        if numeric.notna().sum() == 0:
            continue
        frame[column] = numeric
        usable.append(column)
    return usable


def normalize_ae_monthly_rows(
    df: pd.DataFrame,
    *,
    indicator_prefix: str = "nhs_ae",
    country_code: str = "GBR",
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    empty = pd.DataFrame(
        columns=[
            "country",
            "indicator",
            "year",
            "value",
            "period",
            "metric",
            "category",
            "organization_code",
            "organization_name",
            "parent_org",
        ]
    )
    if df is None or df.empty:
        return empty

    frame = df.copy()
    frame.columns = [_normalize_column_name(column) for column in frame.columns]
    if max_rows is not None and int(max_rows) > 0:
        frame = frame.head(int(max_rows))

    id_columns = {"period", "org_code", "parent_org", "org_name"}
    metric_columns = [column for column in frame.columns if column not in id_columns]
    metric_columns = _coerce_numeric(frame, metric_columns)
    if not metric_columns:
        return empty

    melted = frame.melt(
        id_vars=[column for column in ["period", "org_code", "parent_org", "org_name"] if column in frame.columns],
        value_vars=metric_columns,
        var_name="metric",
        value_name="value",
    )
    melted = melted[melted["value"].notna()].copy()
    if melted.empty:
        return empty

    melted["year"] = melted["period"].apply(_extract_year)
    melted = melted[melted["year"].notna()].copy()
    if melted.empty:
        return empty
    melted["year"] = melted["year"].astype(int)

    def classify_metric(metric: str) -> str:
        lowered = metric.lower()
        if "over_4hrs" in lowered:
            return "breach_pressure"
        if "waited_12" in lowered or "waited_4_12" in lowered:
            return "dta_to_admission_delay"
        if "emergency_admissions" in lowered:
            return "emergency_admission"
        if "booked_appointments" in lowered:
            return "booked_attendance"
        return "attendance_volume"

    melted["country"] = str(country_code).strip().upper() or "GBR"
    melted["indicator"] = melted["metric"].apply(lambda value: f"{_tokenize(indicator_prefix)}.{_tokenize(value, max_len=48)}")
    melted["category"] = melted["metric"].apply(classify_metric)
    melted["organization_code"] = melted["org_code"].astype(str) if "org_code" in melted.columns else None
    melted["organization_name"] = melted["org_name"].astype(str) if "org_name" in melted.columns else None
    melted["parent_org"] = melted["parent_org"].astype(str) if "parent_org" in melted.columns else None

    output = melted[
        [
            "country",
            "indicator",
            "year",
            "value",
            "period",
            "metric",
            "category",
            "organization_code",
            "organization_name",
            "parent_org",
        ]
    ].copy()
    return output.reset_index(drop=True)


def normalize_iucadc_rows(
    df: pd.DataFrame,
    *,
    indicator_prefix: str = "nhs_iucadc",
    country_code: str = "GBR",
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    empty = pd.DataFrame(
        columns=[
            "country",
            "indicator",
            "year",
            "value",
            "period",
            "metric",
            "category",
            "organization_code",
            "organization_name",
            "contract_code",
            "contract_name",
            "day",
        ]
    )
    if df is None or df.empty:
        return empty

    frame = df.copy()
    frame.columns = [_normalize_column_name(column) for column in frame.columns]
    if max_rows is not None and int(max_rows) > 0:
        frame = frame.head(int(max_rows))

    if "value" not in frame.columns or "item_number" not in frame.columns:
        return empty

    frame["value"] = pd.to_numeric(frame["value"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    frame = frame[frame["value"].notna()].copy()
    if frame.empty:
        return empty

    if "date" in frame.columns:
        frame["year"] = pd.to_datetime(frame["date"], errors="coerce", dayfirst=True).dt.year
    else:
        frame["year"] = frame.get("reporting_period", "").apply(_extract_year)
    frame = frame[frame["year"].notna()].copy()
    if frame.empty:
        return empty
    frame["year"] = frame["year"].astype(int)

    frame["country"] = str(country_code).strip().upper() or "GBR"
    frame["metric"] = frame["item_number"].astype(str)
    frame["indicator"] = frame["metric"].apply(lambda value: f"{_tokenize(indicator_prefix)}.{_tokenize(value, max_len=32)}")
    frame["category"] = frame["metric"].str.slice(0, 1).str.upper()
    frame["period"] = frame["reporting_period"].astype(str) if "reporting_period" in frame.columns else ""
    frame["organization_code"] = frame["org_code"].astype(str) if "org_code" in frame.columns else None
    frame["organization_name"] = frame["org_name"].astype(str) if "org_name" in frame.columns else None
    frame["contract_code"] = frame["contract_code"].astype(str) if "contract_code" in frame.columns else None
    frame["contract_name"] = frame["contract_name"].astype(str) if "contract_name" in frame.columns else None
    frame["day"] = frame["day"].astype(str) if "day" in frame.columns else None

    output = frame[
        [
            "country",
            "indicator",
            "year",
            "value",
            "period",
            "metric",
            "category",
            "organization_code",
            "organization_name",
            "contract_code",
            "contract_name",
            "day",
        ]
    ].copy()
    return output.reset_index(drop=True)
