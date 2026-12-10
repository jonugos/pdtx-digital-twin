"""
Data Ingester Service

Orchestrates all data connectors and coordinates ingestion pipeline.
"""

import asyncio
import logging
import os
import re
import sys
from typing import Any, Dict, Optional
from datetime import datetime
from pathlib import Path
import pandas as pd
import requests

from .config import DATASETS, ETL_CONFIG
from .validator import validate_dataset
from .loader import load_regional_indicators_to_db, load_to_parquet
from .source_reliability import SourceReliabilityService

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _ensure_repo_root_on_path() -> None:
    """
    Allow imports from top-level `scripts/` when backend is started from `backend/`.
    """
    repo_root = Path(__file__).resolve().parents[3]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


_ensure_repo_root_on_path()


class IngestionSkipped(Exception):
    """Raised when ingestion should be skipped due to missing runtime prerequisites."""


class DataIngester:
    """
    Coordinates data ingestion from all sources.
    
    Fetches, validates, and loads data from:
    - Socrata (CMS provider data)
    - Eurostat (EU health indicators)
    - WHO GHO (global health observatory)
    - World Bank Indicators (health financing/system capacity)
    - ONS Dataset API (operational context indicators)
    - NHS A&E monthly statistics (official operational attachment feed)
    - NHS IUCADC monthly statistics (official urgent-care attachment feed)
    - IHME GBD (disease burden)
    - NHS WLMDS (waiting-list operational indicators)
    - BPI Challenge (event-log process traces)
    - Synthea (synthetic patients)
    - FHIR sandbox (staging outcome observations)
    """
    
    def __init__(self, base_path: str = "data"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.config = ETL_CONFIG
        self.results = {}

    @staticmethod
    def _normalize_profile_token(value: str) -> str:
        token = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value).strip().lower())
        token = token.strip("._-")
        if not token:
            return "profile"
        return token[:48]
    
    async def ingest_all(self) -> Dict[str, Dict]:
        """
        Run all enabled connectors in parallel.
        
        Returns dict with status for each dataset.
        """
        enabled_sources = [name for name, cfg in DATASETS.items() if cfg.get("enabled", True)]
        return await self.ingest_sources(enabled_sources)

    async def ingest_sources(self, sources: list[str]) -> Dict[str, Dict]:
        """
        Run a selected list of connectors in parallel.
        Disabled sources are marked as skipped.
        """
        logger.info("=" * 60)
        logger.info("Starting ETL Pipeline")
        logger.info("=" * 60)
        
        tasks = []
        run_sources: list[str] = []
        self.results = {}
        
        for source in sources:
            config = DATASETS.get(source)
            if not config:
                self.results[source] = {
                    "status": "unknown",
                    "error": f"Unknown dataset: {source}",
                    "timestamp": datetime.now().isoformat(),
                }
                continue

            if not config.get("enabled", True):
                self.results[source] = {
                    "status": "skipped",
                    "message": "Source is disabled in DATASETS config.",
                    "timestamp": datetime.now().isoformat(),
                }
                self._persist_source_reliability(source, self.results[source])
                logger.info(f"[SKIPPED] {source}: Source is disabled in DATASETS config.")
                continue

            tasks.append(self._ingest_dataset(source))
            run_sources.append(source)
        
        results = await asyncio.gather(*tasks, return_exceptions=True) if tasks else []
        
        for source, result in zip(run_sources, results):
            if isinstance(result, Exception):
                self.results[source] = {
                    "status": "failed",
                    "error": str(result),
                    "timestamp": datetime.now().isoformat(),
                }
                logger.error(f"[FAILED] {source}: {result}")
            else:
                self.results[source] = result
                source_status = str(result.get("status", "unknown")).lower()
                if source_status == "failed":
                    logger.error(
                        f"[FAILED] {source}: {result.get('error') or result.get('message') or 'ingestion failed'}"
                    )
                else:
                    logger.info(f"[OK] {source}: {result.get('message', 'success')}")

            self._persist_source_reliability(source, self.results[source])
        
        logger.info("=" * 60)
        logger.info("ETL Pipeline Complete")
        logger.info("=" * 60)
        return self.results
    
    async def _ingest_dataset(self, name: str) -> Dict:
        """Ingest a single dataset with validation and loading."""
        config = DATASETS.get(name)
        if not config:
            return {"status": "unknown", "error": f"Unknown dataset: {name}"}

        try:
            logger.info(f"Starting ingest: {name}")

            # Step 1: Fetch data
            try:
                data = await self._fetch_dataset(name)
            except IngestionSkipped as skipped_exc:
                return {
                    "status": "skipped_config",
                    "rows": 0,
                    "issues": [str(skipped_exc)],
                    "message": str(skipped_exc),
                    "timestamp": datetime.now().isoformat(),
                }
            if data is None:
                return {
                    "status": "failed",
                    "error": "Fetch returned None",
                    "timestamp": datetime.now().isoformat()
                }
            
            if isinstance(data, str):
                # Path to CSV/parquet
                logger.debug(f"Fetched {name} to {data}")
                data = pd.read_csv(data) if data.endswith(".csv") else pd.read_parquet(data)
            
            row_count = len(data)
            logger.info(f"Fetched {row_count} rows from {name}")

            profile_rows: Dict[str, int] = {}
            profile_metadata: Dict[str, Dict[str, Optional[str]]] = {}
            if (
                name == "ons_dataset_api"
                and isinstance(data, pd.DataFrame)
                and "profile_id" in data.columns
            ):
                profile_series = data["profile_id"].dropna().astype(str)
                if not profile_series.empty:
                    profile_rows = {
                        str(profile_id): int(count)
                        for profile_id, count in profile_series.value_counts().items()
                    }
                    for profile_id, frame in data.groupby("profile_id", dropna=True):
                        if frame.empty:
                            continue
                        first_row = frame.iloc[0]
                        profile_key = str(profile_id)
                        profile_metadata[profile_key] = {
                            "dataset": str(first_row.get("dataset") or "").strip() or None,
                            "edition": str(first_row.get("edition") or "").strip() or None,
                            "version": str(first_row.get("version") or "").strip() or None,
                        }
            
            # Step 2: Validate
            valid, issues = validate_dataset(name, data)
            if not valid:
                logger.warning(f"Validation issues for {name}: {'; '.join(issues)}")
                # Continue with partial data; don't fail
            
            # Step 3: Load to output location
            target = config.get("target")
            if target:
                load_to_parquet(data, target)

            db_sync = self._sync_dataset_to_operational_db(name, data)
            source_attachment_url = data.attrs.get("source_attachment_url") if isinstance(data, pd.DataFrame) else None
            source_attachment_label = data.attrs.get("source_attachment_label") if isinstance(data, pd.DataFrame) else None
            
            return {
                "status": "success",
                "rows": row_count,
                "target": target,
                "valid": valid,
                "issues": issues,
                "profile_count": len(profile_rows) if profile_rows else None,
                "profile_rows": profile_rows or None,
                "profile_metadata": profile_metadata or None,
                "source_attachment_url": source_attachment_url,
                "source_attachment_label": source_attachment_label,
                "db_sync": db_sync,
                "timestamp": datetime.now().isoformat(),
                "message": f"Loaded {row_count} rows to {target}"
            }
        
        except Exception as e:
            logger.error(f"Failed to ingest {name}: {e}", exc_info=True)
            return {
                "status": "failed",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    async def _fetch_dataset(self, name: str) -> Optional[pd.DataFrame]:
        """
        Fetch dataset from source.
        
        Delegates to appropriate connector based on source type.
        """
        if name == "socrata":
            return await self._fetch_socrata()
        elif name == "eurostat":
            return await self._fetch_eurostat()
        elif name == "who_gho":
            return await self._fetch_who()
        elif name == "world_bank_health_expenditure":
            return await self._fetch_world_bank()
        elif name == "ons_dataset_api":
            return await self._fetch_ons_dataset()
        elif name == "gbd":
            return await self._fetch_gbd()
        elif name == "nhs_wlmds":
            return await self._fetch_nhs_wlmds()
        elif name == "nhs_ae_monthly":
            return await self._fetch_nhs_ae_monthly()
        elif name == "nhs_iucadc":
            return await self._fetch_nhs_iucadc()
        elif name == "bpi_challenge":
            return await self._fetch_bpi_challenge()
        elif name == "synthea":
            return await self._fetch_synthea()
        elif name == "fhir_sandbox":
            return await self._fetch_fhir_sandbox()
        else:
            raise ValueError(f"Unknown dataset: {name}")

    async def _fetch_world_bank(self) -> Optional[pd.DataFrame]:
        """Fetch World Bank health-system indicators by country/year."""
        cfg = DATASETS.get("world_bank_health_expenditure", {})
        base_url = str(cfg.get("url") or "https://api.worldbank.org/v2").rstrip("/")
        countries_raw = cfg.get("countries") or []
        indicators_raw = cfg.get("indicators") or []

        countries = [str(item).strip().upper() for item in countries_raw if str(item).strip()]
        indicators = [str(item).strip().upper() for item in indicators_raw if str(item).strip()]

        if not countries or not indicators:
            logger.warning("World Bank connector missing countries or indicators configuration; skipping.")
            return None

        def fetch_country_indicator(country_code: str, indicator_code: str) -> list[dict]:
            endpoint = f"{base_url}/country/{country_code}/indicator/{indicator_code}"
            params = {"format": "json", "per_page": 200, "mrv": 20}
            response = requests.get(endpoint, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[1], list):
                return []
            rows: list[dict] = []
            for item in payload[1]:
                if not isinstance(item, dict):
                    continue
                value = item.get("value")
                if value is None:
                    continue
                year_raw = str(item.get("date", "")).strip()
                if not year_raw:
                    continue
                try:
                    year = int(year_raw)
                except ValueError:
                    continue
                try:
                    numeric_value = float(value)
                except (TypeError, ValueError):
                    continue
                rows.append(
                    {
                        "country": country_code,
                        "indicator": indicator_code,
                        "year": year,
                        "value": numeric_value,
                        "country_name": (item.get("country") or {}).get("value"),
                        "indicator_name": (item.get("indicator") or {}).get("value"),
                        "decimal": item.get("decimal"),
                    }
                )
            return rows

        fetched_rows: list[dict] = []
        for country in countries:
            for indicator in indicators:
                try:
                    rows = await asyncio.to_thread(fetch_country_indicator, country, indicator)
                except Exception as exc:
                    logger.warning("World Bank fetch failed for %s/%s: %s", country, indicator, exc)
                    continue
                fetched_rows.extend(rows)

        if not fetched_rows:
            logger.warning("World Bank connector returned no rows.")
            return None

        frame = pd.DataFrame(fetched_rows)
        if frame.empty:
            return None
        frame = frame.sort_values(["country", "indicator", "year"]).drop_duplicates(
            subset=["country", "indicator", "year"],
            keep="last",
        )
        return frame.reset_index(drop=True)

    async def _fetch_ons_dataset(self) -> Optional[pd.DataFrame]:
        """
        Fetch ONS observations and normalize into indicator rows.

        Supports multiple explicit mapping profiles so one connector can ingest
        several ONS datasets under a single telemetry surface.
        """
        cfg = DATASETS.get("ons_dataset_api", {})
        base_url = str(cfg.get("url") or "https://api.beta.ons.gov.uk/v1").rstrip("/")

        def normalize_dimension_map(raw: Any) -> Dict[str, str]:
            normalized: Dict[str, str] = {}
            if isinstance(raw, dict):
                for key, value in raw.items():
                    dim = str(key).strip().lower()
                    option = str(value).strip()
                    if dim and option:
                        normalized[dim] = option
            return normalized

        def normalize_indicator_token(value: str) -> str:
            token = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value).strip().lower())
            return token.strip("_")

        profiles_raw = cfg.get("profiles")
        configured_profiles: list[Dict[str, Any]] = []
        if isinstance(profiles_raw, list):
            configured_profiles = [profile for profile in profiles_raw if isinstance(profile, dict)]

        if not configured_profiles:
            configured_profiles = [
                {
                    "profile_id": "default",
                    "dataset_id": str(cfg.get("dataset_id") or os.getenv("ONS_DATASET_ID", "")).strip(),
                    "edition": str(cfg.get("edition") or os.getenv("ONS_EDITION", "time-series")).strip() or "time-series",
                    "version": cfg.get("version"),
                    "wildcard_dim": str(cfg.get("wildcard_dim") or os.getenv("ONS_WILDCARD_DIM", "time")).strip() or "time",
                    "fixed_dimensions": normalize_dimension_map(cfg.get("fixed_dimensions")),
                    "mapping": {
                        "country_dimension": "geography",
                        "period_dimension": "time",
                        "indicator_prefix": str(cfg.get("dataset_id") or "ons_dataset"),
                        "indicator_dimensions": ["measureofwellbeing"],
                    },
                }
            ]

        fixed_dimensions_env = str(os.getenv("ONS_FIXED_DIMENSIONS", "")).strip()
        env_fixed_dimensions: Dict[str, str] = {}
        if fixed_dimensions_env:
            for token in fixed_dimensions_env.split(","):
                pair = token.strip()
                if not pair or "=" not in pair:
                    continue
                key, value = pair.split("=", 1)
                dim = key.strip().lower()
                option = value.strip()
                if dim and option:
                    env_fixed_dimensions[dim] = option

        def fetch_json(url: str, *, timeout: int = 45) -> Dict[str, Any]:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("ONS API response must be a JSON object")
            return payload

        def resolve_version_id(dataset_id: str, edition: str, configured_version: Any) -> str:
            version = str(configured_version).strip() if configured_version is not None else ""
            if version:
                return version
            edition_url = f"{base_url}/datasets/{dataset_id}/editions/{edition}"
            payload = fetch_json(edition_url, timeout=30)
            latest_link = payload.get("links", {}).get("latest_version", {})
            latest_id = str(latest_link.get("id", "")).strip()
            if latest_id:
                return latest_id
            href = str(latest_link.get("href", "")).strip()
            if href:
                match = re.search(r"/versions/([^/]+)$", href)
                if match:
                    return match.group(1)
            raise IngestionSkipped(
                f"Unable to resolve latest ONS dataset version for '{dataset_id}'. Configure version explicitly."
            )

        async def fetch_profile(profile_raw: Dict[str, Any], index: int) -> Optional[pd.DataFrame]:
            dataset_id = str(profile_raw.get("dataset_id", "")).strip()
            if not dataset_id:
                raise IngestionSkipped(f"ONS profile[{index}] is missing dataset_id.")

            profile_id = str(profile_raw.get("profile_id", "")).strip() or f"profile_{index + 1}"
            edition = str(profile_raw.get("edition", "time-series")).strip() or "time-series"
            wildcard_dim = str(profile_raw.get("wildcard_dim", "time")).strip().lower() or "time"
            mapping_cfg = profile_raw.get("mapping") if isinstance(profile_raw.get("mapping"), dict) else {}
            mapping: Dict[str, Any] = dict(mapping_cfg)
            fixed_dimensions = normalize_dimension_map(profile_raw.get("fixed_dimensions"))
            for key, value in env_fixed_dimensions.items():
                fixed_dimensions.setdefault(key, value)

            resolved_version = await asyncio.to_thread(
                resolve_version_id,
                dataset_id,
                edition,
                profile_raw.get("version"),
            )

            version_url = f"{base_url}/datasets/{dataset_id}/editions/{edition}/versions/{resolved_version}"
            version_payload = await asyncio.to_thread(fetch_json, version_url, timeout=30)

            dimension_names: list[str] = []
            for item in version_payload.get("dimensions", []):
                if not isinstance(item, dict):
                    continue
                dimension_name = str(item.get("name", "")).strip().lower()
                if dimension_name:
                    dimension_names.append(dimension_name)

            if not dimension_names:
                raise IngestionSkipped(f"ONS profile '{profile_id}' has no selectable dimensions.")

            if wildcard_dim not in dimension_names:
                wildcard_dim = dimension_names[0]

            resolved_fixed_dimensions: Dict[str, str] = {}
            for dimension_name in dimension_names:
                if dimension_name == wildcard_dim:
                    continue
                configured_option = fixed_dimensions.get(dimension_name)
                if configured_option:
                    resolved_fixed_dimensions[dimension_name] = configured_option
                    continue

                options_url = f"{version_url}/dimensions/{dimension_name}/options?limit=1"
                options_payload = await asyncio.to_thread(fetch_json, options_url, timeout=30)
                options = options_payload.get("items")
                if not isinstance(options, list) or not options:
                    raise IngestionSkipped(
                        f"ONS profile '{profile_id}' cannot resolve option for dimension '{dimension_name}'."
                    )
                option = options[0]
                if not isinstance(option, dict):
                    raise IngestionSkipped(
                        f"ONS profile '{profile_id}' got malformed option payload for '{dimension_name}'."
                    )
                option_value = str(option.get("option", "")).strip() or str(option.get("id", "")).strip()
                if not option_value:
                    raise IngestionSkipped(
                        f"ONS profile '{profile_id}' got empty option for '{dimension_name}'."
                    )
                resolved_fixed_dimensions[dimension_name] = option_value

            observations_url = f"{version_url}/observations"
            query_params = {wildcard_dim: "*", **resolved_fixed_dimensions}
            response = await asyncio.to_thread(
                requests.get,
                observations_url,
                params=query_params,
                timeout=45,
            )
            response.raise_for_status()
            observations_payload = response.json()
            if not isinstance(observations_payload, dict):
                return None

            observations = observations_payload.get("observations")
            if not isinstance(observations, list) or not observations:
                logger.warning("ONS profile '%s' returned no observations.", profile_id)
                return None

            root_dimensions = observations_payload.get("dimensions")
            root_dimension_values: Dict[str, str] = {}
            if isinstance(root_dimensions, dict):
                for dim_key, dim_payload in root_dimensions.items():
                    dim_name = str(dim_key).strip().lower()
                    if not dim_name or not isinstance(dim_payload, dict):
                        continue
                    option_payload = dim_payload.get("option")
                    if not isinstance(option_payload, dict):
                        continue
                    option_id = str(option_payload.get("id", "")).strip()
                    option_label = str(option_payload.get("label", "")).strip()
                    if option_id:
                        root_dimension_values[dim_name] = option_id
                    elif option_label:
                        root_dimension_values[dim_name] = option_label

            country_dimension = str(mapping.get("country_dimension", "geography")).strip().lower() or "geography"
            period_dimension = str(mapping.get("period_dimension", "time")).strip().lower() or "time"
            indicator_prefix = str(mapping.get("indicator_prefix", dataset_id)).strip() or dataset_id
            year_regex = str(mapping.get("year_regex", r"(19|20)\d{2}")).strip() or r"(19|20)\d{2}"
            indicator_dimensions_raw = mapping.get("indicator_dimensions")
            indicator_dimensions: list[str] = []
            if isinstance(indicator_dimensions_raw, list):
                indicator_dimensions = [
                    str(value).strip().lower()
                    for value in indicator_dimensions_raw
                    if str(value).strip()
                ]
            elif mapping.get("indicator_dimension"):
                indicator_dimensions = [str(mapping.get("indicator_dimension")).strip().lower()]

            if not indicator_dimensions:
                indicator_dimensions = [
                    key
                    for key in resolved_fixed_dimensions.keys()
                    if key not in {country_dimension, wildcard_dim}
                ]

            indicator_tokens: list[str] = []
            for dimension in indicator_dimensions:
                value = resolved_fixed_dimensions.get(dimension) or root_dimension_values.get(dimension)
                token = normalize_indicator_token(str(value)) if value else ""
                if token:
                    indicator_tokens.append(token)

            indicator_suffix = ".".join(indicator_tokens) if indicator_tokens else "all"
            indicator_name = f"{indicator_prefix}.{indicator_suffix}" if indicator_suffix else indicator_prefix
            country_token = (
                resolved_fixed_dimensions.get(country_dimension)
                or root_dimension_values.get(country_dimension)
                or "GBR"
            )

            unit_payload = observations_payload.get("unit_of_measure")
            if isinstance(unit_payload, dict):
                unit_label = str(unit_payload.get("label") or unit_payload.get("id") or "").strip() or None
            else:
                unit_label = str(unit_payload).strip() if unit_payload else None

            rows: list[dict] = []
            for item in observations:
                if not isinstance(item, dict):
                    continue

                raw_observation = item.get("observation")
                try:
                    numeric_value = float(raw_observation)
                except (TypeError, ValueError):
                    continue

                period_code: Optional[str] = None
                dimensions_payload = item.get("dimensions")
                if isinstance(dimensions_payload, dict) and dimensions_payload:
                    matched_dimension_payload: Any = None
                    for dim_key, dim_payload in dimensions_payload.items():
                        if str(dim_key).strip().lower() == period_dimension:
                            matched_dimension_payload = dim_payload
                            break
                    if matched_dimension_payload is None:
                        matched_dimension_payload = next(iter(dimensions_payload.values()))
                    if isinstance(matched_dimension_payload, dict):
                        period_code = str(
                            matched_dimension_payload.get("id")
                            or matched_dimension_payload.get("label")
                            or ""
                        ).strip() or None

                year_value: Optional[int] = None
                if period_code:
                    match = re.search(year_regex, period_code)
                    if match:
                        year_token = match.group(0)
                        try:
                            year_value = int(year_token)
                        except ValueError:
                            year_value = None

                if year_value is None:
                    continue

                rows.append(
                    {
                        "country": country_token,
                        "indicator": indicator_name,
                        "year": year_value,
                        "value": numeric_value,
                        "period": period_code,
                        "dataset": dataset_id,
                        "edition": edition,
                        "version": resolved_version,
                        "unit": unit_label,
                        "profile_id": profile_id,
                    }
                )

            if not rows:
                return None

            frame = pd.DataFrame(rows)
            frame = frame.sort_values(["country", "indicator", "year", "period", "profile_id"]).drop_duplicates(
                subset=["country", "indicator", "year", "period", "profile_id"],
                keep="last",
            )
            return frame.reset_index(drop=True)

        frames: list[pd.DataFrame] = []
        usable_profiles = 0
        for index, profile in enumerate(configured_profiles):
            try:
                frame = await fetch_profile(profile, index)
                usable_profiles += 1
                if frame is None or frame.empty:
                    continue
                frames.append(frame)
            except IngestionSkipped as exc:
                logger.warning("ONS profile[%s] skipped: %s", index, exc)
            except Exception as exc:
                logger.warning("ONS profile[%s] failed: %s", index, exc)

        if usable_profiles == 0:
            raise IngestionSkipped("ONS connector has no usable profile configuration.")

        if not frames:
            logger.warning("ONS connector returned no rows across configured profiles.")
            return None

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(["country", "indicator", "year", "period", "profile_id"]).drop_duplicates(
            subset=["country", "indicator", "year", "period", "profile_id"],
            keep="last",
        )
        return combined.reset_index(drop=True)
    
    async def _fetch_socrata(self) -> Optional[pd.DataFrame]:
        """Fetch from Socrata/CMS provider data."""
        try:
            from scripts.data_connectors.socrata_to_sqlite import fetch_socrata, rows_to_dataframe

            cfg = DATASETS.get("socrata", {})
            dataset_id = str(cfg.get("dataset_id") or os.getenv("SOCRATA_DATASET_ID", "")).strip()
            if not dataset_id:
                logger.warning("Socrata dataset_id not configured; set DATASETS['socrata']['dataset_id'] or SOCRATA_DATASET_ID.")
                return None

            domain = str(cfg.get("domain") or cfg.get("url") or "data.cms.gov")
            if domain.startswith("http://") or domain.startswith("https://"):
                domain = domain.split("://", 1)[1]
            domain = domain.split("/", 1)[0]
            limit = int(cfg.get("limit", 5000))
            app_token = str(cfg.get("app_token") or os.getenv("SOCRATA_APP_TOKEN", "")).strip() or None

            rows = await asyncio.to_thread(fetch_socrata, domain, dataset_id, limit, app_token)
            return rows_to_dataframe(rows)
        except ImportError:
            logger.warning("Socrata connector not available; skipping")
            return None
        except Exception as exc:
            logger.warning(f"Socrata fetch failed: {exc}")
            return None
    
    async def _fetch_eurostat(self) -> Optional[pd.DataFrame]:
        """Fetch from Eurostat via SDMX or dissemination API fallback."""
        try:
            from scripts.data_connectors.eurostat_connector import fetch_eurostat, to_indicator_rows

            cfg = DATASETS.get("eurostat", {})
            codes = cfg.get("codes") or []
            if not codes:
                logger.warning("Eurostat codes not configured; skipping.")
                return None
            countries = cfg.get("countries") or []

            frames = []
            for code in codes:
                filters = {}
                if isinstance(countries, list) and countries:
                    filters["geo"] = str(countries[0])
                fetched = await asyncio.to_thread(fetch_eurostat, str(code), filters=filters)
                if hasattr(fetched, "data"):
                    raw = fetched.data.to_pandas()
                else:
                    raw = fetched
                frames.append(to_indicator_rows(raw, indicator=str(code)))
            if not frames:
                return None
            return pd.concat(frames, ignore_index=True)
        except ImportError:
            logger.warning("Eurostat connector not available; skipping")
            return None
        except Exception as exc:
            logger.warning(f"Eurostat fetch failed: {exc}")
            return None
    
    async def _fetch_who(self) -> Optional[pd.DataFrame]:
        """Fetch from WHO GHO."""
        try:
            from scripts.data_connectors.who_gho_connector import fetch_gho, to_indicator_rows

            cfg = DATASETS.get("who_gho", {})
            indicators = cfg.get("indicators") or []
            if not indicators:
                logger.warning("WHO indicators not configured; skipping.")
                return None

            frames = []
            for indicator in indicators:
                normalized_indicator = str(indicator).strip()
                payload = await asyncio.to_thread(fetch_gho, normalized_indicator)
                frames.append(to_indicator_rows(payload, normalized_indicator))
            if not frames:
                return None
            return pd.concat(frames, ignore_index=True)
        except ImportError:
            logger.warning("WHO connector not available; skipping")
            return None
        except Exception as exc:
            logger.warning(f"WHO fetch failed: {exc}")
            return None
    
    async def _fetch_gbd(self) -> Optional[pd.DataFrame]:
        """Fetch from IHME GBD."""
        try:
            from scripts.data_connectors.ihme_gbd_downloader import download_url
        except ImportError as exc:
            raise IngestionSkipped("GBD connector module is unavailable in this runtime.") from exc

        cfg = DATASETS.get("gbd", {})
        export_url = str(cfg.get("export_url") or os.getenv("GBD_EXPORT_URL", "")).strip()
        out_path = str(cfg.get("target", "data/processed/gbd_burden.parquet")).replace(".parquet", ".csv")

        if not export_url:
            cached = Path(out_path)
            if cached.exists():
                logger.info("GBD export URL is missing; using cached dataset at %s.", cached)
                return pd.read_csv(cached)
            raise IngestionSkipped(
                "GBD_EXPORT_URL is not configured. Configure it or place a cached GBD CSV at the target path."
            )

        try:
            await asyncio.to_thread(download_url, export_url, out_path, 120)
            return pd.read_csv(out_path)
        except Exception as exc:
            cached = Path(out_path)
            if cached.exists():
                logger.warning("GBD download failed (%s); using cached dataset at %s.", exc, cached)
                return pd.read_csv(cached)
            raise IngestionSkipped(f"GBD fetch failed: {exc}") from exc

    async def _fetch_nhs_wlmds(self) -> Optional[pd.DataFrame]:
        """Fetch and normalize NHS WLMDS operational waiting-list rows."""
        try:
            from scripts.data_connectors.nhs_wlmds_connector import (
                fetch_wlmds_csv,
                normalize_wlmds_rows,
            )
        except ImportError:
            logger.warning("NHS WLMDS connector not available; skipping")
            return None

        cfg = DATASETS.get("nhs_wlmds", {})
        primary_url = str(cfg.get("url", "")).strip()
        fallback_urls_raw = cfg.get("fallback_urls")
        fallback_urls = (
            [str(item).strip() for item in fallback_urls_raw if str(item).strip()]
            if isinstance(fallback_urls_raw, list)
            else []
        )
        candidate_urls = [url for url in [primary_url, *fallback_urls] if url]

        if not candidate_urls:
            raise IngestionSkipped("NHS WLMDS URL is not configured.")

        max_rows = int(cfg.get("max_rows", 0) or 0)
        country_code = str(cfg.get("country_code", "GBR")).strip().upper() or "GBR"
        indicator_prefix = str(cfg.get("indicator_prefix", "nhs_wlmds")).strip() or "nhs_wlmds"

        last_error: Optional[Exception] = None
        for url in candidate_urls:
            try:
                raw_df = await asyncio.to_thread(
                    fetch_wlmds_csv,
                    url,
                    int(self.config.get("timeout_seconds", 600)),
                )
                normalized = await asyncio.to_thread(
                    normalize_wlmds_rows,
                    raw_df,
                    indicator_prefix,
                    country_code,
                    max_rows if max_rows > 0 else None,
                )
                if normalized is None or normalized.empty:
                    logger.warning("NHS WLMDS source '%s' returned no rows after normalization.", url)
                    continue
                return normalized
            except Exception as exc:  # pragma: no cover - exercised in resilience tests via fallback
                last_error = exc
                logger.warning("NHS WLMDS fetch failed for '%s': %s", url, exc)

        if last_error is not None:
            raise IngestionSkipped(f"NHS WLMDS fetch failed across all configured URLs: {last_error}") from last_error
        return None

    async def _fetch_nhs_ae_monthly(self) -> Optional[pd.DataFrame]:
        """Fetch and normalize rolling NHS England A&E attachment CSV rows."""
        try:
            from scripts.data_connectors.nhs_england_stats_connector import (
                fetch_latest_csv_attachment,
                normalize_ae_monthly_rows,
            )
        except ImportError:
            logger.warning("NHS England stats connector not available; skipping")
            return None

        cfg = DATASETS.get("nhs_ae_monthly", {})
        page_url = str(cfg.get("page_url", "")).strip()
        label_pattern = str(cfg.get("label_pattern", r"Monthly A&E .*CSV")).strip() or r"Monthly A&E .*CSV"
        if not page_url:
            raise IngestionSkipped("NHS_AE_PAGE_URL is not configured.")

        country_code = str(cfg.get("country_code", "GBR")).strip().upper() or "GBR"
        indicator_prefix = str(cfg.get("indicator_prefix", "nhs_ae")).strip() or "nhs_ae"
        max_rows = int(cfg.get("max_rows", 0) or 0)

        raw_df, attachment_url, attachment_label = await asyncio.to_thread(
            fetch_latest_csv_attachment,
            page_url,
            label_pattern=label_pattern,
            timeout=int(self.config.get("timeout_seconds", 600)),
        )
        normalized = await asyncio.to_thread(
            normalize_ae_monthly_rows,
            raw_df,
            indicator_prefix=indicator_prefix,
            country_code=country_code,
            max_rows=max_rows if max_rows > 0 else None,
        )
        if normalized is None or normalized.empty:
            raise IngestionSkipped(f"NHS A&E attachment '{attachment_label}' returned no normalized rows.")
        normalized.attrs["source_attachment_url"] = attachment_url
        normalized.attrs["source_attachment_label"] = attachment_label
        return normalized

    async def _fetch_nhs_iucadc(self) -> Optional[pd.DataFrame]:
        """Fetch and normalize rolling NHS England IUCADC attachment CSV rows."""
        try:
            from scripts.data_connectors.nhs_england_stats_connector import (
                fetch_latest_csv_attachment,
                normalize_iucadc_rows,
            )
        except ImportError:
            logger.warning("NHS England stats connector not available; skipping")
            return None

        cfg = DATASETS.get("nhs_iucadc", {})
        page_url = str(cfg.get("page_url", "")).strip()
        label_pattern = str(cfg.get("label_pattern", r"Aggregated IUC ADC Provisional Raw Data .*CSV")).strip()
        if not label_pattern:
            label_pattern = r"Aggregated IUC ADC Provisional Raw Data .*CSV"
        if not page_url:
            raise IngestionSkipped("NHS_IUCADC_PAGE_URL is not configured.")

        country_code = str(cfg.get("country_code", "GBR")).strip().upper() or "GBR"
        indicator_prefix = str(cfg.get("indicator_prefix", "nhs_iucadc")).strip() or "nhs_iucadc"
        max_rows = int(cfg.get("max_rows", 0) or 0)

        raw_df, attachment_url, attachment_label = await asyncio.to_thread(
            fetch_latest_csv_attachment,
            page_url,
            label_pattern=label_pattern,
            timeout=int(self.config.get("timeout_seconds", 600)),
        )
        normalized = await asyncio.to_thread(
            normalize_iucadc_rows,
            raw_df,
            indicator_prefix=indicator_prefix,
            country_code=country_code,
            max_rows=max_rows if max_rows > 0 else None,
        )
        if normalized is None or normalized.empty:
            raise IngestionSkipped(f"NHS IUCADC attachment '{attachment_label}' returned no normalized rows.")
        normalized.attrs["source_attachment_url"] = attachment_url
        normalized.attrs["source_attachment_label"] = attachment_label
        return normalized

    async def _fetch_bpi_challenge(self) -> Optional[pd.DataFrame]:
        """Fetch and normalize BPI event logs for process-level validation."""
        try:
            from scripts.data_connectors.bpi_challenge_connector import parse_bpi_xes
        except ImportError:
            logger.warning("BPI connector not available; skipping")
            return None

        cfg = DATASETS.get("bpi_challenge", {})
        local_path = str(cfg.get("path") or "").strip()
        source = local_path or str(cfg.get("url") or "").strip()
        if not source:
            raise IngestionSkipped("BPI source is not configured. Set BPI_CHALLENGE_URL or BPI_CHALLENGE_PATH.")

        max_traces = int(cfg.get("max_traces", 0) or 0)
        max_events = int(cfg.get("max_events", 0) or 0)
        source_label = str(cfg.get("source_label") or "bpi_challenge").strip() or "bpi_challenge"

        dataframe = await asyncio.to_thread(
            parse_bpi_xes,
            source,
            max_traces if max_traces > 0 else None,
            max_events if max_events > 0 else None,
            source_label,
            int(self.config.get("timeout_seconds", 600)),
        )
        if dataframe is None or dataframe.empty:
            logger.warning("BPI connector returned no rows.")
            return None
        return dataframe
    
    async def _fetch_synthea(self) -> Optional[pd.DataFrame]:
        """Fetch from Synthea."""
        cfg = DATASETS.get("synthea", {})
        cached_path = str(cfg.get("output", "")).strip()
        if cached_path and Path(cached_path).exists():
            return self._normalize_synthea_dataframe(pd.read_csv(cached_path))

        fallback_seed = self._load_synthea_fallback_seed()
        synthea_path_cfg = str(cfg.get("path", "")).strip()
        if fallback_seed is not None:
            if not synthea_path_cfg:
                logger.info("Synthea path is not configured; using fallback seed cohort.")
                return fallback_seed
            expanded_path = Path(os.path.expanduser(synthea_path_cfg))
            if not expanded_path.exists():
                logger.info("Synthea runtime path '%s' not found; using fallback seed cohort.", expanded_path)
                return fallback_seed

        try:
            from scripts.data_connectors.synthea_runner import ensure_repo, run_synthea

            output_dir = self.base_path / "raw" / "synthea_output"
            output_dir.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(ensure_repo)
            await asyncio.to_thread(
                run_synthea,
                int(cfg.get("patient_count", 5000)),
                str(output_dir),
            )
            patients_path = output_dir / "patients.csv"
            if patients_path.exists():
                return self._normalize_synthea_dataframe(pd.read_csv(patients_path))
            if fallback_seed is not None:
                logger.warning("Synthea output missing patients.csv; using fallback seed cohort.")
                return fallback_seed
            raise IngestionSkipped("Synthea run completed but patients.csv was not generated.")
        except ImportError as exc:
            if fallback_seed is not None:
                logger.warning("Synthea runtime unavailable; using fallback seed cohort.")
                return fallback_seed
            raise IngestionSkipped("Synthea connector is unavailable and no fallback seed dataset exists.") from exc
        except IngestionSkipped:
            raise
        except Exception as exc:
            if fallback_seed is not None:
                logger.warning("Synthea fetch failed (%s); using fallback seed cohort.", exc)
                return fallback_seed
            raise IngestionSkipped(f"Synthea fetch failed: {exc}") from exc

    async def _fetch_fhir_sandbox(self) -> Optional[pd.DataFrame]:
        """Fetch normalized observation rows from FHIR sandbox endpoint."""
        try:
            from scripts.data_connectors.fhir_sandbox_connector import (
                fetch_fhir_bundle,
                extract_outcome_rows,
            )

            cfg = DATASETS.get("fhir_sandbox", {})
            base_url = str(cfg.get("url", "https://r4.smarthealthit.org"))
            resource_type = str(cfg.get("resource_type", "Observation"))
            count = int(cfg.get("count", 100))
            token = os.getenv("FHIR_SANDBOX_TOKEN")

            bundle = await asyncio.to_thread(
                fetch_fhir_bundle,
                base_url=base_url,
                resource_type=resource_type,
                count=count,
                token=token,
                timeout=int(self.config.get("timeout_seconds", 600)),
            )
            rows = extract_outcome_rows(bundle, resource_type=resource_type)
            return pd.DataFrame(rows)
        except ImportError:
            logger.warning("FHIR sandbox connector not available; skipping")
            return None
        except Exception as exc:
            logger.warning(f"FHIR sandbox fetch failed: {exc}")
            return None
    
    def get_results(self) -> Dict[str, Dict]:
        """Get results from last run."""
        return self.results

    @staticmethod
    def _normalize_synthea_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize varying Synthea CSV schemas to ETL validator contract columns."""
        normalized = df.copy()
        lower_to_original = {str(col).lower(): col for col in normalized.columns}

        def pick(*keys: str) -> str | None:
            for key in keys:
                found = lower_to_original.get(key.lower())
                if found:
                    return found
            return None

        patient_col = pick("patient_id", "id", "patient")
        if patient_col:
            normalized["patient_id"] = normalized[patient_col].astype(str)
        else:
            normalized["patient_id"] = [f"synthea-{idx + 1}" for idx in range(len(normalized))]

        birthdate_col = pick("birthdate", "birth_date")
        if birthdate_col:
            normalized["birthdate"] = normalized[birthdate_col].astype(str)
        else:
            age_col = pick("age")
            if age_col:
                current_year = datetime.now().year
                ages = pd.to_numeric(normalized[age_col], errors="coerce").fillna(40).astype(int)
                normalized["birthdate"] = ages.apply(lambda age: f"{max(1900, current_year - age)}-01-01")
            else:
                normalized["birthdate"] = "1980-01-01"

        gender_col = pick("gender", "sex")
        if gender_col:
            normalized["gender"] = normalized[gender_col].astype(str)
        else:
            normalized["gender"] = "unknown"

        condition_col = pick("primary_condition", "condition", "diagnosis")
        if condition_col:
            normalized["primary_condition"] = normalized[condition_col].astype(str)
        else:
            normalized["primary_condition"] = "unknown"

        return normalized

    def _load_synthea_fallback_seed(self) -> Optional[pd.DataFrame]:
        """
        Load a fallback synthetic cohort for Synthea connector resilience.

        Preference order:
        1. Repo/data raw seed CSVs
        2. In-memory embedded seed rows (always available)
        """
        repo_root = Path(__file__).resolve().parents[3]
        candidate_paths = [
            repo_root / "data" / "raw" / "synthetic_cohort.csv",
            repo_root / "data" / "synthetic_cohort.csv",
            self.base_path / "raw" / "synthetic_cohort.csv",
            self.base_path / "synthetic_cohort.csv",
        ]
        for candidate in candidate_paths:
            if candidate.exists():
                try:
                    return self._normalize_synthea_dataframe(pd.read_csv(candidate))
                except Exception as exc:
                    logger.warning("Unable to read Synthea fallback seed at %s: %s", candidate, exc)

        logger.warning("Using embedded Synthea fallback cohort (seed CSV not found).")
        embedded_seed = pd.DataFrame(
            [
                {
                    "patient_id": "synthea-seed-001",
                    "birthdate": "1985-01-01",
                    "gender": "F",
                    "primary_condition": "depression",
                },
                {
                    "patient_id": "synthea-seed-002",
                    "birthdate": "1990-01-01",
                    "gender": "M",
                    "primary_condition": "anxiety",
                },
                {
                    "patient_id": "synthea-seed-003",
                    "birthdate": "1978-01-01",
                    "gender": "F",
                    "primary_condition": "stress_disorder",
                },
            ]
        )
        return self._normalize_synthea_dataframe(embedded_seed)

    def _persist_source_reliability(self, source: str, result: Dict) -> None:
        """
        Best-effort persistence of source reliability metadata and ETL audit events.
        Never raises; ETL should continue even if metadata write fails.
        """
        session = None
        try:
            try:
                from database.config import SessionLocal, init_db
                from database import models
            except ImportError:
                from backend.database.config import SessionLocal, init_db
                from backend.database import models

            init_db()
            session = SessionLocal()
            service = SourceReliabilityService(session)
            service.update_from_etl_result(
                source_key=source,
                result=result,
                dataset_config=DATASETS.get(source, {}),
            )

            if source == "ons_dataset_api":
                ons_cfg = DATASETS.get(source, {}) if isinstance(DATASETS.get(source), dict) else {}
                configured_profiles = ons_cfg.get("profiles") if isinstance(ons_cfg.get("profiles"), list) else []
                profile_rows_raw = result.get("profile_rows")
                profile_rows: Dict[str, int] = (
                    {
                        str(profile_id): int(count)
                        for profile_id, count in profile_rows_raw.items()
                        if str(profile_id).strip()
                    }
                    if isinstance(profile_rows_raw, dict)
                    else {}
                )
                profile_meta_raw = result.get("profile_metadata")
                profile_meta: Dict[str, Dict[str, Optional[str]]] = (
                    {
                        str(profile_id): (meta if isinstance(meta, dict) else {})
                        for profile_id, meta in profile_meta_raw.items()
                    }
                    if isinstance(profile_meta_raw, dict)
                    else {}
                )

                configured_profile_map: Dict[str, Dict[str, Optional[str]]] = {}
                for index, profile in enumerate(configured_profiles):
                    if not isinstance(profile, dict):
                        continue
                    profile_id = str(profile.get("profile_id") or "").strip()
                    if not profile_id:
                        profile_id = str(profile.get("dataset_id") or "").strip() or f"profile_{index + 1}"
                    token = self._normalize_profile_token(profile_id)
                    configured_profile_map[token] = {
                        "profile_id": profile_id,
                        "dataset": str(profile.get("dataset_id") or "").strip() or None,
                        "edition": str(profile.get("edition") or "").strip() or None,
                        "version": str(profile.get("version") or "").strip() or None,
                    }

                observed_profile_map: Dict[str, Dict[str, Optional[str]]] = {}
                for raw_profile_id, count in profile_rows.items():
                    token = self._normalize_profile_token(raw_profile_id)
                    observed_meta = profile_meta.get(raw_profile_id) or profile_meta.get(token) or {}
                    observed_profile_map[token] = {
                        "profile_id": raw_profile_id,
                        "dataset": str(observed_meta.get("dataset") or "").strip() or None,
                        "edition": str(observed_meta.get("edition") or "").strip() or None,
                        "version": str(observed_meta.get("version") or "").strip() or None,
                        "rows": int(count),
                    }

                all_tokens = set(configured_profile_map.keys()) | set(observed_profile_map.keys())
                for token in sorted(all_tokens):
                    configured = configured_profile_map.get(token, {})
                    observed = observed_profile_map.get(token, {})
                    profile_id = str(
                        observed.get("profile_id")
                        or configured.get("profile_id")
                        or token
                    ).strip()
                    source_key = f"ons_dataset_api.profile.{token}"
                    profile_rows_count = observed.get("rows")
                    profile_status = str(result.get("status", "unknown"))
                    if profile_rows_count is None and profile_status == "success":
                        profile_status = "missing_profile"

                    dataset_id = observed.get("dataset") or configured.get("dataset")
                    edition = observed.get("edition") or configured.get("edition")
                    version = observed.get("version") or configured.get("version")
                    profile_name = f"ONS Profile {profile_id}"
                    if dataset_id:
                        profile_name = f"{profile_name} ({dataset_id})"

                    profile_result = {
                        "status": profile_status,
                        "rows": int(profile_rows_count) if isinstance(profile_rows_count, int) else 0,
                        "issues": result.get("issues"),
                        "target": result.get("target"),
                        "valid": result.get("valid"),
                        "timestamp": result.get("timestamp"),
                        "message": (
                            f"ONS profile '{profile_id}' ingested {profile_rows_count} rows."
                            if isinstance(profile_rows_count, int)
                            else f"ONS profile '{profile_id}' returned no rows in the latest run."
                        ),
                        "parent_source": source,
                        "profile_id": profile_id,
                        "dataset": dataset_id,
                        "edition": edition,
                        "version": str(version).strip() if version is not None else None,
                    }
                    if profile_status != "success":
                        profile_result["error"] = result.get("error")

                    profile_dataset_cfg = {
                        "name": profile_name,
                        "url": ons_cfg.get("url"),
                        "sync_schedule": ons_cfg.get("sync_schedule"),
                    }
                    service.update_from_etl_result(
                        source_key=source_key,
                        result=profile_result,
                        dataset_config=profile_dataset_cfg,
                    )

            status = str(result.get("status", "unknown")).lower()
            if status == "success":
                action = "etl_ingest_success"
            elif status == "failed":
                action = "etl_ingest_failed"
            else:
                action = f"etl_ingest_{status}"

            issues = result.get("issues")
            issue_count = len(issues) if isinstance(issues, list) else int(result.get("issue_count", 0) or 0)
            audit_changes = {
                "source": source,
                "status": status,
                "rows": result.get("rows"),
                "target": result.get("target"),
                "valid": result.get("valid"),
                "issue_count": issue_count,
                "error": result.get("error"),
                "message": result.get("message"),
                "timestamp": result.get("timestamp"),
            }

            session.add(
                models.AuditLog(
                    user_id="system-etl",
                    user_role="system",
                    action=action,
                    resource_type="etl",
                    resource_id=source,
                    changes=audit_changes,
                )
            )
            session.commit()
        except Exception as exc:
            logger.warning(f"Source reliability metadata persistence skipped for {source}: {exc}")
        finally:
            if session is not None:
                session.close()

    def _sync_dataset_to_operational_db(self, source: str, data: pd.DataFrame) -> Dict:
        """
        Sync selected connector outputs into operational DB tables used by dashboard APIs.

        Currently this is applied to indicator-like sources so `/dashboard/etl-status`
        regional volume metrics reflect ingestion activity beyond parquet artifacts.
        """
        if source not in {
            "eurostat",
            "who_gho",
            "world_bank_health_expenditure",
            "ons_dataset_api",
            "gbd",
            "nhs_wlmds",
            "nhs_ae_monthly",
            "nhs_iucadc",
        }:
            return {"status": "skipped"}

        session = None
        try:
            try:
                from database.config import SessionLocal, init_db
            except ImportError:
                from backend.database.config import SessionLocal, init_db

            init_db()
            session = SessionLocal()
            loaded = load_regional_indicators_to_db(data, session, source=source)
            if loaded:
                return {"status": "loaded", "target_table": "regional_indicators"}
            return {"status": "failed", "target_table": "regional_indicators"}
        except Exception as exc:
            logger.warning(f"Regional indicator DB sync failed for {source}: {exc}")
            return {
                "status": "failed",
                "target_table": "regional_indicators",
                "error": str(exc),
            }
        finally:
            if session is not None:
                session.close()


async def run_etl_pipeline(base_path: str = "data") -> Dict[str, Dict]:
    """
    Execute the full ETL pipeline.
    
    Entry point for scheduled jobs.
    """
    ingester = DataIngester(base_path=base_path)
    return await ingester.ingest_all()


if __name__ == "__main__":
    """CLI entry point for manual execution."""
    import sys
    
    base_path = sys.argv[1] if len(sys.argv) > 1 else "data"
    results = asyncio.run(run_etl_pipeline(base_path))
    
    # Exit with failure code if any dataset failed
    failed = sum(1 for r in results.values() if r.get("status") == "failed")
    sys.exit(1 if failed > 0 else 0)
