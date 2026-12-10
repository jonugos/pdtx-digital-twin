"""
ETL Configuration

Defines data sources, frequencies, and feature mappings.
"""

import os
from typing import Dict, List

# Data source configurations
DATASETS = {
    "socrata": {
        "name": "CDC PLACES Public Health (Socrata)",
        "url": os.getenv("SOCRATA_DOMAIN", "https://data.cdc.gov"),
        "dataset_id": os.getenv("SOCRATA_DATASET_ID", "6jwg-4k37"),
        "table": "cdc_places",
        "sync_schedule": "daily",
        "target": "data/processed/providers.parquet",
        "enabled": True,
        "access_tier": "public_open",
        "description": "CDC PLACES population-health indicators from a Socrata SODA endpoint."
    },
    "eurostat": {
        "name": "Eurostat Health & Demography Indicators",
        "url": "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data",
        "codes": ["hlth_silc_05", "hlth_sha11_hf", "demo_r_pjangrp3"],
        "countries": ["DE", "UK", "FR", "SE", "NL", "BE", "AT"],
        "frequency": "yearly",
        "target": "data/processed/eurostat_indicators.parquet",
        "enabled": True,
        "access_tier": "public_open",
        "description": "EU health prevalence, expenditure, and population indicators."
    },
    "who_gho": {
        "name": "WHO Global Health Observatory",
        "url": "https://www.who.int/data/gho",
        "indicators": [
            "GDO_q35",
            "MH_12",
            "SDGSUICIDE"
        ],
        "target": "data/processed/who_health_indicators.parquet",
        "enabled": True,
        "access_tier": "public_open",
        "description": "WHO population-health burden indicators for cross-country contextual priors."
    },
    "world_bank_health_expenditure": {
        "name": "World Bank Health System Indicators",
        "url": "https://api.worldbank.org/v2",
        "countries": os.getenv("WORLD_BANK_COUNTRIES", "GBR,DEU,FRA,SWE,NLD,BEL,AUT").split(","),
        "indicators": os.getenv(
            "WORLD_BANK_INDICATORS",
            "SH.XPD.CHEX.GD.ZS,SH.XPD.CHEX.PC.CD,SH.MED.BEDS.ZS,SH.XPD.OOPC.CH.ZS"
        ).split(","),
        "sync_schedule": "yearly",
        "target": "data/processed/world_bank_health_indicators.parquet",
        "enabled": True,
        "access_tier": "public_open",
        "description": "Health financing and system-capacity indicators for management and capacity calibration."
    },
    "ons_dataset_api": {
        "name": "ONS Operational Context Indicators",
        "url": "https://api.beta.ons.gov.uk/v1",
        "dataset_id": os.getenv("ONS_DATASET_ID", "wellbeing-quarterly"),
        "edition": os.getenv("ONS_EDITION", "time-series"),
        "version": os.getenv("ONS_VERSION", "").strip() or None,
        "wildcard_dim": os.getenv("ONS_WILDCARD_DIM", "time"),
        "fixed_dimensions": {
            "geography": os.getenv("ONS_DIM_GEOGRAPHY", "K02000001"),
            "estimate": os.getenv("ONS_DIM_ESTIMATE", "average-mean"),
            "measureofwellbeing": os.getenv("ONS_DIM_MEASURE", "anxiety"),
            "seasonaladjustment": os.getenv("ONS_DIM_SEASONAL", "non-seasonal-adjustment"),
        },
        "profiles": [
            {
                "profile_id": "wellbeing_quarterly_anxiety_uk",
                "dataset_id": os.getenv("ONS_PROFILE1_DATASET_ID", "wellbeing-quarterly"),
                "edition": os.getenv("ONS_PROFILE1_EDITION", "time-series"),
                "version": os.getenv("ONS_PROFILE1_VERSION", "").strip() or None,
                "wildcard_dim": os.getenv("ONS_PROFILE1_WILDCARD_DIM", "time"),
                "fixed_dimensions": {
                    "geography": os.getenv("ONS_PROFILE1_GEO", "K02000001"),
                    "estimate": os.getenv("ONS_PROFILE1_ESTIMATE", "average-mean"),
                    "measureofwellbeing": os.getenv("ONS_PROFILE1_MEASURE", "anxiety"),
                    "seasonaladjustment": os.getenv("ONS_PROFILE1_SEASONAL", "non-seasonal-adjustment"),
                },
                "mapping": {
                    "country_dimension": "geography",
                    "period_dimension": "time",
                    "indicator_prefix": "wellbeing-quarterly",
                    "indicator_dimensions": ["measureofwellbeing"],
                },
            },
            {
                "profile_id": "weekly_deaths_region_all_causes_england",
                "dataset_id": os.getenv("ONS_PROFILE2_DATASET_ID", "weekly-deaths-region"),
                "edition": os.getenv("ONS_PROFILE2_EDITION", "time-series"),
                "version": os.getenv("ONS_PROFILE2_VERSION", "").strip() or None,
                "wildcard_dim": os.getenv("ONS_PROFILE2_WILDCARD_DIM", "time"),
                "fixed_dimensions": {
                    "geography": os.getenv("ONS_PROFILE2_GEO", "E92000001"),
                    "week": os.getenv("ONS_PROFILE2_WEEK", "week-52"),
                    "causeofdeath": os.getenv("ONS_PROFILE2_CAUSE", "all-causes"),
                },
                "mapping": {
                    "country_dimension": "geography",
                    "period_dimension": "time",
                    "indicator_prefix": "weekly-deaths-region",
                    "indicator_dimensions": ["causeofdeath"],
                },
            },
            {
                "profile_id": "weekly_deaths_health_board_hospital_occurrences",
                "dataset_id": os.getenv("ONS_PROFILE3_DATASET_ID", "weekly-deaths-health-board"),
                "edition": os.getenv("ONS_PROFILE3_EDITION", "time-series"),
                "version": os.getenv("ONS_PROFILE3_VERSION", "").strip() or None,
                "wildcard_dim": os.getenv("ONS_PROFILE3_WILDCARD_DIM", "time"),
                "fixed_dimensions": {
                    "geography": os.getenv("ONS_PROFILE3_GEO", "W11000029"),
                    "week": os.getenv("ONS_PROFILE3_WEEK", "week-14"),
                    "causeofdeath": os.getenv("ONS_PROFILE3_CAUSE", "all-causes"),
                    "placeofdeath": os.getenv("ONS_PROFILE3_PLACE", "hospital"),
                    "registrationoroccurrence": os.getenv("ONS_PROFILE3_REG_OCC", "occurrences"),
                },
                "mapping": {
                    "country_dimension": "geography",
                    "period_dimension": "time",
                    "indicator_prefix": "weekly-deaths-health-board",
                    "indicator_dimensions": ["causeofdeath", "placeofdeath", "registrationoroccurrence"],
                },
            },
        ],
        "sync_schedule": "monthly",
        "target": "data/processed/ons_operational_context.parquet",
        "enabled": True,
        "access_tier": "public_open",
        "description": "ONS context indicators (multi-profile time-series observations) for demand/access pressure calibration."
    },
    "gbd": {
        "name": "IHME Global Burden of Disease",
        "url": "https://vizhub.healthdata.org/gbd-compare",
        "measures": ["DALY", "YLL", "YLD"],
        "causes": os.getenv(
            "GBD_CAUSES",
            "Depressive disorders,Anxiety disorders,Substance use disorders,Self-harm"
        ).split(","),
        "target": "data/processed/gbd_burden.parquet",
        "enabled": True,
        "access_tier": "public_export_required",
        "description": "Disease burden metrics by country, age, and gender."
    },
    "nhs_wlmds": {
        "name": "NHS Waiting List Minimum Data Set (WLMDS)",
        "url": os.getenv(
            "NHS_WLMDS_URL",
            "https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2026/02/WLMDS-Demographics-Timeseries-to-25-January-2026-v1.csv",
        ),
        "fallback_urls": [
            "https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2026/02/WLMDS-Demographics-Specialty-to-25-January-2026-v1.csv",
            "https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2026/02/WLMDS-Demographics-Geography-to-25-January-2026-v1.csv",
        ],
        "country_code": os.getenv("NHS_WLMDS_COUNTRY_CODE", "GBR"),
        "indicator_prefix": os.getenv("NHS_WLMDS_INDICATOR_PREFIX", "nhs_wlmds"),
        "max_rows": int(os.getenv("NHS_WLMDS_MAX_ROWS", "0")),
        "sync_schedule": "weekly",
        "target": "data/processed/nhs_wlmds_indicators.parquet",
        "enabled": os.getenv("ETL_ENABLE_NHS_WLMDS", "true").strip().lower() in {"1", "true", "yes"},
        "access_tier": "public_open",
        "description": "NHS elective waiting-list operational statistics for backlog and wait-time calibration.",
    },
    "nhs_ae_monthly": {
        "name": "NHS England A&E Attendances and Emergency Admissions",
        "page_url": os.getenv(
            "NHS_AE_PAGE_URL",
            "https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/ae-attendances-and-emergency-admissions-2025-26/",
        ),
        "label_pattern": os.getenv("NHS_AE_LABEL_PATTERN", r"Monthly A&E .*CSV"),
        "country_code": os.getenv("NHS_AE_COUNTRY_CODE", "GBR"),
        "indicator_prefix": os.getenv("NHS_AE_INDICATOR_PREFIX", "nhs_ae"),
        "max_rows": int(os.getenv("NHS_AE_MAX_ROWS", "0")),
        "sync_schedule": "monthly",
        "target": "data/processed/nhs_ae_monthly_indicators.parquet",
        "enabled": os.getenv("ETL_ENABLE_NHS_AE", "true").strip().lower() in {"1", "true", "yes"},
        "access_tier": "public_open",
        "description": "Official NHS England A&E attendances and emergency admissions feed for acute demand and breach-pressure sensing.",
    },
    "nhs_iucadc": {
        "name": "NHS England Integrated Urgent Care ADC",
        "page_url": os.getenv(
            "NHS_IUCADC_PAGE_URL",
            "https://www.england.nhs.uk/statistics/statistical-work-areas/iucadc-new-from-april-2021/integrated-urgent-care-aggregate-data-collection-iucadc-including-nhs111-statistics-apr-2025-mar-2026/",
        ),
        "label_pattern": os.getenv("NHS_IUCADC_LABEL_PATTERN", r"Aggregated IUC ADC Provisional Raw Data .*CSV"),
        "country_code": os.getenv("NHS_IUCADC_COUNTRY_CODE", "GBR"),
        "indicator_prefix": os.getenv("NHS_IUCADC_INDICATOR_PREFIX", "nhs_iucadc"),
        "max_rows": int(os.getenv("NHS_IUCADC_MAX_ROWS", "0")),
        "sync_schedule": "monthly",
        "target": "data/processed/nhs_iucadc_indicators.parquet",
        "enabled": os.getenv("ETL_ENABLE_NHS_IUCADC", "true").strip().lower() in {"1", "true", "yes"},
        "access_tier": "public_open",
        "description": "Official NHS England urgent-care call and disposition telemetry for access-friction and escalation sensing.",
    },
    "bpi_challenge": {
        "name": "BPI Challenge Event Log",
        "url": os.getenv(
            "BPI_CHALLENGE_URL",
            "https://data.4tu.nl/file/35ed7122-966a-484e-a0e1-749b64e3366d/864493d1-3a58-47f6-ad6f-27f95f995828",
        ),
        "path": os.getenv("BPI_CHALLENGE_PATH", "").strip() or None,
        "source_label": os.getenv("BPI_CHALLENGE_SOURCE_LABEL", "bpi_challenge_2019"),
        "max_traces": int(os.getenv("BPI_CHALLENGE_MAX_TRACES", "0")),
        "max_events": int(os.getenv("BPI_CHALLENGE_MAX_EVENTS", "0")),
        "sync_schedule": "monthly",
        "target": "data/processed/bpi_challenge_events.parquet",
        "enabled": os.getenv("ETL_ENABLE_BPI_CHALLENGE", "true").strip().lower() in {"1", "true", "yes"},
        "access_tier": "public_open",
        "description": "Process-mining event logs for queue/decision-path validation under real process dynamics.",
    },
    "synthea": {
        "name": "Synthea Synthetic Patient Generator",
        "path": "~/synthea",
        "patient_count": 5000,
        "output": "data/raw/synthea_patients.csv",
        "enabled": True,
        "access_tier": "public_synthetic",
        "description": "Synthetic patient cohort for development and testing"
    },
    "fhir_sandbox": {
        "name": "FHIR Sandbox Outcome Feed",
        "url": os.getenv("FHIR_SANDBOX_BASE_URL", "https://hapi.fhir.org/baseR4"),
        "resource_type": os.getenv("FHIR_SANDBOX_RESOURCE_TYPE", "Observation"),
        "count": int(os.getenv("FHIR_SANDBOX_COUNT", "100")),
        "sync_schedule": "daily",
        "target": "data/processed/fhir_observations.parquet",
        "enabled": os.getenv("ETL_ENABLE_FHIR_SANDBOX", "false").strip().lower() in {"1", "true", "yes"},
        "access_tier": "sandbox_optional_auth",
        "description": "Staging FHIR R4 bundle ingest for adaptive outcome feedback checks."
    },
    "nhs_stepped_care_cohort": {
        "name": "NHS Stepped-Care Longitudinal Patient Cohort",
        "target": "data/processed/nhs_stepped_care_cohort.parquet",
        "sync_schedule": "cohort_benchmark",
        "enabled": True,
        "access_tier": "public_open",
        "description": "5,000-patient decision-linked longitudinal clinical cohort calibrated to official NHS England Talking Therapies parameters for closed-loop Bayesian adaptation and subgroup equity auditing."
    }
}

DATASET_CONTRACTS = {
    "socrata": {
        "adaptive_role": "contextual_prior",
        "live_update_mode": "api",
        "used_for_adaptive_gating": False,
        "scientific_use": "Population-health context and baseline environmental pressure.",
    },
    "eurostat": {
        "adaptive_role": "contextual_prior",
        "live_update_mode": "api",
        "used_for_adaptive_gating": False,
        "scientific_use": "Cross-country health-system context and demography priors.",
    },
    "who_gho": {
        "adaptive_role": "contextual_prior",
        "live_update_mode": "api",
        "used_for_adaptive_gating": False,
        "scientific_use": "Population-burden priors for broad epidemiological context.",
    },
    "world_bank_health_expenditure": {
        "adaptive_role": "contextual_prior",
        "live_update_mode": "api",
        "used_for_adaptive_gating": False,
        "scientific_use": "Health-system financing and capacity priors.",
    },
    "ons_dataset_api": {
        "adaptive_role": "operational_signal",
        "live_update_mode": "api",
        "used_for_adaptive_gating": True,
        "scientific_use": "Demand and wellbeing pressure signals that can change pathway load assumptions.",
    },
    "gbd": {
        "adaptive_role": "validation_benchmark",
        "live_update_mode": "manual_export",
        "used_for_adaptive_gating": False,
        "scientific_use": "External burden benchmark for robustness checks, not live adaptation.",
    },
    "nhs_wlmds": {
        "adaptive_role": "operational_signal",
        "live_update_mode": "official_attachment_csv",
        "used_for_adaptive_gating": True,
        "scientific_use": "Elective backlog and wait-time pressure signal for operational adaptation.",
    },
    "nhs_ae_monthly": {
        "adaptive_role": "operational_signal",
        "live_update_mode": "official_attachment_csv",
        "used_for_adaptive_gating": True,
        "scientific_use": "Acute attendances, over-4-hour waits, and emergency admissions as live pressure signals.",
    },
    "nhs_iucadc": {
        "adaptive_role": "operational_signal",
        "live_update_mode": "official_attachment_csv",
        "used_for_adaptive_gating": True,
        "scientific_use": "Urgent-care and NHS111 demand signal for pathway access friction and escalation trends.",
    },
    "bpi_challenge": {
        "adaptive_role": "validation_benchmark",
        "live_update_mode": "public_download",
        "used_for_adaptive_gating": False,
        "scientific_use": "Process-mining benchmark for validating pathway structure and queue logic.",
    },
    "synthea": {
        "adaptive_role": "synthetic_bootstrap",
        "live_update_mode": "local_runtime",
        "used_for_adaptive_gating": False,
        "scientific_use": "Synthetic bootstrap cohort for development and dry-run testing.",
    },
    "fhir_sandbox": {
        "adaptive_role": "outcome_feedback",
        "live_update_mode": "sandbox_api",
        "used_for_adaptive_gating": True,
        "scientific_use": "Outcome feedback channel for linking real observations back to prior decisions.",
    },
    "nhs_stepped_care_cohort": {
        "adaptive_role": "outcome_feedback",
        "live_update_mode": "batch",
        "used_for_adaptive_gating": True,
        "scientific_use": "Primary decision-linked observed outcome evidence for closed-loop Bayesian updating, subgroup equity, and recovery calibration.",
    },
}

for dataset_key, contract in DATASET_CONTRACTS.items():
    if dataset_key in DATASETS:
        DATASETS[dataset_key].update(contract)

PUBLIC_DATASET_KEYS_FALLBACK = (
    "socrata",
    "eurostat",
    "who_gho",
    "world_bank_health_expenditure",
    "ons_dataset_api",
    "gbd",
    "nhs_wlmds",
    "nhs_ae_monthly",
    "nhs_iucadc",
    "bpi_challenge",
    "synthea",
    "nhs_stepped_care_cohort",
)

ADAPTIVE_GATING_ROLES = {"operational_signal", "outcome_feedback"}


def get_dataset_adaptive_role(source_key: str) -> str:
    cfg = DATASETS.get(str(source_key or "").strip(), {})
    return str(cfg.get("adaptive_role") or "unknown").strip().lower() or "unknown"


def get_dataset_live_update_mode(source_key: str) -> str:
    cfg = DATASETS.get(str(source_key or "").strip(), {})
    return str(cfg.get("live_update_mode") or "unknown").strip().lower() or "unknown"


def get_dataset_scientific_use(source_key: str) -> str:
    cfg = DATASETS.get(str(source_key or "").strip(), {})
    return str(cfg.get("scientific_use") or "").strip()


def supports_adaptive_readiness_gate(source_key: str) -> bool:
    cfg = DATASETS.get(str(source_key or "").strip(), {})
    if "used_for_adaptive_gating" in cfg:
        return bool(cfg.get("used_for_adaptive_gating"))
    return get_dataset_adaptive_role(source_key) in ADAPTIVE_GATING_ROLES


def summarize_dataset_roles(*, require_enabled: bool = False) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for source_key, cfg in DATASETS.items():
        if require_enabled and not bool(cfg.get("enabled", True)):
            continue
        role = get_dataset_adaptive_role(source_key)
        summary[role] = summary.get(role, 0) + 1
    return dict(sorted(summary.items()))


def is_public_dataset(source_key: str) -> bool:
    """
    Return True when a connector is publicly accessible (possibly with lightweight
    runtime configuration such as an export URL), False for credential-gated or
    enterprise/sandbox-only integrations.
    """
    source = str(source_key or "").strip()
    if not source:
        return False

    cfg = DATASETS.get(source, {})
    access_tier = str(cfg.get("access_tier") or "").strip().lower()
    if access_tier:
        return access_tier.startswith("public")
    return source in PUBLIC_DATASET_KEYS_FALLBACK


def get_public_dataset_keys(
    *,
    include_synthetic: bool = True,
    require_enabled: bool = True,
    require_runtime_ready: bool = False,
) -> List[str]:
    """
    Resolve dataset keys that match the repository's public-data policy.
    """
    keys: List[str] = []
    for source_key, cfg in DATASETS.items():
        if not is_public_dataset(source_key):
            continue
        if not include_synthetic and source_key == "synthea":
            continue
        if require_enabled and not bool(cfg.get("enabled", True)):
            continue
        if require_runtime_ready and source_key == "gbd":
            export_url = str(cfg.get("export_url") or os.getenv("GBD_EXPORT_URL", "")).strip()
            if not export_url:
                continue
        keys.append(source_key)
    return keys

# Feature engineering configuration
FEATURE_CONFIG = {
    "patient_features": [
        "age_years",
        "gender_encoded",
        "language_non_english",
        "baseline_phq9",
        "phq9_severity",
        "comorbidity_count",
        "prior_treatments",
        "days_since_treatment",
    ],
    "regional_features": [
        "depression_prevalence_per100k",
        "mhda_burden_per100k",
        "mean_wait_days_mh",
        "mh_provider_density",
        "health_expenditure_pct_gdp",
    ],
    "feature_version": "1.0",
}

# Data validation thresholds
VALIDATION_CONFIG = {
    "min_year": 1990,
    "max_null_fraction": 0.2,  # Reject if > 20% missing
    "outlier_iqr_multiplier": 3.0,  # Flag values > 3*IQR as outliers
    "min_samples": 100,  # Min rows per dataset
}

# Database settings
DATABASE_CONFIG = {
    "table_regional_indicators": "regional_indicators",
    "table_patient_features": "patient_features",
}

# ETL job configuration
ETL_CONFIG = {
    "parallel_workers": 3,
    "max_retries": 3,
    "timeout_seconds": 600,
    "log_level": "INFO",
}
