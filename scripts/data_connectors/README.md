Data connectors

This folder contains connectors for public and sandbox datasets used by the adaptive twin.

Core connectors:

- `socrata_to_sqlite.py`: fetch Socrata portal datasets and store in SQLite (`data.cms.gov`, etc.)
- `eurostat_connector.py`: Eurostat via pandasdmx with fallback to official dissemination statistics API
- `who_gho_connector.py`: WHO GHO OData API (indicator entity sets)
- `ihme_gbd_downloader.py`: IHME GBD results via direct HTTP download
- `nhs_wlmds_connector.py`: NHS Waiting List Minimum Data Set CSV normalization for operational backlog/wait indicators
- `bpi_challenge_connector.py`: stream parser for BPI Challenge XES event logs used in process-mining validation
- `synthea_runner.py`: clone and run Synthea for synthetic cohort generation
- `fhir_sandbox_connector.py`: fetch SMART/HAPI FHIR bundles with public-server failover and normalize rows for contract tests

Legacy/alternative:

- `socrata_connector.py`: generic Socrata CSV fetcher (superseded by `socrata_to_sqlite.py`)
- NHANES loader has been deprecated in favor of Socrata-based public health pulls.

Usage examples:

Socrata to SQLite:

```bash
python socrata_to_sqlite.py --domain data.cdc.gov --dataset 6jwg-4k37 --out-db data/public_health.db --table cdc_places --limit 2000 --replace
```

Eurostat:

```bash
pip install pandasdmx
python eurostat_connector.py --code hlth_silc_05 --out data/eurostat/health_insurance.csv
```

WHO GHO:

```bash
python who_gho_connector.py --indicator GDO_q35 --out data/who/depression.csv
```

IHME GBD:

```bash
python ihme_gbd_downloader.py --url "<csv_export_url_from_gbd_tool>" --out data/gbd/depression_prevalence.csv
```

NHS WLMDS:

```bash
python nhs_wlmds_connector.py --url "https://www.england.nhs.uk/.../WLMDS-Demographics-Timeseries-to-25-January-2026-v1.csv" --out data/nhs/wlmds_indicators.csv
```

BPI Challenge:

```bash
python bpi_challenge_connector.py --source "https://data.4tu.nl/file/.../..." --max-events 20000 --out data/bpi/events.csv
```

Synthea:

```bash
python synthea_runner.py --patients 500 --out ./synthea_output
```

FHIR sandbox:

```bash
python fhir_sandbox_connector.py --base-url https://hapi.fhir.org/baseR4 --resource Observation --count 50 --out data/fhir/observations.csv
```

Dependencies:

```bash
pip install pandas requests pandasdmx ckan pytest
```

Optional:

```bash
pip install sodapy
```

`socrata_to_sqlite.py` will use direct SODA HTTP requests when `sodapy` is not installed.
