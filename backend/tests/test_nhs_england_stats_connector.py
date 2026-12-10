import pandas as pd

from scripts.data_connectors.nhs_england_stats_connector import (
    normalize_ae_monthly_rows,
    normalize_iucadc_rows,
    resolve_latest_csv_attachment,
)


def test_resolve_latest_csv_attachment_picks_first_matching_csv_link():
    page_html = """
    <html><body>
      <a href="/files/older.csv">Monthly A&amp;E February 2026 (CSV, 29KB)</a>
      <a href="/files/latest.csv">Monthly A&amp;E March 2026 (CSV, 29KB)</a>
    </body></html>
    """

    label, url = resolve_latest_csv_attachment(
        page_html,
        "https://www.england.nhs.uk/statistics/example/",
        label_pattern=r"Monthly A&E .*CSV",
    )

    assert "Monthly A&E February 2026" in label
    assert url == "https://www.england.nhs.uk/files/older.csv"


def test_normalize_ae_monthly_rows_melts_numeric_metrics():
    df = pd.DataFrame(
        [
            {
                "Period": "MSitAE-MARCH-2026",
                "Org Code": "AAA01",
                "Parent Org": "NHS REGION",
                "Org name": "Example UTC",
                "A&E attendances Type 1": 1200,
                "Attendances over 4hrs Type 1": 80,
                "Emergency admissions via A&E - Type 1": 25,
            }
        ]
    )

    normalized = normalize_ae_monthly_rows(df, indicator_prefix="nhs_ae", country_code="GBR")

    assert len(normalized) == 3
    assert set(normalized["category"]) == {"attendance_volume", "breach_pressure", "emergency_admission"}
    assert normalized["year"].tolist() == [2026, 2026, 2026]
    assert normalized["organization_code"].tolist() == ["AAA01", "AAA01", "AAA01"]


def test_normalize_iucadc_rows_preserves_item_and_contract_context():
    df = pd.DataFrame(
        [
            {
                "REPORTING_PERIOD": "IUCADC-WEEK-ENDING-01-Mar-2026",
                "ORG_CODE": "NNJ",
                "ORG_NAME": "DHU HEALTH CARE C.I.C",
                "CONTRACT_CODE": "111AC7",
                "CONTRACT_NAME": "Milton Keynes",
                "DAY": "Sun",
                "ITEM_NUMBER": "A01",
                "VALUE": 238,
                "DATE": "01/03/2026",
            }
        ]
    )

    normalized = normalize_iucadc_rows(df, indicator_prefix="nhs_iucadc", country_code="GBR")

    assert len(normalized) == 1
    row = normalized.iloc[0].to_dict()
    assert row["indicator"] == "nhs_iucadc.a01"
    assert row["metric"] == "A01"
    assert row["category"] == "A"
    assert row["contract_code"] == "111AC7"
    assert row["year"] == 2026
