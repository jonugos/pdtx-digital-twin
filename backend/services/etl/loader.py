"""
Data Loader Service

Loads processed data into storage (Parquet, SQLite, database).
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


def load_to_parquet(df: pd.DataFrame, target_path: str, compression: str = "snappy") -> bool:
    """
    Efficiently write DataFrame to Parquet file.
    
    Args:
        df: DataFrame to save
        target_path: Output path
        compression: 'snappy' (default), 'gzip', or 'brotli'
    
    Returns:
        True if successful
    """
    try:
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(target_path, index=False, compression=compression)
        logger.info(f"✅ Loaded {len(df)} rows to {target_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to save to {target_path}: {e}")
        return False


def load_to_csv(df: pd.DataFrame, target_path: str) -> bool:
    """Save DataFrame to CSV with error handling."""
    try:
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target_path, index=False)
        logger.info(f"✅ Saved {len(df)} rows to {target_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to save CSV to {target_path}: {e}")
        return False


def load_regional_indicators_to_db(
    df: pd.DataFrame, 
    db_session,
    source: str
) -> bool:
    """
    Load Eurostat/WHO/GBD data into regional_indicators table.
    
    Args:
        df: DataFrame with columns [country, indicator, year, value]
        db_session: SQLAlchemy session
        source: Data source name ('eurostat', 'who', 'gbd')
    
    Returns:
        True if successful
    """
    try:
        from database.models import RegionalIndicators
        
        # Validate required columns
        required = ['country', 'indicator', 'year', 'value']
        missing = [c for c in required if c not in df.columns]
        if missing:
            logger.error(f"Missing columns in regional data: {missing}")
            return False
        
        upserted = 0
        for _, row in df.iterrows():
            country_code = str(row["country"]).strip().upper()
            indicator_name = str(row["indicator"]).strip()
            year_value = int(row["year"]) if pd.notna(row["year"]) else None
            indicator_value = float(row["value"]) if pd.notna(row["value"]) else None

            indicator = (
                db_session.query(RegionalIndicators)
                .filter(
                    RegionalIndicators.country_code == country_code,
                    RegionalIndicators.indicator_name == indicator_name,
                    RegionalIndicators.year == year_value,
                    RegionalIndicators.source == source,
                )
                .first()
            )

            if indicator is None:
                indicator = RegionalIndicators(
                    country_code=country_code,
                    indicator_name=indicator_name,
                    year=year_value,
                    source=source,
                )
                db_session.add(indicator)

            indicator.value = indicator_value
            indicator.last_updated = datetime.utcnow()
            upserted += 1
        
        db_session.commit()
        logger.info(f"✅ Loaded {upserted} regional indicators from {source}")
        return True
    
    except ImportError:
        logger.warning("RegionalIndicators model not found; skipping DB load")
        return False
    except Exception as e:
        logger.error(f"Failed to load regional indicators: {e}")
        db_session.rollback()
        return False


def load_patient_features_to_db(
    df: pd.DataFrame,
    db_session
) -> bool:
    """
    Cache engineered patient features in database for quick lookup.
    
    Args:
        df: DataFrame with patient features (must include 'patient_id')
        db_session: SQLAlchemy session
    
    Returns:
        True if successful
    """
    try:
        from database.models import PatientFeatures
        
        if 'patient_id' not in df.columns:
            logger.error("DataFrame must include 'patient_id' column")
            return False
        
        upserted = 0
        for _, row in df.iterrows():
            patient_id_raw = row.get("patient_id")
            if pd.isna(patient_id_raw):
                logger.warning("Skipping feature row with null patient_id")
                continue
            patient_id = str(patient_id_raw).strip()
            if not patient_id:
                logger.warning("Skipping feature row with empty patient_id")
                continue

            features = (
                db_session.query(PatientFeatures)
                .filter(PatientFeatures.patient_id == patient_id)
                .first()
            )
            if features is None:
                features = PatientFeatures(patient_id=patient_id)
                db_session.add(features)

            features.age_years = int(row["age_years"]) if pd.notna(row.get("age_years")) else None
            features.gender_encoded = int(row["gender_encoded"]) if pd.notna(row.get("gender_encoded")) else None
            features.language_non_english = (
                int(row["language_non_english"]) if pd.notna(row.get("language_non_english")) else 0
            )
            features.baseline_phq9 = float(row["baseline_phq9"]) if pd.notna(row.get("baseline_phq9")) else None
            features.phq9_severity = row.get("phq9_severity") if pd.notna(row.get("phq9_severity")) else None
            features.comorbidity_count = int(row["comorbidity_count"]) if pd.notna(row.get("comorbidity_count")) else 0
            features.prior_treatments = int(row["prior_treatments"]) if pd.notna(row.get("prior_treatments")) else 0
            features.days_since_treatment = (
                int(row["days_since_treatment"]) if pd.notna(row.get("days_since_treatment")) else None
            )
            features.depression_prevalence_per100k = (
                float(row["depression_prevalence_per100k"])
                if pd.notna(row.get("depression_prevalence_per100k"))
                else None
            )
            features.mhda_burden_per100k = (
                float(row["mhda_burden_per100k"]) if pd.notna(row.get("mhda_burden_per100k")) else None
            )
            features.mean_wait_days_mh = (
                float(row["mean_wait_days_mh"]) if pd.notna(row.get("mean_wait_days_mh")) else None
            )
            features.mh_provider_density = (
                float(row["mh_provider_density"]) if pd.notna(row.get("mh_provider_density")) else None
            )
            features.austerity_index = (
                float(row["austerity_index"]) if pd.notna(row.get("austerity_index")) else None
            )
            upserted += 1
        
        db_session.commit()
        logger.info(f"✅ Cached {upserted} patient feature vectors")
        return True
    
    except ImportError:
        logger.warning("PatientFeatures model not found; skipping DB load")
        return False
    except Exception as e:
        logger.error(f"Failed to load patient features: {e}")
        db_session.rollback()
        return False
