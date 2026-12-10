"""
Feature Engineering Service

Transforms raw patient data and regional indicators into model-ready feature vectors.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Creates feature vectors for patients and cohorts.
    
    Combines:
    - Demographics (age, gender, language)
    - Clinical (PHQ-9 baseline, comorbidities, treatment history)
    - Regional (prevalence, burden, wait times)
    """

    _DEFAULT_REGIONAL_FEATURES: Dict[str, float] = {
        "depression_prevalence_per100k": 5000.0,  # WHO GHO estimate
        "mhda_burden_per100k": 3000.0,            # GBD burden proxy
        "mean_wait_days_mh": 30.0,                # Typical routine wait proxy
        "mh_provider_density": 1.5,               # Providers per 100k proxy
        "austerity_index": 0.5,                   # Fiscal pressure proxy
    }

    _COUNTRY_ADJUSTMENTS: Dict[str, Dict[str, float]] = {
        "US": {"depression_prevalence_per100k": 5800.0, "mean_wait_days_mh": 14.0},
        "UK": {"depression_prevalence_per100k": 4500.0, "mean_wait_days_mh": 42.0},
        "DE": {"depression_prevalence_per100k": 4200.0, "mean_wait_days_mh": 21.0},
        "SE": {"depression_prevalence_per100k": 5500.0, "mean_wait_days_mh": 7.0},
    }

    _COUNTRY_CODE_ALIASES: Dict[str, str] = {
        # Common alpha-2 -> alpha-3 mappings used in this project.
        "US": "USA",
        "UK": "GBR",
        "GB": "GBR",
        "DE": "DEU",
        "SE": "SWE",
        "FR": "FRA",
        "NL": "NLD",
        "BE": "BEL",
        "AT": "AUT",
        "NO": "NOR",
        "DK": "DNK",
        "FI": "FIN",
        "ES": "ESP",
        "IT": "ITA",
        "PT": "PRT",
        "IE": "IRL",
    }

    _INDICATOR_PATTERNS: Dict[str, List[str]] = {
        "depression_prevalence_per100k": [
            "depression_prevalence_per100k",
            "depression_prevalence",
            "mh_depression_prevalence",
            "mhdiability",
            "mtnh_men_depression",
            "ehis_de",
        ],
        "mhda_burden_per100k": [
            "mhda_burden_per100k",
            "mhda_burden",
            "daly",
            "depressive_disorders",
            "major_depressive",
            "anxiety_disorders",
            "yld",
            "yll",
        ],
        "mean_wait_days_mh": [
            "mean_wait_days_mh",
            "wait_days",
            "wait_time",
            "waiting_time",
            "rtt",
        ],
        "mh_provider_density": [
            "mh_provider_density",
            "provider_density",
            "provider_per_100k",
            "psychiatrist_density",
            "workforce",
        ],
        "austerity_index": [
            "austerity_index",
            "health_expenditure_pct_gdp",
            "health_expenditure",
            "phex",
            "spend",
            "gdp",
        ],
    }
    
    def __init__(self, db_session=None):
        """
        Initialize feature engineer.
        
        Args:
            db_session: SQLAlchemy session for database queries (optional)
        """
        self.db = db_session
    
    def build_patient_features(self, patient_id: str) -> Optional[Dict[str, float]]:
        """
        Build complete feature vector for a single patient.
        
        Combines demographic, clinical, treatment history, and regional features.
        
        Args:
            patient_id: Patient database ID
        
        Returns:
            Dictionary with all feature values, or None if patient not found
        """
        if not self.db:
            logger.warning("Database session not available; using stub features")
            return self._stub_patient_features(patient_id)
        
        try:
            from database.models import Patient, Assessment, TreatmentPlan
            
            patient = self.db.query(Patient).filter(Patient.id == patient_id).first()
            if not patient:
                logger.warning(f"Patient {patient_id} not found")
                return None
            
            features = {"patient_id": patient_id}
            
            # 1. DEMOGRAPHIC FEATURES
            if patient.date_of_birth:
                age_days = (datetime.now().date() - patient.date_of_birth).days
                features["age_years"] = age_days // 365
            else:
                features["age_years"] = None
            
            features["gender_encoded"] = 1 if patient.gender == "M" else (0 if patient.gender == "F" else None)
            features["language_non_english"] = 1 if patient.language and patient.language.lower() != "en" else 0
            
            # 2. CLINICAL FEATURES
            latest_assessment = self.db.query(Assessment).filter(
                Assessment.patient_id == patient_id
            ).order_by(Assessment.assessment_date.desc()).first()
            
            if latest_assessment:
                features["baseline_phq9"] = latest_assessment.phq9_score
                features["phq9_severity"] = self._phq9_severity_level(latest_assessment.phq9_score)
            else:
                features["baseline_phq9"] = None
                features["phq9_severity"] = None
            
            # Count documented comorbidities
            comorbidities = patient.medical_history_json.get("conditions", []) if patient.medical_history_json else []
            features["comorbidity_count"] = len(comorbidities)
            
            # 3. TREATMENT HISTORY
            prior_treatments = self.db.query(TreatmentPlan).filter(
                TreatmentPlan.patient_id == patient_id
            ).all()
            
            features["prior_treatments"] = len(prior_treatments)
            
            if prior_treatments:
                latest_treatment = max(prior_treatments, key=lambda t: t.created_at)
                days_since = (datetime.now() - latest_treatment.created_at).days
                features["days_since_treatment"] = min(days_since, 365)  # Cap at 1 year
            else:
                features["days_since_treatment"] = None
            
            # 4. REGIONAL / CONTEXTUAL FEATURES
            regional = self._get_regional_features(patient.country or "US")
            features.update(regional)
            
            return features
        
        except ImportError:
            logger.warning("Database models not available; using stub features")
            return self._stub_patient_features(patient_id)
        except Exception as e:
            logger.error(f"Error building features for patient {patient_id}: {e}")
            return None
    
    def build_cohort_features(self, patient_ids: List[str]) -> pd.DataFrame:
        """
        Build feature vectors for a cohort of patients.
        
        Args:
            patient_ids: List of patient IDs
        
        Returns:
            DataFrame with one row per patient
        """
        features_list = []
        
        for pid in patient_ids:
            features = self.build_patient_features(pid)
            if features:
                features_list.append(features)
        
        if not features_list:
            logger.warning("No features generated for any patients")
            return pd.DataFrame()
        
        df = pd.DataFrame(features_list)
        logger.info(f"Built features for {len(df)} patients ({len(patient_ids) - len(df)} missing)")
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform additional feature engineering on raw data.
        
        Operations:
        - Interaction terms (age × comorbidities)
        - Polynomial features (age²)
        - Derived categories (severity from score)
        
        Args:
            df: DataFrame with base features
        
        Returns:
            DataFrame with engineered features
        """
        df_eng = df.copy()
        
        # Interaction: severity × prior treatments (confounding effect)
        if "phq9_severity" in df_eng.columns and "prior_treatments" in df_eng.columns:
            # Create severity numeric
            severity_map = {"minimal": 0, "mild": 1, "moderate": 2, "moderately_severe": 3, "severe": 4}
            severity_numeric = df_eng["phq9_severity"].map(severity_map).fillna(2)
            df_eng["severity_treatment_interaction"] = severity_numeric * (df_eng["prior_treatments"] + 1)
        
        # Polynomial: age² (nonlinear relationship)
        if "age_years" in df_eng.columns:
            df_eng["age_squared"] = (df_eng["age_years"] ** 2).fillna(0)
        
        # Risk score (weighted combination)
        risk_components = []
        if "baseline_phq9" in df_eng.columns:
            risk_components.append(df_eng["baseline_phq9"] / 27)  # Normalize to [0,1]
        if "comorbidity_count" in df_eng.columns:
            risk_components.append(df_eng["comorbidity_count"] / 10)
        
        if risk_components:
            df_eng["clinical_risk_score"] = sum(risk_components) / len(risk_components)
        
        logger.info(f"Engineered {len(df_eng.columns) - len(df.columns)} new features")
        return df_eng
    
    def _phq9_severity_level(self, score: int) -> Optional[str]:
        """Map PHQ-9 score to severity level."""
        if score is None:
            return None
        
        score = int(score)
        if score < 5:
            return "minimal"
        elif score < 10:
            return "mild"
        elif score < 15:
            return "moderate"
        elif score < 20:
            return "moderately_severe"
        else:
            return "severe"
    
    def _get_regional_features(self, country_code: str) -> Dict[str, Optional[float]]:
        """
        Fetch regional health indicators for patient's country/region.

        Uses the `regional_indicators` table when available, and falls back
        to conservative defaults when data is missing.
        
        Args:
            country_code: ISO country code (e.g., 'US', 'DE', 'UK')
        
        Returns:
            Dictionary of regional features
        """
        normalized_country = str(country_code or "").strip().upper() or "US"
        features: Dict[str, float] = dict(self._DEFAULT_REGIONAL_FEATURES)

        # First, try DB-backed indicators if a session is available.
        if self.db:
            try:
                from database.models import RegionalIndicators

                country_candidates = self._country_candidates(normalized_country)
                rows = (
                    self.db.query(RegionalIndicators)
                    .filter(RegionalIndicators.country_code.in_(country_candidates))
                    .order_by(
                        RegionalIndicators.year.desc(),
                        RegionalIndicators.last_updated.desc(),
                    )
                    .all()
                )

                for row in rows:
                    mapped_key = self._map_indicator_name(row.indicator_name)
                    if not mapped_key or row.value is None:
                        continue
                    # Rows are sorted newest-first; keep first value per feature.
                    if features.get(mapped_key) == self._DEFAULT_REGIONAL_FEATURES[mapped_key]:
                        features[mapped_key] = float(row.value)
            except Exception as exc:
                logger.warning("Regional indicator lookup failed for %s: %s", normalized_country, exc)

        # Country adjustments remain as a safety net only where defaults persist.
        adjustments = self._COUNTRY_ADJUSTMENTS.get(normalized_country, {})
        for key, value in adjustments.items():
            if features.get(key) == self._DEFAULT_REGIONAL_FEATURES.get(key):
                features[key] = value

        return features

    @classmethod
    def _country_candidates(cls, country_code: str) -> List[str]:
        country = str(country_code or "").strip().upper()
        if not country:
            return ["US", "USA"]

        reverse_alias = {v: k for k, v in cls._COUNTRY_CODE_ALIASES.items()}
        candidates = {country}
        if country in cls._COUNTRY_CODE_ALIASES:
            candidates.add(cls._COUNTRY_CODE_ALIASES[country])
        if country in reverse_alias:
            candidates.add(reverse_alias[country])
        return sorted(candidates)

    @classmethod
    def _map_indicator_name(cls, indicator_name: Optional[str]) -> Optional[str]:
        if not indicator_name:
            return None

        normalized = str(indicator_name).strip().lower()
        normalized = normalized.replace("-", "_").replace(" ", "_")

        for feature_name, patterns in cls._INDICATOR_PATTERNS.items():
            if any(token in normalized for token in patterns):
                return feature_name
        return None
    
    def _stub_patient_features(self, patient_id: int) -> Dict[str, float]:
        """Generate stub features for testing (when DB not available)."""
        return {
            "patient_id": patient_id,
            "age_years": 45,
            "gender_encoded": 1,
            "language_non_english": 0,
            "baseline_phq9": 16.0,
            "phq9_severity": "moderately_severe",
            "comorbidity_count": 1,
            "prior_treatments": 2,
            "days_since_treatment": 180,
            "depression_prevalence_per100k": 5000.0,
            "mhda_burden_per100k": 3000.0,
            "mean_wait_days_mh": 30.0,
            "mh_provider_density": 1.5,
            "austerity_index": 0.5,
        }
    
    @staticmethod
    def validate_features(df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Check feature DataFrame for quality issues.
        
        Args:
            df: Feature DataFrame
        
        Returns:
            (is_valid, list_of_issues)
        """
        issues = []
        
        if df.empty:
            return False, ["DataFrame is empty"]
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Check for all NaN columns
        for col in numeric_cols:
            if df[col].isna().all():
                issues.append(f"Column {col} is entirely NaN")
        
        # Check for high null fractions
        null_frac = df.isnull().sum() / len(df)
        high_null = null_frac[null_frac > 0.5].index.tolist()
        if high_null:
            issues.append(f"Columns with >50% nulls: {high_null}")
        
        # Check for NaN in required columns
        required = ["age_years", "baseline_phq9", "comorbidity_count"]
        missing_required = [c for c in required if c in df.columns and df[c].isna().all()]
        if missing_required:
            issues.append(f"Required columns entirely missing: {missing_required}")
        
        is_valid = len(issues) == 0
        return is_valid, issues
