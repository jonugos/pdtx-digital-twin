"""
Data Validation Service

Quality checks and schema validation for ingested datasets.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
import logging

from .config import VALIDATION_CONFIG

logger = logging.getLogger(__name__)


class DataValidator:
    """Validates ingested data against schema and quality thresholds."""
    
    def __init__(self):
        self.config = VALIDATION_CONFIG
    
    def validate_dataset(self, name: str, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Check data quality and schema compliance.
        
        Returns:
            (is_valid, list_of_issues)
        """
        issues = []
        
        if data is None or len(data) == 0:
            return False, ["Dataset is empty"]
        
        # Check minimum samples
        if len(data) < self.config["min_samples"]:
            issues.append(f"Too few samples: {len(data)} < {self.config['min_samples']}")
        
        # Check null fractions
        null_fractions = data.isnull().sum() / len(data)
        high_null_cols = null_fractions[null_fractions > self.config["max_null_fraction"]].index.tolist()
        if high_null_cols:
            issues.append(f"High null fractions in: {high_null_cols}")
        
        # Dataset-specific schema checks
        schema = self._get_schema(name)
        if schema:
            missing_cols = set(schema) - set(data.columns)
            if missing_cols:
                issues.append(f"Missing columns: {missing_cols}")
            
            # Type checks for expected ID columns
            for col in schema:
                if col.endswith("_id") and col in data.columns:
                    if not pd.api.types.is_numeric_dtype(data[col]):
                        issues.append(f"Column {col} should be numeric but is {data[col].dtype}")
        
        # Check date ranges
        if "year" in data.columns:
            min_year = data["year"].min()
            if pd.notna(min_year) and min_year < self.config["min_year"]:
                issues.append(f"Year range implausible: min={min_year} < {self.config['min_year']}")
        
        is_valid = len(issues) == 0
        if is_valid:
            logger.info(f"✅ {name} validation passed ({len(data)} rows)")
        else:
            logger.warning(f"⚠️ {name} validation issues: {'; '.join(issues)}")
        
        return is_valid, issues
    
    def detect_outliers(self, df: pd.DataFrame, numeric_cols: List[str] = None) -> Dict[str, List[int]]:
        """Detect outliers using IQR method."""
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        outliers = {}
        multiplier = self.config["outlier_iqr_multiplier"]
        
        for col in numeric_cols:
            if col not in df.columns:
                continue
            
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outlier_indices = df[outlier_mask].index.tolist()
            
            if outlier_indices:
                outliers[col] = outlier_indices
                logger.debug(f"Found {len(outlier_indices)} outliers in {col}")
        
        return outliers
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = "forward_fill") -> pd.DataFrame:
        """
        Fill missing values using specified strategy.
        
        Args:
            strategy: 'forward_fill', 'backward_fill', 'drop', or 'mean'
        """
        if strategy == "forward_fill":
            return df.ffill().bfill()
        elif strategy == "backward_fill":
            return df.bfill().ffill()
        elif strategy == "drop":
            return df.dropna()
        elif strategy == "mean":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            return df
        else:
            logger.warning(f"Unknown strategy {strategy}; returning unchanged")
            return df
    
    def normalize_column(self, df: pd.DataFrame, col: str, method: str = "minmax") -> pd.DataFrame:
        """Normalize numeric column."""
        if method == "minmax":
            min_val = df[col].min()
            max_val = df[col].max()
            df[col] = (df[col] - min_val) / (max_val - min_val)
        elif method == "zscore":
            mean_val = df[col].mean()
            std_val = df[col].std()
            df[col] = (df[col] - mean_val) / std_val
        return df
    
    def _get_schema(self, name: str) -> List[str]:
        """Return expected columns for dataset."""
        schemas = {
            "socrata": ["provider_id", "hospital_name", "state", "bed_count", "ownership_type"],
            "eurostat": ["country", "indicator", "year", "value"],
            "who_gho": ["country", "indicator", "year", "value"],
            "world_bank_health_expenditure": ["country", "indicator", "year", "value"],
            "ons_dataset_api": ["country", "indicator", "year", "value"],
            "gbd": ["location_id", "cause", "metric", "year", "value"],
            "nhs_wlmds": ["country", "indicator", "year", "value", "period", "metric", "waiting_band"],
            "nhs_ae_monthly": ["country", "indicator", "year", "value", "period", "metric", "category"],
            "nhs_iucadc": ["country", "indicator", "year", "value", "period", "metric", "category"],
            "bpi_challenge": ["case_key", "event_index", "event_name", "event_timestamp"],
            "synthea": ["patient_id", "birthdate", "gender", "primary_condition"],
            "fhir_sandbox": [
                "resource_type",
                "resource_id",
                "subject_id",
                "code",
                "status",
                "effective_datetime",
                "value_numeric",
            ],
        }
        return schemas.get(name, [])


def validate_dataset(name: str, data: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Convenience function for module-level import."""
    validator = DataValidator()
    return validator.validate_dataset(name, data)
