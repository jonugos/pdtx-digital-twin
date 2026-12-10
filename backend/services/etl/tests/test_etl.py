"""
Unit tests for ETL service.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, date

from backend.services.etl.validator import DataValidator, validate_dataset
from backend.services.etl.feature_engineer import FeatureEngineer
from backend.services.etl.config import DATASETS


class TestDataValidator:
    """Test data validation logic."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.validator = DataValidator()
    
    def test_validate_empty_dataset(self):
        """Empty dataset should fail validation."""
        empty_df = pd.DataFrame()
        is_valid, issues = self.validator.validate_dataset("test", empty_df)
        assert not is_valid
        assert len(issues) > 0
    
    def test_validate_dataset_with_nulls(self):
        """Dataset with many nulls should raise warning."""
        df = pd.DataFrame({
            "col1": [1, 2, None, None, None] * 20,
            "col2": [None] * 100
        })
        is_valid, issues = self.validator.validate_dataset("test", df)
        assert not is_valid
        assert any("null" in issue.lower() for issue in issues)
    
    def test_validate_socrata_schema(self):
        """Socrata data should have provider columns."""
        row_count = 120
        df = pd.DataFrame({
            "provider_id": list(range(1, row_count + 1)),
            "hospital_name": [f"Hospital {i}" for i in range(row_count)],
            "state": ["CA"] * row_count,
            "bed_count": [100] * row_count,
            "ownership_type": ["private"] * row_count,
        })
        is_valid, issues = self.validator.validate_dataset("socrata", df)
        assert is_valid or len(issues) == 0
    
    def test_detect_outliers(self):
        """Test outlier detection with IQR method."""
        df = pd.DataFrame({
            "value": [1, 2, 3, 4, 5, 1000]  # 1000 is outlier
        })
        outliers = self.validator.detect_outliers(df, ["value"])
        assert "value" in outliers
        assert 5 in outliers["value"]  # Index of 1000
    
    def test_handle_missing_values_forward_fill(self):
        """Test forward fill for missing values."""
        df = pd.DataFrame({
            "value": [1, 2, None, None, 5]
        })
        filled = self.validator.handle_missing_values(df, strategy="forward_fill")
        assert not filled["value"].isnull().any()
        assert list(filled["value"]) == [1.0, 2.0, 2.0, 2.0, 5.0]
    
    def test_normalize_minmax(self):
        """Test min-max normalization."""
        df = pd.DataFrame({
            "value": [0, 50, 100]
        })
        normalized = self.validator.normalize_column(df, "value", method="minmax")
        assert normalized["value"].min() == 0.0
        assert normalized["value"].max() == 1.0
        assert list(normalized["value"]) == [0.0, 0.5, 1.0]


class TestFeatureEngineer:
    """Test feature engineering logic."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.engineer = FeatureEngineer(db_session=None)
    
    def test_phq9_severity_mapping(self):
        """Test PHQ-9 score to severity mapping."""
        assert self.engineer._phq9_severity_level(0) == "minimal"
        assert self.engineer._phq9_severity_level(7) == "mild"
        assert self.engineer._phq9_severity_level(12) == "moderate"
        assert self.engineer._phq9_severity_level(17) == "moderately_severe"
        assert self.engineer._phq9_severity_level(21) == "severe"
    
    def test_phq9_severity_none(self):
        """None score returns None severity."""
        assert self.engineer._phq9_severity_level(None) is None
    
    def test_regional_features_default(self):
        """Default regional features should be returned."""
        features = self.engineer._get_regional_features("UNKNOWN")
        assert "depression_prevalence_per100k" in features
        assert "mhda_burden_per100k" in features
        assert "mean_wait_days_mh" in features
        assert all(isinstance(v, (int, float)) for v in features.values())
    
    def test_regional_features_us_override(self):
        """US-specific features should override defaults."""
        features_us = self.engineer._get_regional_features("US")
        features_default = self.engineer._get_regional_features("UNKNOWN")
        
        # US should have different values than default
        assert features_us["depression_prevalence_per100k"] != features_default["depression_prevalence_per100k"]
    
    def test_stub_patient_features(self):
        """Stub features should have all required keys."""
        stub = self.engineer._stub_patient_features(12345)
        
        required_keys = [
            "patient_id", "age_years", "gender_encoded", "baseline_phq9",
            "comorbidity_count", "prior_treatments", "depression_prevalence_per100k"
        ]
        assert all(key in stub for key in required_keys)
        assert stub["patient_id"] == 12345
    
    def test_validate_features_empty(self):
        """Empty DataFrame should fail validation."""
        df = pd.DataFrame()
        is_valid, issues = FeatureEngineer.validate_features(df)
        assert not is_valid
    
    def test_validate_features_valid(self):
        """Valid feature DataFrame should pass."""
        df = pd.DataFrame({
            "patient_id": [1, 2, 3],
            "age_years": [30, 40, 50],
            "baseline_phq9": [10.0, 15.0, 20.0],
            "comorbidity_count": [0, 1, 2]
        })
        is_valid, issues = FeatureEngineer.validate_features(df)
        assert is_valid
        assert len(issues) == 0
    
    def test_validate_features_high_nulls(self):
        """DataFrame with >50% nulls should fail."""
        df = pd.DataFrame({
            "patient_id": [1, 2, 3],
            "value": [None, None, 1.0]  # 67% nulls
        })
        is_valid, issues = FeatureEngineer.validate_features(df)
        assert not is_valid
        assert any("null" in issue.lower() for issue in issues)
    
    def test_engineer_features_additions(self):
        """Feature engineering should add new columns."""
        df = pd.DataFrame({
            "patient_id": [1, 2],
            "age_years": [30, 40],
            "baseline_phq9": [15.0, 20.0],
            "comorbidity_count": [1, 2],
            "prior_treatments": [2, 1],
            "phq9_severity": ["moderate", "moderately_severe"]
        })
        engineered = self.engineer.engineer_features(df)
        
        # Should have more columns than input
        assert len(engineered.columns) > len(df.columns)
        
        # Should have specific engineered features
        assert "age_squared" in engineered.columns or "clinical_risk_score" in engineered.columns


class TestDatasets:
    """Test dataset configurations."""
    
    def test_all_datasets_have_required_fields(self):
        """All datasets should have name, description, and target."""
        for dataset_name, config in DATASETS.items():
            assert "name" in config, f"{dataset_name} missing 'name'"
            assert "description" in config, f"{dataset_name} missing 'description'"
            # target is optional for synthea (generates in-memory)
    
    def test_no_duplicate_targets(self):
        """Parquet targets should not overlap."""
        targets = []
        for config in DATASETS.values():
            if "target" in config:
                targets.append(config["target"])
        assert len(targets) == len(set(targets)), "Duplicate targets found"


# Pytest fixtures
@pytest.fixture
def sample_patient_features_df():
    """Generate sample feature DataFrame."""
    return pd.DataFrame({
        "patient_id": [1, 2, 3, 4, 5],
        "age_years": [25, 35, 45, 55, 65],
        "gender_encoded": [0, 1, 0, 1, 0],
        "baseline_phq9": [10.0, 15.0, 20.0, 12.0, 18.0],
        "phq9_severity": ["mild", "moderate", "severe", "mild", "moderate"],
        "comorbidity_count": [0, 1, 2, 1, 3],
        "prior_treatments": [0, 1, 2, 0, 3],
        "depression_prevalence_per100k": [5000] * 5,
    })


@pytest.fixture
def sample_regional_data_df():
    """Generate sample regional indicators DataFrame."""
    return pd.DataFrame({
        "country": ["US"] * 3 + ["UK"] * 3,
        "indicator": ["depression_prevalence", "mhda_burden", "wait_days"] * 2,
        "year": [2022, 2022, 2022, 2022, 2022, 2022],
        "value": [5800, 3200, 14, 4500, 2900, 42]
    })


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
