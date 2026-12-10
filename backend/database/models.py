"""
SQLAlchemy ORM models for core entities.
Compatible with both SQLite (development) and PostgreSQL (production).

Focused on adaptive digital twin operations — simulation, learning,
governance, and data pipeline monitoring.
"""
from sqlalchemy import Column, String, Integer, Float, Boolean, Date, DateTime, Text, ForeignKey, JSON
from sqlalchemy.sql import func
import uuid

from .config import Base


def generate_uuid():
    return str(uuid.uuid4())


class User(Base):
    """Minimal user model for audit trail."""
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    email = Column(String(255), unique=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255))
    role = Column(String(50), nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    event_time = Column(DateTime, server_default=func.now())
    user_id = Column(String(36))
    user_role = Column(String(100))
    action = Column(String(100))
    resource_type = Column(String(100))
    resource_id = Column(String(36))
    ip_address = Column(String(45))
    changes = Column(JSON)
    created_at = Column(DateTime, server_default=func.now())


# ============================================================================
# Simulation & Continuous Learning Models
# ============================================================================

class SimulationRun(Base):
    """Stores simulation run history for analysis and reproducibility."""
    __tablename__ = "simulation_runs"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    scenario_name = Column(String(255), nullable=False)
    scenario_type = Column(String(50), nullable=False)
    config_hash = Column(String(64))
    config_json = Column(JSON, nullable=False)

    status = Column(String(50), default='pending')
    replications = Column(Integer, default=10)
    random_seed = Column(Integer)

    kpi_results = Column(JSON)
    time_series_path = Column(String(500))

    started_at = Column(DateTime, server_default=func.now())
    completed_at = Column(DateTime)
    compute_seconds = Column(Float)

    created_by = Column(String(36))
    created_at = Column(DateTime, server_default=func.now())


class PolicyVersion(Base):
    """Versioned adaptive routing policies for governance and audit."""
    __tablename__ = "policy_versions"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    version_number = Column(Integer, nullable=False)
    policy_name = Column(String(255), nullable=False)

    mode = Column(String(50), nullable=False)
    parameters = Column(JSON, nullable=False)

    status = Column(String(50), default='draft')
    proposed_at = Column(DateTime, server_default=func.now())
    proposed_by = Column(String(36))
    approved_at = Column(DateTime)
    approved_by = Column(String(36))
    applied_at = Column(DateTime)
    retired_at = Column(DateTime)

    performance_metrics = Column(JSON)

    created_at = Column(DateTime, server_default=func.now())


class LearningFeedback(Base):
    """
    Captures feedback for continuous learning.
    Stores clinician overrides, outcome observations, and user corrections.
    """
    __tablename__ = "learning_feedback"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    feedback_type = Column(String(50), nullable=False)

    patient_id = Column(String(36), nullable=True)
    decision_id = Column(String(36), nullable=True)
    simulation_run_id = Column(String(36), ForeignKey("simulation_runs.id"), nullable=True)

    original_prediction = Column(JSON)
    original_confidence = Column(Float)

    corrected_value = Column(JSON)
    feedback_reason = Column(Text)
    feedback_category = Column(String(100))

    observed_outcome = Column(JSON)
    outcome_date = Column(DateTime)

    provided_by = Column(String(36))
    provided_at = Column(DateTime, server_default=func.now())

    incorporated = Column(Boolean, default=False)
    incorporated_at = Column(DateTime)
    incorporated_in_version = Column(String(36))

    created_at = Column(DateTime, server_default=func.now())


# ============================================================================
# Bayesian Learning Models
# ============================================================================

class BayesianPrior(Base):
    """
    Stores Bayesian prior/posterior state for learnable parameters.
    Uses Beta distribution conjugate priors for probability parameters.
    """
    __tablename__ = "bayesian_priors"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    parameter_name = Column(String(100), unique=True, nullable=False)
    parameter_description = Column(Text)

    prior_alpha = Column(Float, nullable=False)
    prior_beta = Column(Float, nullable=False)
    evidence_source = Column(String(255))

    observed_successes = Column(Integer, default=0)
    observed_failures = Column(Integer, default=0)

    posterior_mean = Column(Float)
    posterior_variance = Column(Float)
    credible_lower_95 = Column(Float)
    credible_upper_95 = Column(Float)

    confidence_level = Column(String(50), default='prior_only')
    last_updated = Column(DateTime, server_default=func.now())
    observation_count = Column(Integer, default=0)

    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class OutcomeObservation(Base):
    """
    Individual outcome observations for Bayesian learning.
    Each observation represents a single treatment outcome (success/failure).
    """
    __tablename__ = "outcome_observations"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    parameter_name = Column(String(100), ForeignKey("bayesian_priors.parameter_name"), nullable=False)

    success = Column(Boolean, nullable=False)
    patient_id = Column(String(36), nullable=True)
    treatment_allocation_id = Column(String(36), nullable=True)

    pathway_type = Column(String(50))
    severity_at_start = Column(String(50))
    age_group = Column(String(50))

    phq9_start = Column(Integer)
    phq9_end = Column(Integer)
    sessions_completed = Column(Integer)

    observed_at = Column(DateTime, server_default=func.now())
    recorded_by = Column(String(36))
    data_source = Column(String(100))

    incorporated = Column(Boolean, default=False)
    incorporated_at = Column(DateTime)

    created_at = Column(DateTime, server_default=func.now())


class RegionalIndicators(Base):
    """Public health data aggregated by region/country."""
    __tablename__ = "regional_indicators"

    id = Column(Integer, primary_key=True)
    country_code = Column(String(3), nullable=False, index=True)
    indicator_name = Column(String(100), nullable=False)
    year = Column(Integer, index=True)
    value = Column(Float)
    source = Column(String(50))
    last_updated = Column(DateTime, server_default=func.now(), onupdate=func.now())
    created_at = Column(DateTime, server_default=func.now())


class DataSourceHealth(Base):
    """
    Metadata and reliability status for external/source ingestion pipelines.
    """
    __tablename__ = "data_source_health"

    id = Column(Integer, primary_key=True)
    source_key = Column(String(100), nullable=False, unique=True, index=True)
    source_name = Column(String(255))
    source_url = Column(String(500))
    status = Column(String(50), default="unknown")
    schema_version = Column(String(50), default="1.0")
    expected_refresh_hours = Column(Integer, default=24)

    last_run_at = Column(DateTime)
    last_success_at = Column(DateTime)
    last_failure_at = Column(DateTime)

    last_row_count = Column(Integer)
    previous_row_count = Column(Integer)
    row_delta = Column(Integer)
    issue_count = Column(Integer, default=0)

    freshness_status = Column(String(50), default="unknown")
    freshness_lag_hours = Column(Float)
    details = Column(JSON)

    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


# ============================================================================
# Stub models — read-only references for adaptive learning queries.
# No routers create records through these; they exist for historical data access.
# ============================================================================

class Patient(Base):
    """Minimal patient stub for adaptive learning queries."""
    __tablename__ = "patients"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    external_id = Column(String(100), unique=True, index=True)
    date_of_birth = Column(Date)
    gender = Column(String(50))
    language = Column(String(10))
    country = Column(String(10))
    medical_history_json = Column(JSON)
    created_at = Column(DateTime, server_default=func.now())


class Assessment(Base):
    """Observed assessment records used for outcome summaries."""
    __tablename__ = "assessments"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    patient_id = Column(String(36), ForeignKey("patients.id"), nullable=False, index=True)
    assessment_type = Column(String(50))
    score = Column(Integer)
    phq9_score = Column(Integer)
    assessment_date = Column(DateTime, server_default=func.now(), index=True)
    created_at = Column(DateTime, server_default=func.now())


class Referral(Base):
    """Operational referral records used by queue and breach monitoring."""
    __tablename__ = "referrals"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    patient_id = Column(String(36), ForeignKey("patients.id"), nullable=False, index=True)
    urgency_level = Column(String(50))
    status = Column(String(50), default="pending", index=True)
    created_at = Column(DateTime, server_default=func.now(), index=True)


class TreatmentAllocation(Base):
    """Operational pathway allocations used for capacity monitoring."""
    __tablename__ = "treatment_allocations"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    patient_id = Column(String(36), ForeignKey("patients.id"), nullable=False, index=True)
    referral_id = Column(String(36), ForeignKey("referrals.id"))
    pathway_type = Column(String(50), nullable=False)
    status = Column(String(50), default="allocated", index=True)
    allocation_date = Column(DateTime, server_default=func.now())
    created_at = Column(DateTime, server_default=func.now())


class TreatmentPlan(Base):
    """Historical treatment plans used when building patient features."""
    __tablename__ = "treatment_plans"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    patient_id = Column(String(36), ForeignKey("patients.id"), nullable=False, index=True)
    created_at = Column(DateTime, server_default=func.now())


class PatientFeatures(Base):
    """Cached engineered patient features for demos and ETL compatibility."""
    __tablename__ = "patient_features"

    patient_id = Column(String(36), ForeignKey("patients.id"), primary_key=True)
    age_years = Column(Integer)
    gender_encoded = Column(Integer)
    language_non_english = Column(Integer, default=0)
    baseline_phq9 = Column(Float)
    phq9_severity = Column(String(50))
    comorbidity_count = Column(Integer, default=0)
    prior_treatments = Column(Integer, default=0)
    days_since_treatment = Column(Integer)
    depression_prevalence_per100k = Column(Float)
    mhda_burden_per100k = Column(Float)
    mean_wait_days_mh = Column(Float)
    mh_provider_density = Column(Float)
    austerity_index = Column(Float)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class ClinicalDecision(Base):
    """Minimal clinical decision stub for adaptive learning queries."""
    __tablename__ = "clinical_decisions"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    patient_id = Column(String(36), ForeignKey("patients.id"), nullable=False)
    decision_type = Column(String(100), nullable=False)
    recommended_action = Column(String(100))
    recommendation_rationale = Column(Text)
    model_version = Column(String(50))
    model_confidence = Column(Float)
    feature_importance = Column(JSON)
    decided_by = Column(String(36))
    decision_date = Column(DateTime, server_default=func.now())
    overridden = Column(Boolean, default=False)
    override_reason = Column(Text)
    created_at = Column(DateTime, server_default=func.now())
