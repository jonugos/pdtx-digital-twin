"""
Database package initialization.
"""
from .config import Base, engine, SessionLocal, get_db
from .models import (
    User,
    AuditLog,
    SimulationRun,
    PolicyVersion,
    LearningFeedback,
    BayesianPrior,
    OutcomeObservation,
    RegionalIndicators,
    DataSourceHealth,
    Patient,
    Assessment,
    Referral,
    TreatmentAllocation,
    TreatmentPlan,
    PatientFeatures,
    ClinicalDecision
)

__all__ = [
    "Base",
    "engine",
    "SessionLocal",
    "get_db",
    "User",
    "AuditLog",
    "SimulationRun",
    "PolicyVersion",
    "LearningFeedback",
    "BayesianPrior",
    "OutcomeObservation",
    "RegionalIndicators",
    "DataSourceHealth",
    "Patient",
    "Assessment",
    "Referral",
    "TreatmentAllocation",
    "TreatmentPlan",
    "PatientFeatures",
    "ClinicalDecision"
]

def init_db():
    """Initialize database tables."""
    Base.metadata.create_all(bind=engine)

def drop_db():
    """Drop all database tables."""
    Base.metadata.drop_all(bind=engine)
