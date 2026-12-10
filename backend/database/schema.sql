-- PDTx Platform Database Schema
-- PostgreSQL 14+ with TimescaleDB extension

-- Enable extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "timescaledb";

-- ============================================================================
-- CORE ENTITIES
-- ============================================================================

-- Patients table
CREATE TABLE patients (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    external_id VARCHAR(255) UNIQUE,  -- EHR system ID
    date_of_birth DATE NOT NULL,
    gender VARCHAR(50),
    language_preference VARCHAR(10) DEFAULT 'nb',  -- Norwegian Bokmål
    digital_access_level VARCHAR(50),  -- high, medium, low
    consent_research BOOLEAN DEFAULT FALSE,
    consent_data_sharing BOOLEAN DEFAULT FALSE,
    consent_timestamp TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Clinical assessments (PHQ-9, GAD-7, etc.)
CREATE TABLE assessments (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    assessment_type VARCHAR(50) NOT NULL,  -- PHQ9, GAD7, WSAS, etc.
    score INTEGER NOT NULL,
    severity_category VARCHAR(50),  -- none, mild, moderate, severe
    responses JSONB,  -- Individual item responses
    assessed_by UUID,  -- Clinician or self-reported
    assessment_date TIMESTAMPTZ DEFAULT NOW(),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create hypertable for time-series assessment data
SELECT create_hypertable('assessments', 'assessment_date');

-- Patient baseline data
CREATE TABLE patient_baselines (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    comorbidities JSONB,  -- Array of conditions
    previous_treatments JSONB,  -- Treatment history
    social_determinants JSONB,  -- Housing, employment, support
    preferences JSONB,  -- Treatment preferences
    baseline_date TIMESTAMPTZ DEFAULT NOW(),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================================
-- PATHWAY MANAGEMENT
-- ============================================================================

-- Referrals
CREATE TABLE referrals (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    referring_source VARCHAR(100),  -- primary_care, self_referral, emergency
    referring_clinician_id UUID,
    priority_score INTEGER,  -- 1-10 scale
    urgency_level VARCHAR(50),  -- routine, urgent, emergency
    referral_reason TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    status VARCHAR(50) DEFAULT 'pending'  -- pending, triaged, allocated, completed
);

-- Triage decisions
CREATE TABLE triage_decisions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    referral_id UUID NOT NULL REFERENCES referrals(id) ON DELETE CASCADE,
    triaged_by UUID NOT NULL,
    eligible BOOLEAN NOT NULL,
    priority_adjustment INTEGER,  -- Adjustment to initial priority
    triage_notes TEXT,
    triage_date TIMESTAMPTZ DEFAULT NOW(),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Treatment allocations
CREATE TABLE treatment_allocations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    referral_id UUID REFERENCES referrals(id),
    pathway_type VARCHAR(50) NOT NULL,  -- pdtx, f2f_standard, hybrid
    intensity_level VARCHAR(50),  -- low, moderate, high
    allocated_by UUID NOT NULL,
    allocation_date TIMESTAMPTZ DEFAULT NOW(),
    estimated_start_date TIMESTAMPTZ,
    actual_start_date TIMESTAMPTZ,
    status VARCHAR(50) DEFAULT 'allocated',  -- allocated, in_progress, completed, dropped_out
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Treatment plans
CREATE TABLE treatment_plans (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    allocation_id UUID NOT NULL REFERENCES treatment_allocations(id) ON DELETE CASCADE,
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    treating_clinician_id UUID,
    planned_sessions INTEGER,
    planned_duration_weeks INTEGER,
    intervention_type VARCHAR(100),  -- CBT, medication, digital_therapy, etc.
    monitoring_schedule JSONB,  -- Frequency of assessments
    plan_notes TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Treatment sessions
CREATE TABLE treatment_sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    treatment_plan_id UUID NOT NULL REFERENCES treatment_plans(id) ON DELETE CASCADE,
    session_number INTEGER NOT NULL,
    session_date TIMESTAMPTZ NOT NULL,
    duration_minutes INTEGER,
    clinician_id UUID,
    session_notes TEXT,
    patient_engagement VARCHAR(50),  -- high, medium, low
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_sessions_date ON treatment_sessions(session_date);

-- ============================================================================
-- CLINICAL DIGITAL TWIN
-- ============================================================================

-- Patient state snapshots
CREATE TABLE patient_states (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    snapshot_date TIMESTAMPTZ DEFAULT NOW(),
    current_severity VARCHAR(50),
    current_risk_level VARCHAR(50),  -- low, medium, high
    adherence_score FLOAT,  -- 0-1 scale
    engagement_level VARCHAR(50),
    recent_assessments JSONB,
    recent_sessions JSONB,
    state_vector JSONB,  -- Feature vector for ML
    created_at TIMESTAMPTZ DEFAULT NOW()
);

SELECT create_hypertable('patient_states', 'snapshot_date');

-- Clinical decisions and recommendations
CREATE TABLE clinical_decisions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    decision_type VARCHAR(100) NOT NULL,  -- allocation, step_up, step_down, discharge
    recommended_action VARCHAR(100),
    recommendation_rationale TEXT,
    model_version VARCHAR(50),
    model_confidence FLOAT,
    feature_importance JSONB,  -- Top features and their values
    decided_by UUID,  -- Clinician who made final decision
    decision_date TIMESTAMPTZ DEFAULT NOW(),
    overridden BOOLEAN DEFAULT FALSE,
    override_reason TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_decisions_patient ON clinical_decisions(patient_id, decision_date DESC);
CREATE INDEX idx_decisions_overridden ON clinical_decisions(overridden) WHERE overridden = TRUE;

-- ============================================================================
-- OPERATIONAL DIGITAL TWIN
-- ============================================================================

-- Queue snapshots
CREATE TABLE queue_snapshots (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    snapshot_time TIMESTAMPTZ DEFAULT NOW(),
    service_type VARCHAR(100),  -- triage, intake, therapy, psychiatry
    location VARCHAR(100),
    queue_depth INTEGER NOT NULL,
    waiting_patients JSONB,  -- Array of patient IDs and wait times
    created_at TIMESTAMPTZ DEFAULT NOW()
);

SELECT create_hypertable('queue_snapshots', 'snapshot_time');

-- Capacity tracking
CREATE TABLE capacity_records (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    record_date DATE NOT NULL,
    service_type VARCHAR(100),
    location VARCHAR(100),
    available_fte FLOAT,
    available_slots INTEGER,
    utilization_rate FLOAT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_capacity_date ON capacity_records(record_date, service_type);

-- Operational events
CREATE TABLE operational_events (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    event_time TIMESTAMPTZ DEFAULT NOW(),
    event_type VARCHAR(100),  -- queue_update, capacity_change, breach_alert
    service_type VARCHAR(100),
    location VARCHAR(100),
    event_data JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

SELECT create_hypertable('operational_events', 'event_time');

-- ============================================================================
-- ADAPTIVE AI ORCHESTRATOR
-- ============================================================================

-- Model versions registry
CREATE TABLE model_versions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name VARCHAR(100) NOT NULL,
    version VARCHAR(50) NOT NULL UNIQUE,
    model_type VARCHAR(50),  -- classification, regression, reinforcement_learning
    training_date TIMESTAMPTZ,
    deployment_date TIMESTAMPTZ,
    status VARCHAR(50) DEFAULT 'shadow',  -- shadow, active, deprecated
    performance_metrics JSONB,
    model_card_url TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Policy versions
CREATE TABLE policy_versions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    policy_name VARCHAR(100) NOT NULL,
    version VARCHAR(50) NOT NULL,
    policy_type VARCHAR(50),  -- clinical, operational
    policy_parameters JSONB NOT NULL,
    effective_from TIMESTAMPTZ,
    effective_until TIMESTAMPTZ,
    approved_by UUID,
    approval_date TIMESTAMPTZ,
    status VARCHAR(50) DEFAULT 'draft',  -- draft, approved, active, deprecated
    evaluation_results JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Drift monitoring
CREATE TABLE drift_reports (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version_id UUID REFERENCES model_versions(id),
    report_date TIMESTAMPTZ DEFAULT NOW(),
    drift_score FLOAT,
    drift_detected BOOLEAN,
    affected_features JSONB,
    recommended_action VARCHAR(100),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Fairness monitoring
CREATE TABLE fairness_reports (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version_id UUID REFERENCES model_versions(id),
    report_date TIMESTAMPTZ DEFAULT NOW(),
    protected_attributes JSONB,  -- gender, age_group, etc.
    parity_metrics JSONB,  -- Outcome rates by group
    disparate_impact FLOAT,
    meets_fairness_threshold BOOLEAN,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- External data/source reliability metadata
CREATE TABLE data_source_health (
    id SERIAL PRIMARY KEY,
    source_key VARCHAR(100) NOT NULL UNIQUE,
    source_name VARCHAR(255),
    source_url VARCHAR(500),
    status VARCHAR(50) DEFAULT 'unknown',  -- success, failed, unknown
    schema_version VARCHAR(50) DEFAULT '1.0',
    expected_refresh_hours INTEGER DEFAULT 24,
    last_run_at TIMESTAMPTZ,
    last_success_at TIMESTAMPTZ,
    last_failure_at TIMESTAMPTZ,
    last_row_count INTEGER,
    previous_row_count INTEGER,
    row_delta INTEGER,
    issue_count INTEGER DEFAULT 0,
    freshness_status VARCHAR(50) DEFAULT 'unknown',  -- fresh, stale, critical, missing
    freshness_lag_hours FLOAT,
    details JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_source_health_status ON data_source_health(status, freshness_status);

-- ============================================================================
-- AUDIT & COMPLIANCE
-- ============================================================================

-- Comprehensive audit log
CREATE TABLE audit_log (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    event_time TIMESTAMPTZ DEFAULT NOW(),
    user_id UUID,
    user_role VARCHAR(100),
    action VARCHAR(100),  -- create, read, update, delete, login, export
    resource_type VARCHAR(100),  -- patient, assessment, decision, etc.
    resource_id UUID,
    ip_address INET,
    changes JSONB,  -- Before/after for updates
    created_at TIMESTAMPTZ DEFAULT NOW()
);

SELECT create_hypertable('audit_log', 'event_time');
CREATE INDEX idx_audit_user ON audit_log(user_id, event_time DESC);
CREATE INDEX idx_audit_resource ON audit_log(resource_type, resource_id);

-- Consent records
CREATE TABLE consent_records (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    consent_type VARCHAR(100) NOT NULL,  -- data_processing, research, sharing
    consented BOOLEAN NOT NULL,
    consent_date TIMESTAMPTZ NOT NULL,
    withdrawn_date TIMESTAMPTZ,
    consent_version VARCHAR(50),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================================
-- USERS & ROLES (Simplified for MVP)
-- ============================================================================

CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    email VARCHAR(255) UNIQUE NOT NULL,
    hashed_password VARCHAR(255) NOT NULL,
    full_name VARCHAR(255),
    role VARCHAR(50) NOT NULL,  -- patient, primary_care, triage, specialist, service_manager, admin
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================================
-- TRIGGERS FOR UPDATED_AT
-- ============================================================================

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_patients_updated_at BEFORE UPDATE ON patients
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_treatment_plans_updated_at BEFORE UPDATE ON treatment_plans
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_users_updated_at BEFORE UPDATE ON users
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- VIEWS FOR COMMON QUERIES
-- ============================================================================

-- Active pathways with current status
CREATE VIEW active_pathways AS
SELECT 
    ta.id AS allocation_id,
    p.id AS patient_id,
    p.external_id,
    ta.pathway_type,
    ta.intensity_level,
    ta.status,
    ta.allocation_date,
    tp.planned_sessions,
    COUNT(ts.id) AS completed_sessions,
    MAX(a.assessment_date) AS last_assessment_date,
    MAX(a.score) AS last_score
FROM treatment_allocations ta
JOIN patients p ON ta.patient_id = p.id
LEFT JOIN treatment_plans tp ON tp.allocation_id = ta.id
LEFT JOIN treatment_sessions ts ON ts.treatment_plan_id = tp.id
LEFT JOIN assessments a ON a.patient_id = p.id
WHERE ta.status IN ('allocated', 'in_progress')
GROUP BY ta.id, p.id, p.external_id, ta.pathway_type, ta.intensity_level, 
         ta.status, ta.allocation_date, tp.planned_sessions;

-- Current queue status
CREATE VIEW current_queue_status AS
SELECT 
    r.priority_score,
    r.urgency_level,
    r.status,
    COUNT(*) AS patient_count,
    AVG(EXTRACT(EPOCH FROM (NOW() - r.created_at)) / 86400) AS avg_wait_days
FROM referrals r
WHERE r.status IN ('pending', 'triaged')
GROUP BY r.priority_score, r.urgency_level, r.status;

-- ============================================================================
-- SEED DATA FOR TESTING
-- ============================================================================

-- Insert default model version
INSERT INTO model_versions (model_name, version, model_type, status, performance_metrics)
VALUES 
    ('clinical_decision_v1', 'v1.0.0', 'classification', 'active', 
     '{"auc": 0.78, "accuracy": 0.75, "calibration": 0.82}'::jsonb);

-- Insert default policy
INSERT INTO policy_versions (policy_name, version, policy_type, status, policy_parameters)
VALUES 
    ('standard_allocation', 'v1.0.0', 'clinical', 'active',
     '{"pdtx_threshold": 5, "pdtx_uptake_rate": 0.7, "max_wait_days": 55}'::jsonb);
