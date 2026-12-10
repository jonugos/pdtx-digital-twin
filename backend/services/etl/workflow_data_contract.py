"""
Paper-aligned workflow data contract metadata (Q/D/M/T + DT1/DT2/DT3).

This module exposes a canonical reference contract used by frontend and docs
to keep the implementation aligned with the paper:
"Modeling and Implementing Adaptive AI-Driven Digital Twins for
System-Level Patient Workflow Optimization in Healthcare Management".
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


_REQUIRED_FIELDS = [
    {
        "key": "patient_id",
        "label": "Patient identifier",
        "description": "Stable patient key for trajectory linkage across lanes and re-entries.",
        "node_refs": ["E1", "E2", "Q1-Q4", "D1-D8", "T1-T5"],
    },
    {
        "key": "care_setting",
        "label": "Care setting lane",
        "description": "Lane attribution (`primary`, `secondary`, `urgent`) for the physical workflow graph.",
        "node_refs": ["Primary care", "Secondary care", "Urgent care"],
    },
    {
        "key": "arrival_datetime",
        "label": "Arrival timestamp",
        "description": "Arrival signal used by DT1 state estimation and queue demand tracking.",
        "node_refs": ["E1", "E2", "Q1", "Q2", "Q3", "Q4", "DT1"],
    },
    {
        "key": "wait_days",
        "label": "Queue wait duration",
        "description": "Wait duration from queue entry to service start, in days.",
        "node_refs": ["Q1", "Q2", "Q3", "Q4", "D4", "A2"],
    },
    {
        "key": "service_start_datetime",
        "label": "Service start timestamp",
        "description": "Service initiation signal for throughput and DES event ordering checks.",
        "node_refs": ["P1", "P2", "S1", "S2", "U1", "DT2"],
    },
    {
        "key": "service_end_datetime",
        "label": "Service end timestamp",
        "description": "Service completion signal for occupancy, throughput, and disposition logic.",
        "node_refs": ["P2", "S2", "U1", "D2", "D5", "D8", "DT2", "A2"],
    },
    {
        "key": "disposition_after_review",
        "label": "Disposition branch",
        "description": "Disposition branch after review (`continue_care`, `discharge_routine`, `lost_follow_up`).",
        "node_refs": ["D2", "D5", "D8", "T1", "T2", "T3", "T4", "T5"],
    },
    {
        "key": "outcome",
        "label": "Episode outcome",
        "description": "Observed outcome label (`success`, `dropout`, `in_progress`) for A2 learning signal.",
        "node_refs": ["A2", "T1-T5", "DT3"],
    },
]

_OPTIONAL_FIELDS = [
    "pathway",
    "severity",
    "baseline_score",
    "followup_score",
    "score_instrument",
    "referral_to_secondary",
    "accepted_into_pathway",
    "capacity_breach",
    "backlog_management",
    "queue_node",
    "decision_node",
    "terminal_node",
    "dropout_risk",
    "reentry_flag",
    "age_years",
    "sex_at_birth",
    "ethnicity_group",
    "socioeconomic_quintile",
]

_FHIR_OBSERVATION_PROFILE = {
    "profile_id": "fhir_observation_r4",
    "input_standard": "FHIR R4 (Observation + Encounter + Appointment)",
    "description": "Maps FHIR event resources into queue, service, decision, and terminal workflow signals.",
    "field_mappings": [
        {
            "target_field": "patient_id",
            "source_path": "Observation.subject.reference",
            "transform": "extract terminal Patient/{id}",
            "required": True,
        },
        {
            "target_field": "arrival_datetime",
            "source_path": "Appointment.created",
            "transform": "use referral booking/creation instant as queue-entry proxy",
            "required": True,
        },
        {
            "target_field": "service_start_datetime",
            "source_path": "Encounter.period.start",
            "transform": "cast datetime",
            "required": True,
        },
        {
            "target_field": "service_end_datetime",
            "source_path": "Encounter.period.end",
            "transform": "cast datetime",
            "required": True,
        },
        {
            "target_field": "care_setting",
            "source_path": "Encounter.class.code",
            "transform": "map encounter class to primary/secondary/urgent",
            "required": True,
        },
        {
            "target_field": "disposition_after_review",
            "source_path": "Encounter.hospitalization.dischargeDisposition",
            "transform": "map discharge concepts to continue/discharge/lost_follow_up",
            "required": True,
        },
    ],
    "required_inputs": [
        "Observation.subject.reference",
        "Appointment.created",
        "Encounter.period.start",
        "Encounter.period.end",
        "Encounter.class.code",
    ],
    "notes": [
        "Outcome labels may require aggregation across encounters and follow-up events.",
        "Disposition mappings must be localized to implementation-specific value sets.",
    ],
}

_OMOP_VISIT_PROFILE = {
    "profile_id": "omop_visit_occurrence",
    "input_standard": "OMOP CDM (visit_occurrence + visit_detail + observation)",
    "description": "Maps OMOP visit flow signals to queue and decision nodes in the gatekeeping archetype.",
    "field_mappings": [
        {
            "target_field": "patient_id",
            "source_path": "visit_occurrence.person_id",
            "transform": "stringify person_id",
            "required": True,
        },
        {
            "target_field": "arrival_datetime",
            "source_path": "visit_occurrence.visit_start_datetime",
            "transform": "use first timestamp per episode in lane",
            "required": True,
        },
        {
            "target_field": "service_start_datetime",
            "source_path": "visit_detail.visit_detail_start_datetime",
            "transform": "cast datetime",
            "required": True,
        },
        {
            "target_field": "service_end_datetime",
            "source_path": "visit_detail.visit_detail_end_datetime",
            "transform": "cast datetime",
            "required": True,
        },
        {
            "target_field": "care_setting",
            "source_path": "visit_occurrence.visit_concept_id",
            "transform": "map concept sets to primary/secondary/urgent",
            "required": True,
        },
        {
            "target_field": "capacity_breach",
            "source_path": "observation.observation_concept_id",
            "transform": "map concept or threshold rule to D4 breach signal",
            "required": False,
        },
        {
            "target_field": "disposition_after_review",
            "source_path": "visit_occurrence.discharge_to_concept_id",
            "transform": "map discharge concept to continue/discharge/lost_follow_up",
            "required": True,
        },
    ],
    "required_inputs": [
        "visit_occurrence.person_id",
        "visit_occurrence.visit_start_datetime",
        "visit_detail.visit_detail_start_datetime",
        "visit_detail.visit_detail_end_datetime",
    ],
    "notes": [
        "Queue-entry timestamps may require referral-event joins outside visit tables.",
        "Cross-setting handoff semantics should be versioned by deployment context.",
    ],
}

_HL7_ADT_PROFILE = {
    "profile_id": "hl7_adt_events",
    "input_standard": "HL7 v2 ADT stream",
    "description": "Maps ADT messages into minimum viable telemetry for DT1 state estimation.",
    "field_mappings": [
        {
            "target_field": "patient_id",
            "source_path": "PID-3",
            "transform": "stable patient identifier extraction",
            "required": True,
        },
        {
            "target_field": "arrival_datetime",
            "source_path": "PV1-44 / EVN-2",
            "transform": "admission/registration timestamp",
            "required": True,
        },
        {
            "target_field": "care_setting",
            "source_path": "PV1-2/PV1-3",
            "transform": "map patient class/location to primary/secondary/urgent lane",
            "required": True,
        },
        {
            "target_field": "service_start_datetime",
            "source_path": "ADT A01/A04 admit event time",
            "transform": "event-time extraction",
            "required": False,
        },
        {
            "target_field": "service_end_datetime",
            "source_path": "ADT A03 discharge event time",
            "transform": "event-time extraction",
            "required": False,
        },
        {
            "target_field": "disposition_after_review",
            "source_path": "PV1-36",
            "transform": "map disposition code to continue/discharge/lost_follow_up",
            "required": False,
        },
    ],
    "required_inputs": [
        "PID-3",
        "PV1-2",
        "PV1-3",
        "PV1-44 or EVN-2",
    ],
    "notes": [
        "Use this profile to bootstrap minimum telemetry when FHIR is incomplete.",
        "ADT streams often need enrichment for explicit decision-node labels.",
    ],
}

_PHYSICAL_WORKFLOW_BLUEPRINT = {
    "reference_model": "primary_care_led_gatekeeping",
    "description": (
        "Three-lane physical workflow with typed nodes: entry (E), queue (Q), "
        "process/service (P/S/U), decision (D), mitigation (M), terminal (T)."
    ),
    "lanes": [
        {
            "id": "primary_care",
            "label": "Primary care",
            "nodes": [
                {"id": "E1", "type": "entry", "label": "Entry: primary care"},
                {"id": "Q1", "type": "queue", "label": "Access queue"},
                {"id": "P1", "type": "process", "label": "Assessment + initial management"},
                {"id": "D1", "type": "decision", "label": "Manage in primary care?"},
                {"id": "P2", "type": "process", "label": "Care episode"},
                {"id": "D2", "type": "decision", "label": "Disposition after review?"},
                {"id": "P3", "type": "process", "label": "Referral transmitted to secondary care"},
                {"id": "T1", "type": "terminal", "label": "Lost to follow-up"},
                {"id": "T2", "type": "terminal", "label": "Discharged to routine follow-up"},
            ],
        },
        {
            "id": "secondary_care",
            "label": "Secondary care",
            "nodes": [
                {"id": "Q2", "type": "queue", "label": "Access queue"},
                {"id": "S1", "type": "process", "label": "Triage + eligibility"},
                {"id": "D3", "type": "decision", "label": "Accept into pathway?"},
                {"id": "Q3", "type": "queue", "label": "Start queue"},
                {"id": "D4", "type": "decision", "label": "Capacity breach?"},
                {"id": "S2", "type": "process", "label": "Care episode"},
                {"id": "D5", "type": "decision", "label": "Disposition after review?"},
                {"id": "M1", "type": "mitigation", "label": "Backlog management"},
                {"id": "T3", "type": "terminal", "label": "Lost to follow-up"},
                {"id": "T4", "type": "terminal", "label": "Discharged to routine follow-up"},
            ],
        },
        {
            "id": "urgent_care",
            "label": "Urgent care",
            "nodes": [
                {"id": "E2", "type": "entry", "label": "Entry: urgent care"},
                {"id": "Q4", "type": "queue", "label": "Urgent care queue"},
                {"id": "U1", "type": "process", "label": "Urgent episode"},
                {"id": "D8", "type": "decision", "label": "Disposition after urgent care?"},
                {"id": "T5", "type": "terminal", "label": "Discharged to routine follow-up"},
            ],
        },
    ],
    "patient_flow_edges": [
        {"from": "E1", "to": "Q1", "flow_type": "patient"},
        {"from": "Q1", "to": "P1", "flow_type": "patient"},
        {"from": "P1", "to": "D1", "flow_type": "patient"},
        {"from": "D1", "to": "P2", "flow_type": "patient", "condition": "yes_manage_in_primary"},
        {"from": "D1", "to": "P3", "flow_type": "patient", "condition": "no_escalate_to_secondary"},
        {"from": "P2", "to": "D2", "flow_type": "patient"},
        {"from": "D2", "to": "P2", "flow_type": "patient", "condition": "continue_care"},
        {"from": "D2", "to": "T1", "flow_type": "patient", "condition": "lost_to_follow_up"},
        {"from": "D2", "to": "T2", "flow_type": "patient", "condition": "discharge_routine"},
        {"from": "Q2", "to": "S1", "flow_type": "patient"},
        {"from": "S1", "to": "D3", "flow_type": "patient"},
        {"from": "D3", "to": "Q3", "flow_type": "patient", "condition": "accepted"},
        {"from": "D3", "to": "Q2", "flow_type": "patient", "condition": "not_accepted"},
        {"from": "Q3", "to": "D4", "flow_type": "patient"},
        {"from": "D4", "to": "S2", "flow_type": "patient", "condition": "no_breach"},
        {"from": "D4", "to": "M1", "flow_type": "patient", "condition": "breach"},
        {"from": "M1", "to": "Q3", "flow_type": "patient", "condition": "extended_wait"},
        {"from": "S2", "to": "D5", "flow_type": "patient"},
        {"from": "D5", "to": "S2", "flow_type": "patient", "condition": "continue_care"},
        {"from": "D5", "to": "T3", "flow_type": "patient", "condition": "lost_to_follow_up"},
        {"from": "D5", "to": "T4", "flow_type": "patient", "condition": "discharge_routine"},
        {"from": "E2", "to": "Q4", "flow_type": "patient"},
        {"from": "Q4", "to": "U1", "flow_type": "patient"},
        {"from": "U1", "to": "D8", "flow_type": "patient"},
        {"from": "D8", "to": "T5", "flow_type": "patient", "condition": "routine_follow_up"},
    ],
    "information_flow_edges": [
        {"from": "P3", "to": "Q2", "flow_type": "information", "label": "Admin info"},
    ],
    "cross_setting_handoffs": [
        {
            "from": "D8",
            "to": "Q1",
            "label": "Initiate primary care management",
            "flow_type": "patient",
        },
        {
            "from": "D8",
            "to": "Q2",
            "label": "Initiate secondary care management",
            "flow_type": "patient",
        },
    ],
}

_SIMULATED_TWIN_ARCHITECTURE = {
    "modules": [
        {
            "id": "DT1",
            "name": "State estimation",
            "purpose": "Maintains queue, capacity, transition, and attrition state from operational telemetry.",
            "inputs": [
                "arrivals",
                "queue_length",
                "waiting_time",
                "service_start",
                "service_end",
                "capacity_available",
                "routing_decision",
                "discharge_event",
                "loss_to_follow_up_event",
            ],
            "outputs": [
                "estimated_queue_state",
                "estimated_capacity_state",
                "transition_rate_estimates",
                "attrition_state",
            ],
        },
        {
            "id": "DT2",
            "name": "Simulation model (DES)",
            "purpose": "Virtual replica of queue and routing dynamics for counterfactual evaluation.",
            "inputs": [
                "estimated_queue_state",
                "estimated_capacity_state",
                "routing_policy",
                "capacity_policy",
            ],
            "outputs": [
                "counterfactual_waiting_time",
                "counterfactual_throughput",
                "counterfactual_dropout",
                "capacity_breach_risk",
            ],
        },
        {
            "id": "DT3",
            "name": "Adaptive AI optimiser",
            "purpose": "Learns constrained routing/resource actions and updates policy from observed outcomes.",
            "inputs": [
                "counterfactual_waiting_time",
                "counterfactual_throughput",
                "counterfactual_dropout",
                "observed_outcomes",
                "safety_constraints",
            ],
            "outputs": [
                "recommended_actions",
                "policy_update",
                "deployment_mode",
            ],
        },
    ],
    "operational_decisions": {
        "A1": {
            "id": "A1",
            "label": "Recommended actions",
            "actions": [
                "Routing adjustments at D1, D2, D3",
                "Backlog/overload triggers at D4 and M1",
                "Follow-up intensity actions to reduce attrition",
            ],
        },
        "A2": {
            "id": "A2",
            "label": "Observed outcomes",
            "outcomes": [
                "waiting_times",
                "throughput",
                "dropout",
            ],
        },
    },
    "learning_loop": [
        "Operational telemetry -> DT1 state estimation",
        "DT1 state -> DT2 counterfactual simulation",
        "DT2 outputs -> DT3 constrained optimisation",
        "DT3 recommendations -> A1 operational actions",
        "A1 actions -> A2 observed outcomes",
        "A2 outcomes -> DT3 policy update",
    ],
}

_MINIMUM_TELEMETRY_SIGNALS = [
    {
        "key": "arrivals",
        "label": "Arrivals",
        "required": True,
        "description": "New patient arrivals at entry/access nodes (E/Q).",
        "example_nodes": ["E1", "E2", "Q1", "Q2", "Q4"],
    },
    {
        "key": "queue_length",
        "label": "Queue length",
        "required": True,
        "description": "Current waiting queue size by queue node and lane.",
        "example_nodes": ["Q1", "Q2", "Q3", "Q4"],
    },
    {
        "key": "waiting_time",
        "label": "Waiting time",
        "required": True,
        "description": "Observed waiting time to service start.",
        "example_nodes": ["Q1", "Q2", "Q3", "Q4", "D4"],
    },
    {
        "key": "service_start",
        "label": "Service start event",
        "required": True,
        "description": "Start of care episodes and triage services.",
        "example_nodes": ["P1", "P2", "S1", "S2", "U1"],
    },
    {
        "key": "service_end",
        "label": "Service end event",
        "required": True,
        "description": "Completion event for episodes/services.",
        "example_nodes": ["P2", "S2", "U1"],
    },
    {
        "key": "capacity_available",
        "label": "Capacity availability",
        "required": True,
        "description": "Available workforce/resource capacity by service node.",
        "example_nodes": ["P1", "P2", "S1", "S2", "U1", "D4"],
    },
    {
        "key": "routing_decision",
        "label": "Routing decisions",
        "required": True,
        "description": "Observed transitions at decision points D1-D5 and D8.",
        "example_nodes": ["D1", "D2", "D3", "D4", "D5", "D8"],
    },
    {
        "key": "discharge_event",
        "label": "Discharge events",
        "required": True,
        "description": "Routine discharge outcomes and destination.",
        "example_nodes": ["T2", "T4", "T5"],
    },
    {
        "key": "loss_to_follow_up_event",
        "label": "Loss-to-follow-up events",
        "required": True,
        "description": "Terminal attrition outcomes for operational risk monitoring.",
        "example_nodes": ["T1", "T3"],
    },
    {
        "key": "backlog_activation",
        "label": "Backlog mitigation activation",
        "required": False,
        "description": "Activation/deactivation events for backlog management policy M1.",
        "example_nodes": ["M1", "D4"],
    },
]

_SAFETY_CONSTRAINTS = [
    {
        "id": "hard_wait_limit",
        "label": "Maximum wait guardrail",
        "type": "hard",
        "description": "Policy recommendations cannot violate configured maximum wait limits.",
        "examples": [
            "p90_wait_days <= routine_target_days",
            "urgent_wait_days <= urgent_target_days",
        ],
    },
    {
        "id": "acuity_routing_floor",
        "label": "Acuity-aware routing floor",
        "type": "hard",
        "description": "High-acuity cases cannot be routed to low-intensity pathways solely for throughput gains.",
        "examples": [
            "if severity == severe then escalation_probability >= configured_floor",
        ],
    },
    {
        "id": "bounded_policy_shift",
        "label": "Bounded daily policy shift",
        "type": "hard",
        "description": "Large abrupt changes in routing policy are blocked to reduce destabilization risk.",
        "examples": [
            "abs(route_share_delta) <= max_daily_shift_pct",
        ],
    },
    {
        "id": "equity_delta_guardrail",
        "label": "Subgroup disparity guardrail",
        "type": "hard",
        "description": "Recommendations are blocked if subgroup wait/dropout deltas exceed configured bounds.",
        "examples": [
            "max_subgroup_wait_delta_days <= fairness_delta_cap_days",
            "max_subgroup_dropout_delta_pct <= fairness_delta_cap_pct",
        ],
    },
    {
        "id": "human_signoff_required",
        "label": "Human-in-the-loop sign-off",
        "type": "governance",
        "description": "Recommendations remain in shadow/review mode until explicit operational sign-off.",
        "examples": [
            "deployability in {review, blocked} => no active actuation",
        ],
    },
]

_OBJECTIVE_METRICS = [
    {
        "key": "mean_wait_days",
        "label": "Mean waiting time",
        "direction": "minimize",
        "description": "Average waiting time across pathway episodes.",
    },
    {
        "key": "p90_wait_days",
        "label": "90th percentile waiting time",
        "direction": "minimize",
        "description": "Tail-risk wait metric used as primary service-level guardrail.",
    },
    {
        "key": "throughput_per_period",
        "label": "Throughput",
        "direction": "maximize",
        "description": "Completed episodes per period.",
    },
    {
        "key": "dropout_rate",
        "label": "Dropout / loss-to-follow-up rate",
        "direction": "minimize",
        "description": "Operational attrition outcome rate across lanes.",
    },
    {
        "key": "capacity_breach_rate",
        "label": "Capacity breach rate",
        "direction": "minimize",
        "description": "Rate of D4 breach events and M1 overload activations.",
    },
    {
        "key": "utilization_pct",
        "label": "Capacity utilization",
        "direction": "target_range",
        "description": "Utilization should remain high but below destabilizing levels.",
    },
]

_VALIDATION_FRAMEWORK = [
    {
        "id": "conceptual_validity",
        "label": "Conceptual validity",
        "description": "Domain stakeholders verify node/edge mapping and control levers.",
    },
    {
        "id": "des_verification",
        "label": "DES verification",
        "description": "Unit tests for event ordering, queue discipline, resource conservation, and edge logic.",
    },
    {
        "id": "historical_calibration",
        "label": "Historical calibration",
        "description": "Calibrate wait, queue, throughput, and dropout distributions against historical telemetry.",
    },
    {
        "id": "stress_and_sensitivity",
        "label": "Stress and sensitivity testing",
        "description": "Evaluate recommendation robustness under demand and capacity perturbations.",
    },
    {
        "id": "shadow_mode",
        "label": "Shadow-mode deployment",
        "description": "Run twin in parallel before live action to detect drift and mis-specification.",
    },
    {
        "id": "decision_impact_evaluation",
        "label": "Decision-impact evaluation",
        "description": "Measure whether decisions change actions and improve outcomes without harmful side effects.",
    },
]

_MATHEMATICAL_FORM = {
    "state_vector": "G_t = [Q_t, C_t, lambda_t]",
    "patient_state": "x_i(t) = (v_i(t), t_i_arrival, w_i(t), a_i(t))",
    "queue_demand": "d_k(t) = b_k(t) + n_k(t)",
    "control_variable": "Routing matrix R_t over decision nodes D1-D5/D8, subject to hard safety constraints.",
    "note": (
        "This contract stores decision-relevant abstractions used by implementation modules; "
        "exact estimator/optimizer internals remain deployment-specific."
    ),
}


def build_workflow_data_contract() -> dict[str, Any]:
    """Return the paper-aligned workflow/digital-twin contract payload."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "contract_version": "workflow_qdmt_v2_paper_aligned",
        "paper_alignment": {
            "title": (
                "Modeling and Implementing Adaptive AI-Driven Digital Twins "
                "for System-Level Patient Workflow Optimization in Healthcare Management"
            ),
            "scope": "System-level, disease-agnostic, primary-care-led referral archetype",
            "core_entities": ["E", "Q", "P", "S", "U", "D", "M", "T", "DT1", "DT2", "DT3", "A1", "A2"],
        },
        "required_fields": _REQUIRED_FIELDS,
        "optional_fields": _OPTIONAL_FIELDS,
        "mapping_profiles": [
            _FHIR_OBSERVATION_PROFILE,
            _OMOP_VISIT_PROFILE,
            _HL7_ADT_PROFILE,
        ],
        "physical_workflow_blueprint": _PHYSICAL_WORKFLOW_BLUEPRINT,
        "simulated_twin_architecture": _SIMULATED_TWIN_ARCHITECTURE,
        "minimum_telemetry_signals": _MINIMUM_TELEMETRY_SIGNALS,
        "safety_constraints": _SAFETY_CONSTRAINTS,
        "objective_metrics": _OBJECTIVE_METRICS,
        "validation_framework": _VALIDATION_FRAMEWORK,
        "mathematical_form": _MATHEMATICAL_FORM,
        "notes": [
            "Profiles are mapping contracts, not ingestion jobs by themselves.",
            "Implementation should keep workflow mechanics separate from policy and governance layers.",
            "Equity-aware monitoring should be stratified by deployment-relevant subgroups where lawful and feasible.",
        ],
    }

