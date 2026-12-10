"""
CarePath Twin v3: Congestion- & Equity-Aware Causal Contextual Digital Twin (CE-C3T).
Unified mathematical core for healthcare pathway simulation, data assimilation,
causal Bayesian learning, conformal safety shields, primal-dual routing control,
multi-objective Bayesian optimization, and anytime-valid counterfactual governance.
"""

from carepath_twin.evidence.registry import EVIDENCE_REGISTRY, EvidenceRecord, get_evidence_registry

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "EVIDENCE_REGISTRY",
    "EvidenceRecord",
    "get_evidence_registry",
]
