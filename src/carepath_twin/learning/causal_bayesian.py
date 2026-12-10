"""Doubly-Robust Contextual Bayesian Learning for Debiased Individualized Treatment Effects.

Solves two critical defects in legacy v2:
1. Confounding by Indication (Simpson's Paradox): Human clinician overrides disproportionately
   shift unstable/high-acuity patients into Step-3 CBT. Naive outcome averaging underestimates
   CBT efficacy and overestimates PDTx efficacy. We combine cross-fitted nuisance models +
   propensity scores into Doubly-Robust pseudo-outcomes (Dudik et al. 2014; Kennedy 2023) feeding
   conjugate Bayesian linear posteriors with Contextual Thompson Sampling.
2. Feature-Level Heterogeneity: Learns patient-specific CATEs over PHQ-9, GAD-7, IMD deprivation,
   age, LTC, complex diagnosis, and digital literacy instead of flat population averages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from carepath_twin.domain.models import (
    DiagnosisGroup,
    EpisodeOutcomeRecord,
    PatientContext,
    TreatmentArm,
)

FEATURE_NAMES: List[str] = [
    "intercept",
    "phq9_z",
    "phq9_high_hinge",
    "gad7_z",
    "deprivation_z",
    "age_z",
    "has_ltc",
    "complex_dx",
    "digital_lit_z",
    "deprived_low_dig_interaction",
]
FEATURE_DIM = len(FEATURE_NAMES)
TARGET_NAMES = ("recovery", "dropout", "step_up", "qaly")


@lru_cache(maxsize=2048)
def _phi_from_scalars(
    phq9: float,
    gad7: float,
    imd: float,
    age: float,
    has_ltc: float,
    dx_val: str,
    dig_lit: float,
) -> np.ndarray:
    phq9_z = (phq9 - 15.2) / 4.2
    phq9_hinge = max(0.0, phq9 - 15.0) / 5.0
    gad7_z = (gad7 - 13.6) / 3.8
    dep_z = (5.5 - imd) / 3.0
    age_z = (age - 38.5) / 14.0
    complex_dx = 1.0 if dx_val in {DiagnosisGroup.PTSD.value, DiagnosisGroup.OCD.value} else 0.0
    dig_z = (dig_lit - 0.52) / 0.22
    dep_low_dig = max(0.0, 6.0 - imd) / 5.0 * max(0.0, 0.55 - dig_lit) * 2.0

    arr = np.array(
        [
            1.0,
            phq9_z,
            phq9_hinge,
            gad7_z,
            dep_z,
            age_z,
            has_ltc,
            complex_dx,
            dig_z,
            dep_low_dig,
        ],
        dtype=float,
    )
    arr.setflags(write=False)
    return arr


def extract_patient_features(patient: PatientContext | EpisodeOutcomeRecord) -> np.ndarray:
    """Deterministic clinical & socioeconomic basis phi(X_i) in R^10."""
    if isinstance(patient, PatientContext):
        return _phi_from_scalars(
            float(patient.phq9_baseline),
            float(patient.gad7_baseline),
            float(patient.imd_decile),
            float(patient.age),
            1.0 if patient.has_ltc else 0.0,
            patient.diagnosis.value,
            float(patient.digital_literacy),
        )
    return _phi_from_scalars(
        float(patient.phq9_baseline),
        float(patient.gad7_baseline),
        float(patient.imd_decile),
        float(patient.age),
        1.0 if patient.has_ltc else 0.0,
        str(patient.diagnosis),
        float(patient.digital_literacy),
    )


def _initial_evidence_priors() -> Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]:
    """Evidence-grounded prior N(theta_0, Sigma_0) across (arm, target)."""
    priors: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}

    def _make_prior(
        intercept: float,
        phq_z: float = 0.0,
        hinge: float = 0.0,
        dep_z: float = -0.05,
        ltc: float = -0.04,
        complex_dx: float = -0.05,
        dig_z: float = 0.0,
        dep_dig: float = 0.0,
        prior_std: float = 0.24,
    ) -> Tuple[np.ndarray, np.ndarray]:
        mu = np.array(
            [intercept, phq_z, hinge, -0.02, dep_z, 0.01, ltc, complex_dx, dig_z, dep_dig],
            dtype=float,
        )
        cov = np.diag([prior_std ** 2] * FEATURE_DIM)
        cov[0, 0] = (prior_std * 0.85) ** 2
        return mu, cov

    # Recovery priors (Karyotaki 2021 + Perret & Torous 2023 + NHS Talking Therapies)
    priors[(TreatmentArm.PDTX_GUIDED.value, "recovery")] = _make_prior(
        0.34, phq_z=-0.04, hinge=-0.10, dep_z=-0.06, ltc=-0.05, complex_dx=-0.14, dig_z=0.10, dep_dig=-0.16
    )
    priors[(TreatmentArm.PDTX_NAVIGATOR.value, "recovery")] = _make_prior(
        0.39, phq_z=-0.03, hinge=-0.07, dep_z=-0.03, ltc=-0.04, complex_dx=-0.10, dig_z=0.04, dep_dig=-0.05
    )
    priors[(TreatmentArm.STEP2_PWP.value, "recovery")] = _make_prior(
        0.36, phq_z=-0.04, hinge=-0.07, dep_z=-0.05, ltc=-0.04, complex_dx=-0.10, dig_z=0.01, dep_dig=-0.02
    )
    priors[(TreatmentArm.STEP3_CBT.value, "recovery")] = _make_prior(
        0.44, phq_z=0.02, hinge=0.04, dep_z=-0.04, ltc=0.02, complex_dx=0.05, dig_z=0.0, dep_dig=0.0
    )

    # Dropout priors
    priors[(TreatmentArm.PDTX_GUIDED.value, "dropout")] = _make_prior(
        0.32, phq_z=0.03, hinge=0.05, dep_z=0.06, ltc=0.02, complex_dx=0.05, dig_z=-0.10, dep_dig=0.18
    )
    priors[(TreatmentArm.PDTX_NAVIGATOR.value, "dropout")] = _make_prior(
        0.22, phq_z=0.02, hinge=0.03, dep_z=0.03, ltc=0.01, complex_dx=0.04, dig_z=-0.03, dep_dig=0.05
    )
    priors[(TreatmentArm.STEP2_PWP.value, "dropout")] = _make_prior(
        0.25, phq_z=0.02, hinge=0.03, dep_z=0.04, ltc=0.02, complex_dx=0.03, dig_z=0.0, dep_dig=0.02
    )
    priors[(TreatmentArm.STEP3_CBT.value, "dropout")] = _make_prior(
        0.19, phq_z=0.01, hinge=0.01, dep_z=0.03, ltc=0.01, complex_dx=0.01, dig_z=0.0, dep_dig=0.0
    )

    # Step-up priors
    priors[(TreatmentArm.PDTX_GUIDED.value, "step_up")] = _make_prior(
        0.24, phq_z=0.06, hinge=0.10, dep_z=0.03, ltc=0.05, complex_dx=0.14, dig_z=-0.05, dep_dig=0.06
    )
    priors[(TreatmentArm.PDTX_NAVIGATOR.value, "step_up")] = _make_prior(
        0.22, phq_z=0.05, hinge=0.09, dep_z=0.02, ltc=0.04, complex_dx=0.12, dig_z=-0.02, dep_dig=0.02
    )
    priors[(TreatmentArm.STEP2_PWP.value, "step_up")] = _make_prior(
        0.22, phq_z=0.05, hinge=0.09, dep_z=0.02, ltc=0.04, complex_dx=0.12, dig_z=0.0, dep_dig=0.0
    )
    priors[(TreatmentArm.STEP3_CBT.value, "step_up")] = _make_prior(
        0.0, phq_z=0.0, hinge=0.0, dep_z=0.0, ltc=0.0, complex_dx=0.0, dig_z=0.0, dep_dig=0.0, prior_std=0.01
    )

    # Expected QALY priors (Furukawa 2021)
    priors[(TreatmentArm.PDTX_GUIDED.value, "qaly")] = _make_prior(
        0.11, phq_z=0.01, hinge=-0.025, dep_z=-0.015, ltc=-0.015, complex_dx=-0.035, dig_z=0.025, dep_dig=-0.045, prior_std=0.08
    )
    priors[(TreatmentArm.PDTX_NAVIGATOR.value, "qaly")] = _make_prior(
        0.13, phq_z=0.015, hinge=-0.015, dep_z=-0.008, ltc=-0.010, complex_dx=-0.025, dig_z=0.010, dep_dig=-0.012, prior_std=0.08
    )
    priors[(TreatmentArm.STEP2_PWP.value, "qaly")] = _make_prior(
        0.12, phq_z=0.01, hinge=-0.018, dep_z=-0.012, ltc=-0.012, complex_dx=-0.025, dig_z=0.002, dep_dig=-0.005, prior_std=0.08
    )
    priors[(TreatmentArm.STEP3_CBT.value, "qaly")] = _make_prior(
        0.145, phq_z=0.02, hinge=0.022, dep_z=-0.010, ltc=0.006, complex_dx=0.022, dig_z=0.0, dep_dig=0.0, prior_std=0.08
    )
    return priors


def _episode_target_value(ep: EpisodeOutcomeRecord, target: str) -> float:
    if target == "recovery":
        return 1.0 if ep.reliable_recovery else 0.0
    if target == "dropout":
        return 1.0 if (ep.dropped_out or ep.reneged_before_tx) else 0.0
    if target == "step_up":
        return 1.0 if ep.stepped_up else 0.0
    return float(ep.qaly_gained)


@dataclass
class PosteriorPrediction:
    mean: float
    std: float
    ci95: List[float]


class CausalBayesianLearner:
    """Hierarchical Doubly-Robust Bayesian Linear Learner with Thompson Sampling & Covariance Tempering."""

    def __init__(self, obs_noise_var: Optional[Dict[str, float]] = None, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.obs_noise_var = obs_noise_var or {
            "recovery": 0.22,
            "dropout": 0.22,
            "step_up": 0.20,
            "qaly": 0.018,
        }
        self._priors = _initial_evidence_priors()
        self.theta_mean: Dict[Tuple[str, str], np.ndarray] = {}
        self.theta_cov: Dict[Tuple[str, str], np.ndarray] = {}
        self.theta_prec: Dict[Tuple[str, str], np.ndarray] = {}
        self.precision_rhs: Dict[Tuple[str, str], np.ndarray] = {}
        self.sample_counts: Dict[str, int] = {a.value: 0 for a in TreatmentArm}
        self.reset_to_priors()

    def reset_to_priors(self) -> None:
        for key, (mu0, cov0) in self._priors.items():
            prec0 = np.linalg.inv(cov0)
            self.theta_mean[key] = mu0.copy()
            self.theta_cov[key] = cov0.copy()
            self.theta_prec[key] = prec0
            self.precision_rhs[key] = prec0 @ mu0
        self.sample_counts = {a.value: 0 for a in TreatmentArm}

    def temper_covariance(self, gamma: float) -> None:
        """Apply BOCPD power-prior tempering (0 < gamma <= 1) when structural drift occurs.

        Pulls posterior precision partway back toward informative prior while preserving recent fit.
        """
        g = float(np.clip(gamma, 0.35, 1.0))
        if g >= 0.999:
            return
        for key, (mu0, cov0) in self._priors.items():
            prec0 = np.linalg.inv(cov0)
            curr_prec = self.theta_prec[key]
            curr_mean = self.theta_mean[key]
            # Temper accumulated precision above prior precision
            excess_prec = np.maximum(0.0, curr_prec - prec0)
            new_prec = prec0 + g * excess_prec
            new_cov = np.linalg.inv(new_prec + 1e-6 * np.eye(FEATURE_DIM))
            self.theta_prec[key] = new_prec
            self.theta_cov[key] = new_cov
            self.precision_rhs[key] = new_prec @ curr_mean
            self.theta_mean[key] = new_cov @ self.precision_rhs[key]

    def update_online(self, episode: EpisodeOutcomeRecord, use_dr: bool = True) -> None:
        """Single-step online Bayesian update using rank-1 Sherman-Morrison covariance updates."""
        phi = extract_patient_features(episode)
        assigned_arm = episode.assigned_arm
        self.sample_counts[assigned_arm] = self.sample_counts.get(assigned_arm, 0) + 1

        # Propensity for assigned arm (stabilized clipping to bound IPW variance under exploration)
        e_assigned = float(np.clip(episode.propensity_assigned, 0.14, 0.96))
        ipw_variance_inflation = 1.0 + 0.25 * max(0.0, (1.0 / e_assigned) - 2.0)

        for target in TARGET_NAMES:
            y_obs = _episode_target_value(episode, target)
            noise_var = self.obs_noise_var[target] * ipw_variance_inflation

            if not use_dr:
                # Update only assigned arm directly with raw outcome (no confounding adjustment)
                key = (assigned_arm, target)
                cov = self.theta_cov[key]
                mu = self.theta_mean[key]
                cov_phi = cov @ phi
                denom = noise_var + float(phi @ cov_phi)
                gain = cov_phi / denom
                err = y_obs - float(phi @ mu)
                self.theta_mean[key] = mu + gain * err
                self.theta_cov[key] = cov - np.outer(gain, cov_phi)
                self.theta_prec[key] = self.theta_prec[key] + np.outer(phi, phi) / noise_var
                self.precision_rhs[key] = self.precision_rhs[key] + (phi * y_obs) / noise_var
                continue

            # Doubly-robust pseudo-outcome update across ALL arms (Dudik et al. 2014 / Kennedy 2023)
            for arm in TreatmentArm:
                key = (arm.value, target)
                mu = self.theta_mean[key]
                cov = self.theta_cov[key]
                mu_hat = float(phi @ mu)
                if target in {"recovery", "dropout", "step_up"}:
                    mu_hat = float(np.clip(mu_hat, 0.0, 1.0))
                if arm.value == assigned_arm:
                    pseudo = mu_hat + (y_obs - mu_hat) / e_assigned
                    if target in {"recovery", "dropout", "step_up"}:
                        pseudo = float(np.clip(pseudo, -0.25, 1.25))
                    else:
                        pseudo = float(np.clip(pseudo, -0.25, 0.55))
                    weight = 0.72
                else:
                    pseudo = mu_hat
                    weight = 0.05

                eff_noise = noise_var / weight
                cov_phi = cov @ phi
                denom = eff_noise + float(phi @ cov_phi)
                gain = cov_phi / denom
                err = pseudo - float(phi @ mu)
                self.theta_mean[key] = mu + gain * err
                self.theta_cov[key] = cov - np.outer(gain, cov_phi)
                self.theta_prec[key] = self.theta_prec[key] + (weight / noise_var) * np.outer(phi, phi)
                self.precision_rhs[key] = self.precision_rhs[key] + (weight / noise_var) * phi * pseudo

    def fit_crossfitted_doubly_robust(
        self,
        train_episodes: Sequence[EpisodeOutcomeRecord],
        n_folds: int = 2,
    ) -> Dict[str, Any]:
        """Fit cross-fitted nuisance outcome + propensity models on training episodes ONLY (no leakage),
        then compute Doubly-Robust posteriors for every arm and target."""
        self.reset_to_priors()
        n = len(train_episodes)
        if n < 20:
            for ep in train_episodes:
                self.update_online(ep, use_dr=True)
            return {"n_train": n, "cross_fitted": False}

        X = np.vstack([extract_patient_features(ep) for ep in train_episodes])
        arms_str = np.array([ep.assigned_arm for ep in train_episodes])
        arm_list = [a.value for a in TreatmentArm]

        # 2-fold sample splitting for cross-fitted DR nuisance estimation (Kennedy 2023)
        indices = np.arange(n)
        fold_ids = indices % max(2, n_folds)

        # Out-of-fold propensity estimates P(A = a | X) using multinomial logistic regression
        oof_propensities = np.full((n, len(arm_list)), 0.25, dtype=float)
        # Out-of-fold outcome nuisances mu_hat(X, a)
        oof_mu: Dict[str, np.ndarray] = {t: np.zeros((n, len(arm_list)), dtype=float) for t in TARGET_NAMES}

        for f in range(max(2, n_folds)):
            val_mask = fold_ids == f
            tr_mask = ~val_mask
            if tr_mask.sum() < 15 or val_mask.sum() == 0:
                continue

            # Fit propensity model strictly on tr_mask
            present_classes = sorted(set(arms_str[tr_mask]))
            if len(present_classes) >= 2:
                prop_clf = LogisticRegression(max_iter=400, C=1.5)
                prop_clf.fit(X[tr_mask][:, 1:], arms_str[tr_mask])
                probs = prop_clf.predict_proba(X[val_mask][:, 1:])
                for c_idx, cls_name in enumerate(prop_clf.classes_):
                    if cls_name in arm_list:
                        oof_propensities[val_mask, arm_list.index(cls_name)] = probs[:, c_idx]
            oof_propensities[val_mask] = np.clip(oof_propensities[val_mask], 0.06, 0.94)
            oof_propensities[val_mask] /= oof_propensities[val_mask].sum(axis=1, keepdims=True)

            # Fit per-arm Ridge outcome models strictly on tr_mask
            for target in TARGET_NAMES:
                y_all = np.array([_episode_target_value(ep, target) for ep in train_episodes], dtype=float)
                for a_idx, arm_name in enumerate(arm_list):
                    arm_tr_mask = tr_mask & (arms_str == arm_name)
                    if arm_tr_mask.sum() >= 10:
                        reg = Ridge(alpha=6.0, fit_intercept=False)
                        reg.fit(X[arm_tr_mask], y_all[arm_tr_mask])
                        preds = reg.predict(X[val_mask])
                    else:
                        preds = X[val_mask] @ self._priors[(arm_name, target)][0]
                    if target in {"recovery", "dropout", "step_up"}:
                        preds = np.clip(preds, 0.01, 0.99)
                    oof_mu[target][val_mask, a_idx] = preds

        # Construct DR pseudo-outcomes and compute exact Bayesian Ridge posterior per (arm, target)
        for a_idx, arm_name in enumerate(arm_list):
            self.sample_counts[arm_name] = int(np.sum(arms_str == arm_name))
            ind_a = (arms_str == arm_name).astype(float)
            e_a = np.clip(oof_propensities[:, a_idx], 0.08, 0.95)

            for target in TARGET_NAMES:
                y_obs = np.array([_episode_target_value(ep, target) for ep in train_episodes], dtype=float)
                mu_a = oof_mu[target][:, a_idx]
                gamma_dr = mu_a + (ind_a / e_a) * (y_obs - mu_a)
                if target in {"recovery", "dropout", "step_up"}:
                    gamma_dr = np.clip(gamma_dr, -0.35, 1.35)
                else:
                    gamma_dr = np.clip(gamma_dr, -0.25, 0.55)

                key = (arm_name, target)
                mu0, cov0 = self._priors[key]
                prec0 = np.linalg.inv(cov0)
                noise_var = self.obs_noise_var[target]

                # Bayesian posterior over all N DR pseudo-outcomes (downweighted slightly for pseudo-outcome variance)
                eff_scale = 0.55 / noise_var
                prec_new = prec0 + eff_scale * (X.T @ X)
                rhs_new = (prec0 @ mu0) + eff_scale * (X.T @ gamma_dr)
                cov_new = np.linalg.inv(prec_new + 1e-6 * np.eye(FEATURE_DIM))
                self.theta_prec[key] = prec_new
                self.precision_rhs[key] = rhs_new
                self.theta_cov[key] = cov_new
                self.theta_mean[key] = cov_new @ rhs_new

        return {"n_train": n, "cross_fitted": True, "sample_counts": dict(self.sample_counts)}

    def predict(
        self,
        patient: PatientContext | EpisodeOutcomeRecord,
        arm: TreatmentArm | str,
        target: str = "recovery",
    ) -> PosteriorPrediction:
        """Predict posterior mean, std, and 95% credible interval for patient & arm."""
        arm_val = arm.value if isinstance(arm, TreatmentArm) else str(arm)
        phi = extract_patient_features(patient)
        key = (arm_val, target)
        mu = self.theta_mean[key]
        cov = self.theta_cov[key]
        raw_mean = float(phi @ mu)
        var = float(max(1e-7, phi @ cov @ phi))
        std = math.sqrt(var)
        if target in {"recovery", "dropout", "step_up"}:
            mean_val = 0.01 if raw_mean < 0.01 else (0.99 if raw_mean > 0.99 else raw_mean)
            lo = max(0.0, mean_val - 1.96 * std)
            hi = min(1.0, mean_val + 1.96 * std)
        else:
            mean_val = -0.15 if raw_mean < -0.15 else (0.45 if raw_mean > 0.45 else raw_mean)
            lo = mean_val - 1.96 * std
            hi = mean_val + 1.96 * std
        return PosteriorPrediction(mean=mean_val, std=std, ci95=[lo, hi])

    def predict_mean(
        self,
        patient: PatientContext | EpisodeOutcomeRecord,
        arm: TreatmentArm | str,
        target: str = "recovery",
    ) -> float:
        """Fast mean-only posterior prediction skipping variance quadratic form."""
        arm_val = arm.value if isinstance(arm, TreatmentArm) else str(arm)
        phi = extract_patient_features(patient)
        raw_mean = float(phi @ self.theta_mean[(arm_val, target)])
        if target in {"recovery", "dropout", "step_up"}:
            return 0.01 if raw_mean < 0.01 else (0.99 if raw_mean > 0.99 else raw_mean)
        return -0.15 if raw_mean < -0.15 else (0.45 if raw_mean > 0.45 else raw_mean)

    def thompson_sample_arm_outcomes(
        self,
        patient: PatientContext,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Draw exact contextual Thompson sample phi^T theta_tilde ~ N(phi^T mu, phi^T Sigma phi)."""
        r = rng or self.rng
        phi = extract_patient_features(patient)
        out: Dict[str, Dict[str, float]] = {}
        theta_mean = self.theta_mean
        theta_cov = self.theta_cov
        normal = r.normal
        sqrt = math.sqrt
        for arm in TreatmentArm:
            arm_v = arm.value
            arm_vals: Dict[str, float] = {}
            for target in TARGET_NAMES:
                key = (arm_v, target)
                mu_proj = float(phi @ theta_mean[key])
                var_proj = float(phi @ theta_cov[key] @ phi)
                if var_proj < 1e-7:
                    var_proj = 1e-7
                val = float(normal(mu_proj, sqrt(var_proj)))
                if target in {"recovery", "dropout", "step_up"}:
                    val = 0.01 if val < 0.01 else (0.99 if val > 0.99 else val)
                else:
                    val = -0.10 if val < -0.10 else (0.40 if val > 0.40 else val)
                arm_vals[target] = val
            out[arm_v] = arm_vals
        return out


class NaiveOutcomeModel:
    """Naive unadjusted outcome estimator (ignores propensity scores & override confounding).

    Maintained explicitly as an analytical comparator to quantify confounding bias reduction.
    """

    def __init__(self):
        self.arm_rates: Dict[str, Dict[str, float]] = {
            a.value: {"recovery": 0.40, "dropout": 0.28, "step_up": 0.22, "qaly": 0.12}
            for a in TreatmentArm
        }
        self.arm_counts: Dict[str, int] = {a.value: 0 for a in TreatmentArm}

    def fit(self, train_episodes: Sequence[EpisodeOutcomeRecord]) -> None:
        for arm in TreatmentArm:
            grp = [ep for ep in train_episodes if ep.assigned_arm == arm.value]
            self.arm_counts[arm.value] = len(grp)
            if not grp:
                continue
            self.arm_rates[arm.value] = {
                "recovery": float(np.mean([1.0 if ep.reliable_recovery else 0.0 for ep in grp])),
                "dropout": float(np.mean([1.0 if (ep.dropped_out or ep.reneged_before_tx) else 0.0 for ep in grp])),
                "step_up": float(np.mean([1.0 if ep.stepped_up else 0.0 for ep in grp])),
                "qaly": float(np.mean([ep.qaly_gained for ep in grp])),
            }

    def predict(self, arm: str, target: str = "recovery") -> float:
        return float(self.arm_rates.get(arm, {}).get(target, 0.35))


@dataclass
class CausalComparisonReport:
    naive_cate_rmse: float
    dr_cate_rmse: float
    rmse_reduction_pct: float
    override_rate_train: float
    arm_comparison: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
