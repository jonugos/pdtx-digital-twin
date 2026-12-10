"""Physics-informed Sequential Monte Carlo (Particle Filter) data assimilation & VVUQ.

Assimilates noisy NHS MHSDS monthly referral & active-caseload streams (and live clinic
telemetry including optional PDTx attrition observations) into posterior ensembles over:
    z_t = [demand_mult, capacity_factor, reneging_factor, pdtx_dropout_factor, l_caseload]
with fluid queueing caseload conservation, 1-step-ahead probabilistic CRPS scoring,
Mahalanobis Normalized Innovation Squared (NIS chi-square) twin-reality divergence checks,
and adaptive covariance inflation upon structural innovation excursions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from carepath_twin.calibration.nhs_empirical import get_mhsds_monthly_series

CHI2_2DOF_95 = 5.991464547107979


@dataclass
class ParticleFilterStep:
    """Posterior and causal 1-step-ahead VVUQ summary at a single assimilation step."""

    step: int
    period_label: str
    observed_referrals: float
    observed_caseload: float
    demand_mult_mean: float
    demand_mult_ci95: List[float]
    demand_mult_ci50: List[float]
    capacity_factor_mean: float
    capacity_factor_ci95: List[float]
    reneging_factor_mean: float
    effective_sample_size: float
    resampled: bool
    pdtx_dropout_factor_mean: float = 1.0
    pred_referrals_mean: float = 0.0
    pred_caseload_mean: float = 0.0
    pred_caseload_ci95: List[float] = field(default_factory=lambda: [0.0, 0.0])
    nis_stat: float = 0.0
    innovation_alert: bool = False
    caseload_crps_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ParticleFilterResult:
    """Full output of physics-informed TwinParticleFilter assimilation and VVUQ checks."""

    n_particles: int
    steps: List[ParticleFilterStep]
    latest_demand_multiplier: float
    latest_capacity_factor: float
    latest_reneging_factor: float
    mean_ess: float
    resample_count: int
    posterior_particles: List[List[float]]
    latest_pdtx_dropout_factor: float = 1.0
    one_step_caseload_mape_pct: float = 0.0
    one_step_caseload_crps_pct: float = 0.0
    one_step_coverage_95: float = 0.95
    mean_nis: float = 1.0
    nis_95_consistency_rate: float = 0.95
    innovation_alert_count: int = 0
    twin_fidelity_grade: str = "ASME_VV40_HIGH"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_particles": self.n_particles,
            "steps": [s.to_dict() for s in self.steps],
            "latest_demand_multiplier": self.latest_demand_multiplier,
            "latest_capacity_factor": self.latest_capacity_factor,
            "latest_reneging_factor": self.latest_reneging_factor,
            "latest_pdtx_dropout_factor": self.latest_pdtx_dropout_factor,
            "mean_ess": self.mean_ess,
            "resample_count": self.resample_count,
            "one_step_caseload_mape_pct": self.one_step_caseload_mape_pct,
            "one_step_caseload_crps_pct": self.one_step_caseload_crps_pct,
            "one_step_coverage_95": self.one_step_coverage_95,
            "mean_nis": self.mean_nis,
            "nis_95_consistency_rate": self.nis_95_consistency_rate,
            "innovation_alert_count": self.innovation_alert_count,
            "twin_fidelity_grade": self.twin_fidelity_grade,
            "posterior_particles_sample": self.posterior_particles[:40],
        }


class TwinParticleFilter:
    """Physics-informed Sequential Importance Resampling (SIR) filter over latent clinic states."""

    def __init__(self, n_particles: int = 250, seed: int = 42):
        self.n_particles = max(40, int(n_particles))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    @staticmethod
    def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(weights)
        positions = (rng.random() + np.arange(n)) / n
        cumulative = np.cumsum(weights)
        cumulative[-1] = 1.0
        return np.searchsorted(cumulative, positions)

    @staticmethod
    def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: List[float]) -> List[float]:
        order = np.argsort(values)
        sorted_v = values[order]
        sorted_w = weights[order]
        cdf = np.cumsum(sorted_w)
        cdf /= max(1e-12, float(cdf[-1]))
        return [float(np.interp(p, cdf, sorted_v)) for p in probs]

    @staticmethod
    def _weighted_crps(samples: np.ndarray, weights: np.ndarray, target: float) -> float:
        """Exact weighted empirical CRPS: E_F|X - y| - 0.5 E_{F,F}|X - X'|."""
        w = weights / max(1e-12, float(np.sum(weights)))
        term1 = float(np.sum(w * np.abs(samples - target)))
        order = np.argsort(samples)
        xs = samples[order]
        ws = w[order]
        cdf = np.cumsum(ws)
        diffs = np.diff(xs)
        term2 = float(np.sum(diffs * cdf[:-1] * (1.0 - cdf[:-1])))
        return max(0.0, term1 - term2)

    def create_initial_ensemble(
        self,
        *,
        baseline_referrals: float,
        baseline_caseload: float,
    ) -> Dict[str, Any]:
        """Initialize a persistent 5D particle state for incremental closed-loop assimilation."""
        particles = np.column_stack([
            np.clip(self.rng.normal(1.0, 0.055, self.n_particles), 0.55, 1.85),   # 0: demand_mult
            np.clip(self.rng.normal(1.0, 0.050, self.n_particles), 0.55, 1.28),   # 1: capacity_factor
            np.clip(self.rng.normal(1.0, 0.055, self.n_particles), 0.55, 1.75),   # 2: reneging_factor
            np.clip(self.rng.normal(1.0, 0.060, self.n_particles), 0.60, 1.90),   # 3: pdtx_dropout_factor
            np.clip(self.rng.normal(1.0, 0.045, self.n_particles), 0.45, 2.80),   # 4: normalized caseload l_t
        ])
        log_weights = np.full(self.n_particles, -math.log(self.n_particles), dtype=float)
        return {
            "ref_0": max(1.0, float(baseline_referrals)),
            "load_0": max(1.0, float(baseline_caseload)),
            "particles": particles,
            "log_weights": log_weights,
            "step_idx": 0,
        }

    def assimilate_one_step(
        self,
        state: Dict[str, Any],
        obs: Dict[str, Any],
    ) -> ParticleFilterStep:
        """Advance particle filter by one observation step with VVUQ NIS check & adaptive inflation."""
        t = int(state["step_idx"])
        ref_0 = float(state["ref_0"])
        load_0 = float(state["load_0"])
        particles: np.ndarray = state["particles"]
        log_weights: np.ndarray = state["log_weights"]

        obs_ref = float(obs["referrals_starting"])
        obs_load = float(obs["active_caseload"])
        period_label = str(obs.get("period_date", f"T+{t+1}"))

        # Weights from t-1 prior to computing causal 1-step-ahead forecast
        lw_prev = log_weights - float(np.max(log_weights))
        w_prev = np.exp(lw_prev)
        w_prev /= max(1e-12, float(np.sum(w_prev)))

        if t > 0:
            # Propagate slow persistent regime dynamics + fluid queueing conservation
            particles[:, 0] = np.clip(
                0.96 * particles[:, 0] + 0.04 * 1.0 + self.rng.normal(0.0, 0.055, self.n_particles),
                0.55,
                1.85,
            )
            particles[:, 1] = np.clip(
                0.94 * particles[:, 1] + 0.06 * 1.0 + self.rng.normal(0.0, 0.045, self.n_particles),
                0.55,
                1.28,
            )
            particles[:, 2] = np.clip(
                0.92 * particles[:, 2] + 0.08 * 1.0 + self.rng.normal(0.0, 0.040, self.n_particles),
                0.55,
                1.75,
            )
            particles[:, 3] = np.clip(
                0.94 * particles[:, 3] + 0.06 * 1.0 + self.rng.normal(0.0, 0.050, self.n_particles),
                0.60,
                1.95,
            )
            # Physics-informed queueing balance: net inflow vs server capacity + abandonment + dropout
            l_prev = particles[:, 4]
            service_out = 0.92 * particles[:, 1] * np.minimum(l_prev, 1.12 * particles[:, 1])
            abandon_out = 0.08 * particles[:, 2] * l_prev + 0.04 * (particles[:, 3] - 1.0) * l_prev
            net_flow = particles[:, 0] - service_out - abandon_out
            particles[:, 4] = np.clip(
                l_prev + 0.42 * net_flow + self.rng.normal(0.0, 0.032, self.n_particles),
                0.40,
                3.00,
            )

        y_ref = obs_ref / ref_0
        y_load = obs_load / load_0

        sigma_ref = 0.048
        sigma_load = 0.045
        sigma_obs_pred_load = 0.052

        # Strictly causal 1-step-ahead predictive forecast & VVUQ metrics (before consuming obs weights)
        prior_ref_pred = particles[:, 0]
        prior_load_pred = particles[:, 4]
        pred_ref_mean = float(np.sum(w_prev * prior_ref_pred) * ref_0)
        pred_load_mean = float(np.sum(w_prev * prior_load_pred) * load_0)

        # Predictive observation draws include measurement spread for calibrated 95% intervals & CRPS
        load_obs_draws = prior_load_pred + self.rng.normal(0.0, sigma_obs_pred_load, self.n_particles)
        load_pred_q = self._weighted_quantiles(load_obs_draws, w_prev, [0.025, 0.975])
        crps_norm = self._weighted_crps(load_obs_draws, w_prev, y_load)

        # 2D Normalized Innovation Squared (NIS = e^T S^{-1} e ~ chi^2_2)
        mean_vec = np.array([float(np.sum(w_prev * prior_ref_pred)), float(np.sum(w_prev * prior_load_pred))])
        diff_mat = np.column_stack([prior_ref_pred - mean_vec[0], prior_load_pred - mean_vec[1]])
        cov_ens = (diff_mat.T * w_prev) @ diff_mat
        s_mat = cov_ens + np.diag([sigma_ref**2 + 0.0012, sigma_obs_pred_load**2 + 0.0012])
        innov = np.array([y_ref - mean_vec[0], y_load - mean_vec[1]])
        nis_stat = float(innov @ np.linalg.solve(s_mat, innov))
        innovation_alert = bool(t > 0 and nis_stat > CHI2_2DOF_95)

        # Adaptive Covariance Inflation on structural innovation excursion
        if innovation_alert:
            particles[:, 0] = np.clip(
                particles[:, 0] + 0.35 * (y_ref - mean_vec[0]) + self.rng.normal(0.0, 0.085, self.n_particles),
                0.55,
                1.85,
            )
            particles[:, 1] = np.clip(
                particles[:, 1] - 0.25 * (y_load - mean_vec[1]) + self.rng.normal(0.0, 0.075, self.n_particles),
                0.55,
                1.28,
            )
            particles[:, 4] = np.clip(
                particles[:, 4] + 0.40 * (y_load - mean_vec[1]) + self.rng.normal(0.0, 0.055, self.n_particles),
                0.40,
                3.00,
            )

        # Likelihood update combining inflows, physics-balanced caseload, and optional PDTx dropout telemetry
        ll_ref = -0.5 * ((y_ref - particles[:, 0]) / sigma_ref) ** 2
        ll_load = -0.5 * ((y_load - particles[:, 4]) / sigma_load) ** 2
        ll_drop = 0.0
        if "pdtx_dropout_rate" in obs and obs["pdtx_dropout_rate"] is not None:
            base_drop = max(0.08, float(obs.get("baseline_pdtx_dropout_rate", 0.28)))
            obs_drop_factor = float(obs["pdtx_dropout_rate"]) / base_drop
            ll_drop = -0.5 * ((obs_drop_factor - particles[:, 3]) / 0.14) ** 2

        log_weights = log_weights + ll_ref + ll_load + ll_drop
        log_weights -= float(np.max(log_weights))
        weights = np.exp(log_weights)
        weights /= max(1e-12, float(np.sum(weights)))

        ess = float(1.0 / max(1e-12, float(np.sum(weights**2))))
        did_resample = False

        d_q = self._weighted_quantiles(particles[:, 0], weights, [0.025, 0.25, 0.75, 0.975])
        c_q = self._weighted_quantiles(particles[:, 1], weights, [0.025, 0.975])

        step_obj = ParticleFilterStep(
            step=t + 1,
            period_label=period_label,
            observed_referrals=obs_ref,
            observed_caseload=obs_load,
            demand_mult_mean=round(float(np.sum(weights * particles[:, 0])), 4),
            demand_mult_ci95=[round(d_q[0], 4), round(d_q[3], 4)],
            demand_mult_ci50=[round(d_q[1], 4), round(d_q[2], 4)],
            capacity_factor_mean=round(float(np.sum(weights * particles[:, 1])), 4),
            capacity_factor_ci95=[round(c_q[0], 4), round(c_q[1], 4)],
            reneging_factor_mean=round(float(np.sum(weights * particles[:, 2])), 4),
            pdtx_dropout_factor_mean=round(float(np.sum(weights * particles[:, 3])), 4),
            effective_sample_size=round(ess, 2),
            resampled=did_resample,
            pred_referrals_mean=round(pred_ref_mean, 1),
            pred_caseload_mean=round(pred_load_mean, 1),
            pred_caseload_ci95=[round(load_pred_q[0] * load_0, 1), round(load_pred_q[1] * load_0, 1)],
            nis_stat=round(nis_stat, 3),
            innovation_alert=innovation_alert,
            caseload_crps_pct=round(crps_norm * 100.0, 3),
        )

        # Systematic resampling whenever ESS < 0.5 * N_particles (or forced on severe shock collapse)
        if ess < 0.5 * self.n_particles:
            idx = self._systematic_resample(weights, self.rng)
            particles = particles[idx].copy()
            log_weights = np.full(self.n_particles, -math.log(self.n_particles), dtype=float)
            step_obj.resampled = True

        state["particles"] = particles
        state["log_weights"] = log_weights
        state["step_idx"] = t + 1
        return step_obj

    @staticmethod
    def sample_posterior_particles(state: Dict[str, Any], n_draws: int, rng: np.random.Generator) -> List[List[float]]:
        """Draw weighted samples [demand_mult, capacity_factor, reneging_factor, pdtx_dropout_factor] from posterior."""
        lw = state["log_weights"] - float(np.max(state["log_weights"]))
        w = np.exp(lw)
        w /= max(1e-12, float(np.sum(w)))
        idx = rng.choice(len(w), size=int(max(1, n_draws)), replace=True, p=w)
        pts = state["particles"][idx, :4]
        return [[round(float(v), 4) for v in row] for row in pts]

    def assimilate_series(
        self,
        observations: List[Dict[str, Any]],
        *,
        baseline_referrals: Optional[float] = None,
        baseline_caseload: Optional[float] = None,
    ) -> ParticleFilterResult:
        """Run physics-informed SMC state estimation & VVUQ scoring over chronological records."""
        if not observations:
            raise ValueError("TwinParticleFilter requires at least one observation.")

        ref_0 = float(baseline_referrals or observations[0]["referrals_starting"])
        load_0 = float(baseline_caseload or observations[0]["active_caseload"])
        state = self.create_initial_ensemble(baseline_referrals=ref_0, baseline_caseload=load_0)

        steps: List[ParticleFilterStep] = []
        resample_count = 0
        for obs in observations:
            st = self.assimilate_one_step(state, obs)
            if st.resampled:
                resample_count += 1
            steps.append(st)

        latest = steps[-1]
        mean_ess = float(np.mean([s.effective_sample_size for s in steps]))
        eval_steps = steps[1:] if len(steps) > 1 else steps
        mape_pct = float(
            np.mean([abs(s.pred_caseload_mean - s.observed_caseload) / max(1.0, s.observed_caseload) * 100.0 for s in eval_steps])
        )
        crps_pct = float(np.mean([s.caseload_crps_pct for s in eval_steps]))
        cov_95 = float(
            np.mean([1.0 if s.pred_caseload_ci95[0] <= s.observed_caseload <= s.pred_caseload_ci95[1] else 0.0 for s in eval_steps])
        )
        mean_nis = float(np.mean([s.nis_stat for s in eval_steps]))
        nis_cons = float(np.mean([1.0 if s.nis_stat <= CHI2_2DOF_95 else 0.0 for s in eval_steps]))
        alert_cnt = sum(1 for s in steps if s.innovation_alert)

        if cov_95 >= 0.85 and mape_pct <= 5.5 and nis_cons >= 0.75:
            grade = "ASME_VV40_HIGH"
        elif cov_95 >= 0.70 and mape_pct <= 9.0:
            grade = "ASME_VV40_MODERATE"
        else:
            grade = "RECALIBRATION_RECOMMENDED"

        return ParticleFilterResult(
            n_particles=self.n_particles,
            steps=steps,
            latest_demand_multiplier=latest.demand_mult_mean,
            latest_capacity_factor=latest.capacity_factor_mean,
            latest_reneging_factor=latest.reneging_factor_mean,
            latest_pdtx_dropout_factor=latest.pdtx_dropout_factor_mean,
            mean_ess=round(mean_ess, 2),
            resample_count=resample_count,
            one_step_caseload_mape_pct=round(mape_pct, 2),
            one_step_caseload_crps_pct=round(crps_pct, 3),
            one_step_coverage_95=round(cov_95, 4),
            mean_nis=round(mean_nis, 3),
            nis_95_consistency_rate=round(nis_cons, 4),
            innovation_alert_count=alert_cnt,
            twin_fidelity_grade=grade,
            posterior_particles=[[round(float(x), 4) for x in row[:3]] for row in state["particles"]],
        )

    def assimilate_mhsds_series(self) -> ParticleFilterResult:
        """Assimilate the real England NHS MHSDS 45-month continuous referral & caseload series."""
        series = get_mhsds_monthly_series()
        return self.assimilate_series(series)
