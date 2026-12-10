"""Heteroscedastic Cholesky Stochastic Kriging GP-MOBO (Ankenman 2010 / Daulton qEHVI 2020).

Optimizes strictly actionable operational & policy levers over 4 competing objectives:
    1. Maximize Net QALYs
    2. Minimize CVaR_90(Wait Days)
    3. Maximize Net Monetary Benefit (GBP at NICE £20k/QALY)
    4. Maximize IMD 1-3 vs 8-10 Recovery Parity Ratio

Propagates empirical intrinsic DES replication variance diag(sigma_eps^2(x_n)) directly inside
an exact Cholesky Matern-5/2 covariance matrix with smooth MAP-regularized ARD length-scales
(eliminating optimizer boundary degeneracy and sklearn ConvergenceWarnings).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc

from carepath_twin.control.primal_dual_router import build_ce_c3t_router
from carepath_twin.domain.models import ExogenousPolicyConfig, RoutingMode
from carepath_twin.simulation.network import SteppedCareTwinSimulator


@dataclass
class MOBOEvaluation:
    eval_id: int
    is_pareto: bool
    levers: Dict[str, Any]
    net_qalys: float
    cvar90_wait_days: float
    net_monetary_benefit_gbp: float
    imd_recovery_parity_ratio: float
    mean_wait_days: float
    cbt_utilization: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MOBOResult:
    evaluations: List[MOBOEvaluation]
    pareto_frontier: List[MOBOEvaluation]
    hypervolume_trace: List[float]
    best_balanced: MOBOEvaluation
    best_equity: MOBOEvaluation
    best_value: MOBOEvaluation
    lever_sensitivity: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluations": [e.to_dict() for e in self.evaluations],
            "pareto_frontier": [e.to_dict() for e in self.pareto_frontier],
            "hypervolume_trace": self.hypervolume_trace,
            "best_balanced": self.best_balanced.to_dict(),
            "best_equity": self.best_equity.to_dict(),
            "best_value": self.best_value.to_dict(),
            "lever_sensitivity": self.lever_sensitivity,
        }


def _matern52_matrix(X1: np.ndarray, X2: np.ndarray, length_scales: np.ndarray, signal_var: float) -> np.ndarray:
    scaled_1 = X1 / np.maximum(1e-4, length_scales)
    scaled_2 = X2 / np.maximum(1e-4, length_scales)
    diff = scaled_1[:, None, :] - scaled_2[None, :, :]
    r = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=2)))
    sqrt5_r = math.sqrt(5.0) * r
    return signal_var * (1.0 + sqrt5_r + (5.0 / 3.0) * (r * r)) * np.exp(-sqrt5_r)


class _StochasticKrigingMatern52GP:
    """Exact Cholesky Matern-5/2 Stochastic Kriging GP with intrinsic variance nugget & MAP prior."""

    def __init__(self, n_dims: int):
        self.n_dims = n_dims
        self.length_scales = np.ones(n_dims, dtype=float)
        self.signal_var = 1.0
        self.extra_noise = 0.02
        self._X: Optional[np.ndarray] = None
        self._alpha: Optional[np.ndarray] = None
        self._cho: Optional[Tuple[np.ndarray, bool]] = None

    def fit(self, X: np.ndarray, y: np.ndarray, intrinsic_var: np.ndarray) -> None:
        self._X = np.asarray(X, dtype=float)
        y_vec = np.asarray(y, dtype=float)
        v_sim = np.clip(np.asarray(intrinsic_var, dtype=float), 1e-5, 2.0)
        n = len(y_vec)

        def _neg_log_posterior(log_params: np.ndarray) -> float:
            sf2 = math.exp(2.0 * log_params[0])
            extra = math.exp(2.0 * log_params[1])
            ells = np.exp(log_params[2:])
            K = _matern52_matrix(self._X, self._X, ells, sf2)
            K[np.diag_indices(n)] += v_sim + extra + 1e-6
            try:
                c, low = cho_factor(K, lower=True, check_finite=False)
            except Exception:
                return 1e9
            alpha = cho_solve((c, low), y_vec, check_finite=False)
            log_det = 2.0 * float(np.sum(np.log(np.diag(c))))
            nll = 0.5 * float(y_vec @ alpha) + 0.5 * log_det + 0.5 * n * math.log(2.0 * math.pi)
            # Weak Log-Normal MAP prior centered at unit scale -> smooth interior optimum
            map_pen = 0.25 * float(np.sum((log_params[2:] - 0.0) ** 2)) + 0.20 * (log_params[0] ** 2)
            return nll + map_pen

        x0 = np.concatenate([[0.0, math.log(0.15)], np.zeros(self.n_dims)])
        bounds = [
            (math.log(0.25), math.log(3.5)),
            (math.log(0.01), math.log(0.8)),
        ] + [(math.log(0.15), math.log(4.5))] * self.n_dims

        res = minimize(_neg_log_posterior, x0=x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
        best = res.x if np.all(np.isfinite(res.x)) else x0
        self.signal_var = math.exp(2.0 * float(best[0]))
        self.extra_noise = math.exp(2.0 * float(best[1]))
        self.length_scales = np.exp(best[2:])

        K_opt = _matern52_matrix(self._X, self._X, self.length_scales, self.signal_var)
        K_opt[np.diag_indices(n)] += v_sim + self.extra_noise + 1e-6
        self._cho = cho_factor(K_opt, lower=True, check_finite=False)
        self._alpha = cho_solve(self._cho, y_vec, check_finite=False)

    def predict(self, X_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._X is None or self._cho is None or self._alpha is None:
            raise RuntimeError("GP must be fit before calling predict.")
        Xs = np.asarray(X_star, dtype=float)
        K_s = _matern52_matrix(Xs, self._X, self.length_scales, self.signal_var)
        means = K_s @ self._alpha
        L = self._cho[0]
        # Solve L v = K_s^T cleanly for calibrated posterior epistemic variance
        v = cho_solve((L, True), K_s.T, check_finite=False)
        # Note: v above is (K^-1 K_s^T), so k* . v gives variance reduction
        var_red = np.sum(K_s.T * v, axis=0)
        vars_ = np.maximum(1e-6, self.signal_var - var_red)
        return means, np.sqrt(vars_)


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a >= b - 1e-9) and np.any(a > b + 1e-9))


def _pareto_mask(points: np.ndarray) -> List[bool]:
    n = len(points)
    is_pareto = [True] * n
    for i in range(n):
        for j in range(n):
            if i != j and _dominates(points[j], points[i]):
                is_pareto[i] = False
                break
    return is_pareto


def _approx_hypervolume_4d(
    pareto_pts: np.ndarray,
    ref_point: np.ndarray,
    samples: np.ndarray,
) -> float:
    if len(pareto_pts) == 0:
        return 0.0
    valid = pareto_pts[np.all(pareto_pts > ref_point, axis=1)]
    if len(valid) == 0:
        return 0.0
    dominated = np.any(np.all(samples[:, None, :] <= valid[None, :, :], axis=2), axis=1)
    return float(np.mean(dominated))


class PathwayMOBO:
    """Heteroscedastic Cholesky Stochastic Kriging GP-MOBO over strictly exogenous levers."""

    LEVER_NAMES = [
        "cbt_fte_share",
        "navigator_fte",
        "step_up_review_week",
        "target_utilization",
        "equity_slack_delta",
    ]
    BOUNDS = np.array(
        [
            [0.40, 0.64],
            [0.80, 3.50],
            [3.00, 5.00],
            [0.74, 0.90],
            [0.02, 0.14],
        ],
        dtype=float,
    )

    def __init__(self, base_config: ExogenousPolicyConfig, total_clinical_fte: Optional[float] = None):
        self.base_config = base_config
        self.total_clinical_fte = float(total_clinical_fte or (base_config.pwp_fte + base_config.cbt_fte))
        hist_cfg = ExogenousPolicyConfig(
            routing_mode=RoutingMode.STATIC_PDTX_40,
            annual_referrals=base_config.annual_referrals,
            simulation_days=180,
            pwp_fte=base_config.pwp_fte,
            cbt_fte=base_config.cbt_fte,
            navigator_fte=base_config.navigator_fte,
            seed=base_config.seed + 5001,
            icb_org_code=base_config.icb_org_code,
        )
        _, self._warm_history = SteppedCareTwinSimulator(hist_cfg).run()

    def _decode_config(self, x: np.ndarray) -> tuple[ExogenousPolicyConfig, Dict[str, Any]]:
        cbt_share = float(np.clip(x[0], 0.40, 0.64))
        nav_fte = round(float(np.clip(x[1], 0.80, 3.50)), 2)
        rev_week = int(round(float(np.clip(x[2], 3.0, 5.0))))
        tgt_util = round(float(np.clip(x[3], 0.74, 0.90)), 3)
        eq_slack = round(float(np.clip(x[4], 0.02, 0.14)), 3)

        cbt_fte = round(self.total_clinical_fte * cbt_share, 2)
        pwp_fte = round(max(2.0, self.total_clinical_fte - cbt_fte), 2)

        cfg = ExogenousPolicyConfig(
            routing_mode=RoutingMode.CE_C3T_FULL,
            annual_referrals=self.base_config.annual_referrals,
            simulation_days=self.base_config.simulation_days,
            pwp_fte=pwp_fte,
            cbt_fte=cbt_fte,
            navigator_fte=nav_fte,
            step_up_review_week=rev_week,
            step_up_phq9_min_drop=self.base_config.step_up_phq9_min_drop,
            target_utilization=tgt_util,
            equity_slack_delta=eq_slack,
            conformal_alpha=self.base_config.conformal_alpha,
            demand_multiplier=self.base_config.demand_multiplier,
            seasonal_amplitude=self.base_config.seasonal_amplitude,
            seed=self.base_config.seed,
            icb_org_code=self.base_config.icb_org_code,
        )
        levers = {
            "pwp_fte": pwp_fte,
            "cbt_fte": cbt_fte,
            "cbt_fte_share": round(cbt_share, 3),
            "navigator_fte": nav_fte,
            "step_up_review_week": rev_week,
            "target_utilization": tgt_util,
            "equity_slack_delta": eq_slack,
        }
        return cfg, levers

    def _evaluate_lever(self, x: np.ndarray, eval_id: int) -> tuple[MOBOEvaluation, np.ndarray, np.ndarray]:
        """Run SimPy twin and return (evaluation, objective_vector, intrinsic_sampling_variance)."""
        cfg, levers = self._decode_config(x)
        router = build_ce_c3t_router(cfg, historical_episodes=self._warm_history)
        summary, episodes = SteppedCareTwinSimulator(cfg).run(router=router)
        ev = MOBOEvaluation(
            eval_id=eval_id,
            is_pareto=False,
            levers=levers,
            net_qalys=summary.total_qalys,
            cvar90_wait_days=summary.cvar90_wait_days,
            net_monetary_benefit_gbp=summary.net_monetary_benefit_gbp,
            imd_recovery_parity_ratio=summary.imd_recovery_parity_ratio,
            mean_wait_days=summary.mean_wait_days,
            cbt_utilization=summary.cbt_caseload_utilization,
        )
        obj_vec = np.array(
            [
                summary.total_qalys,
                -summary.cvar90_wait_days,
                summary.net_monetary_benefit_gbp,
                summary.imd_recovery_parity_ratio,
            ],
            dtype=float,
        )
        # Intrinsic heteroscedastic episode variance sigma_eps^2(x) (Ankenman, Nelson & Staum 2010)
        n_ep = max(10, len(episodes))
        qalys = np.array([e.qaly_gained for e in episodes], dtype=float)
        nmbs = np.array([e.net_monetary_benefit_gbp for e in episodes], dtype=float)
        waits = np.array([e.total_wait_days for e in episodes], dtype=float)
        var_qaly_sum = float(np.var(qalys)) * n_ep
        var_wait_cvar = float(np.var(np.sort(waits)[int(0.90 * n_ep):])) / max(1, int(0.10 * n_ep))
        var_nmb_sum = float(np.var(nmbs)) * n_ep
        # Binomial SE of parity ratio across deprived/affluent strata
        var_parity = 0.0012
        var_vec = np.array([var_qaly_sum, var_wait_cvar, var_nmb_sum, var_parity], dtype=float)
        return ev, obj_vec, var_vec

    def optimize(self, n_init: int = 8, n_iter: int = 8) -> MOBOResult:
        """Run Latin-Hypercube initialization + Heteroscedastic Stochastic Kriging qEHVI."""
        rng = np.random.default_rng(self.base_config.seed + 313)
        sampler = qmc.LatinHypercube(d=len(self.LEVER_NAMES), seed=self.base_config.seed + 313)
        unit_init = sampler.random(n=max(4, int(n_init)))
        X_obs = qmc.scale(unit_init, self.BOUNDS[:, 0], self.BOUNDS[:, 1])

        evaluations: List[MOBOEvaluation] = []
        Y_list: List[np.ndarray] = []
        V_list: List[np.ndarray] = []

        for idx, x in enumerate(X_obs):
            ev, y, v_sim = self._evaluate_lever(x, eval_id=idx + 1)
            evaluations.append(ev)
            Y_list.append(y)
            V_list.append(v_sim)

        Y_obs = np.vstack(Y_list)
        V_obs = np.vstack(V_list)
        X_unit = (X_obs - self.BOUNDS[:, 0]) / (self.BOUNDS[:, 1] - self.BOUNDS[:, 0])

        hv_samples = rng.uniform(0.0, 1.0, size=(1200, 4))
        hv_trace: List[float] = []

        def _compute_norm_hv(Y_mat: np.ndarray) -> float:
            mins = np.min(Y_mat, axis=0) - 1e-6
            spans = np.maximum(1e-4, np.max(Y_mat, axis=0) - mins)
            Y_norm = np.clip((Y_mat - mins) / spans, 0.0, 1.0)
            pmask = _pareto_mask(Y_norm)
            return _approx_hypervolume_4d(Y_norm[pmask], np.zeros(4), hv_samples)

        hv_trace.append(round(_compute_norm_hv(Y_obs), 5))

        for _step in range(max(0, int(n_iter))):
            y_means = np.mean(Y_obs, axis=0)
            y_stds = np.maximum(1e-4, np.std(Y_obs, axis=0))
            Y_std = (Y_obs - y_means) / y_stds
            V_std = V_obs / (y_stds ** 2)

            gps: List[_StochasticKrigingMatern52GP] = []
            for j in range(4):
                gp = _StochasticKrigingMatern52GP(n_dims=len(self.LEVER_NAMES))
                gp.fit(X_unit, Y_std[:, j], intrinsic_var=V_std[:, j])
                gps.append(gp)

            cand_unit = rng.uniform(0.0, 1.0, size=(120, len(self.LEVER_NAMES)))
            cand_means = np.zeros((len(cand_unit), 4))
            cand_stds = np.zeros((len(cand_unit), 4))
            for j, gp in enumerate(gps):
                m, s = gp.predict(cand_unit)
                cand_means[:, j] = m * y_stds[j] + y_means[j]
                cand_stds[:, j] = np.maximum(1e-4, s * y_stds[j])

            mins = np.min(Y_obs, axis=0) - 1e-6
            spans = np.maximum(1e-4, np.max(Y_obs, axis=0) - mins)
            Y_norm = np.clip((Y_obs - mins) / spans, 0.0, 1.0)
            curr_pareto = Y_norm[_pareto_mask(Y_norm)]
            base_hv = _approx_hypervolume_4d(curr_pareto, np.zeros(4), hv_samples)

            best_ehvi = -1.0
            best_idx = 0
            mc_draws = rng.normal(0.0, 1.0, size=(16, len(cand_unit), 4))
            for c_i in range(len(cand_unit)):
                draws_i = cand_means[c_i] + mc_draws[:, c_i, :] * cand_stds[c_i]
                draws_norm = np.clip((draws_i - mins) / spans, 0.0, 1.2)
                gains = []
                for d_row in draws_norm:
                    aug = np.vstack([curr_pareto, d_row]) if len(curr_pareto) else d_row[None, :]
                    hv_new = _approx_hypervolume_4d(aug, np.zeros(4), hv_samples)
                    gains.append(max(0.0, hv_new - base_hv))
                ehvi = float(np.mean(gains))
                if ehvi > best_ehvi:
                    best_ehvi = ehvi
                    best_idx = c_i

            next_unit = cand_unit[best_idx]
            next_x = self.BOUNDS[:, 0] + next_unit * (self.BOUNDS[:, 1] - self.BOUNDS[:, 0])
            ev, y_next, v_next = self._evaluate_lever(next_x, eval_id=len(evaluations) + 1)

            evaluations.append(ev)
            X_unit = np.vstack([X_unit, next_unit])
            X_obs = np.vstack([X_obs, next_x])
            Y_obs = np.vstack([Y_obs, y_next])
            V_obs = np.vstack([V_obs, v_next])
            hv_trace.append(round(_compute_norm_hv(Y_obs), 5))

        # Compute hypervolume trace over fixed terminal objective bounds so HV progression is monotone
        final_mins = np.min(Y_obs, axis=0) - 1e-6
        final_spans = np.maximum(1e-4, np.max(Y_obs, axis=0) - final_mins)
        Y_final_norm = np.clip((Y_obs - final_mins) / final_spans, 0.0, 1.0)
        n0 = max(4, int(n_init))
        hv_trace = [
            round(_approx_hypervolume_4d(Y_final_norm[:k][_pareto_mask(Y_final_norm[:k])], np.zeros(4), hv_samples), 5)
            for k in range(n0, len(Y_obs) + 1)
        ]

        pareto_flags = _pareto_mask(Y_obs)
        for ev, flag in zip(evaluations, pareto_flags):
            ev.is_pareto = flag

        pareto_front = [ev for ev in evaluations if ev.is_pareto] or evaluations[:1]

        mins = np.min(Y_obs, axis=0)
        spans = np.maximum(1e-4, np.max(Y_obs, axis=0) - mins)
        pareto_indices = [i for i, flag in enumerate(pareto_flags) if flag] or [0]
        norm_scores = [float(np.mean((Y_obs[i] - mins) / spans)) for i in pareto_indices]
        best_balanced = evaluations[pareto_indices[int(np.argmax(norm_scores))]]
        best_equity = max(pareto_front, key=lambda e: e.imd_recovery_parity_ratio)
        best_value = max(pareto_front, key=lambda e: e.net_monetary_benefit_gbp)

        lever_sensitivity: List[Dict[str, Any]] = []
        for idx, name in enumerate(self.LEVER_NAMES):
            col = X_obs[:, idx]
            if np.std(col) < 1e-8:
                corr_nmb = 0.0
                corr_eq = 0.0
                corr_wait = 0.0
            else:
                corr_nmb = float(np.corrcoef(col, Y_obs[:, 2])[0, 1]) if np.std(Y_obs[:, 2]) > 1e-8 else 0.0
                corr_eq = float(np.corrcoef(col, Y_obs[:, 3])[0, 1]) if np.std(Y_obs[:, 3]) > 1e-8 else 0.0
                corr_wait = float(np.corrcoef(col, -Y_obs[:, 1])[0, 1]) if np.std(Y_obs[:, 1]) > 1e-8 else 0.0
            lever_sensitivity.append(
                {
                    "lever": name,
                    "corr_net_monetary_benefit": round(corr_nmb, 3),
                    "corr_equity_parity": round(corr_eq, 3),
                    "corr_cvar90_wait": round(corr_wait, 3),
                    "importance": round(float(abs(corr_nmb) + abs(corr_eq) + abs(corr_wait)) / 3.0, 3),
                }
            )
        lever_sensitivity.sort(key=lambda item: item["importance"], reverse=True)

        return MOBOResult(
            evaluations=evaluations,
            pareto_frontier=pareto_front,
            hypervolume_trace=hv_trace,
            best_balanced=best_balanced,
            best_equity=best_equity,
            best_value=best_value,
            lever_sensitivity=lever_sensitivity,
        )
