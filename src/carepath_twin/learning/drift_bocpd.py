"""Bayesian Online Changepoint Detection (BOCPD, Adams & MacKay 2007).

Computes exact online posterior run-length distributions P(r_t | y_{1:t}) over
streaming outcome/dropout rates or arrival residuals, triggering power-prior
covariance tempering gamma_t when structural regime shifts occur.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List

import numpy as np
from scipy.special import gammaln


@dataclass
class BOCPDStep:
    step: int
    observation: float
    map_run_length: int
    expected_run_length: float
    changepoint_prob: float
    tempering_gamma: float
    alert: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BOCPDResult:
    steps: List[BOCPDStep]
    changepoint_steps: List[int]
    max_changepoint_prob: float
    final_tempering_gamma: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "changepoint_steps": self.changepoint_steps,
            "max_changepoint_prob": self.max_changepoint_prob,
            "final_tempering_gamma": self.final_tempering_gamma,
        }


class BayesianChangepointDetector:
    """Normal-Inverse-Gamma conjugate BOCPD detector with constant hazard rate."""

    def __init__(
        self,
        *,
        expected_run_length: float = 40.0,
        mu0: float = 0.28,
        kappa0: float = 1.0,
        alpha0: float = 2.5,
        beta0: float = 0.015,
        cp_window: int = 5,
        alert_threshold: float = 0.28,
    ):
        self.hazard = 1.0 / max(5.0, float(expected_run_length))
        self.mu0 = float(mu0)
        self.kappa0 = float(kappa0)
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.cp_window = max(2, int(cp_window))
        self.alert_threshold = float(alert_threshold)
        self.reset()

    def reset(self) -> None:
        self._step_idx = 0
        self._run_probs = np.array([1.0], dtype=float)
        self._mu = np.array([self.mu0], dtype=float)
        self._kappa = np.array([self.kappa0], dtype=float)
        self._alpha = np.array([self.alpha0], dtype=float)
        self._beta = np.array([self.beta0], dtype=float)

    def _student_t_logpdf(self, x: float) -> np.ndarray:
        """Vectorized Student-t predictive log-density across all active run lengths."""
        df = 2.0 * self._alpha
        scale_sq = (self._beta * (self._kappa + 1.0)) / (self._alpha * self._kappa)
        scale_sq = np.maximum(1e-7, scale_sq)
        z = ((x - self._mu) ** 2) / (df * scale_sq)
        log_norm = (
            gammaln(0.5 * (df + 1.0))
            - gammaln(0.5 * df)
            - 0.5 * np.log(df * math.pi * scale_sq)
        )
        return log_norm - 0.5 * (df + 1.0) * np.log1p(z)

    def update(self, x: float) -> BOCPDStep:
        """Ingest one streaming observation and return run-length & tempering update."""
        self._step_idx += 1
        val = float(x)

        # 1. Predictive log probabilities under each existing run length
        log_pred = self._student_t_logpdf(val)
        pred_probs = np.exp(np.clip(log_pred - np.max(log_pred), -50.0, 0.0))

        # 2. Growth probabilities (r_t = r_{t-1} + 1) and Changepoint probability (r_t = 0)
        growth = self._run_probs * pred_probs * (1.0 - self.hazard)
        cp_mass = float(np.sum(self._run_probs * pred_probs) * self.hazard)

        new_run_probs = np.concatenate(([cp_mass], growth))
        total = float(np.sum(new_run_probs))
        if total > 0:
            new_run_probs /= total
        else:
            new_run_probs = np.zeros_like(new_run_probs)
            new_run_probs[0] = 1.0

        # Cap array length for O(1) bounded memory over very long streams (max 250 run lengths)
        if len(new_run_probs) > 250:
            new_run_probs = new_run_probs[:250]
            new_run_probs /= np.sum(new_run_probs)

        # 3. Update NIG sufficient statistics for r_t = 0 and shifted r_t = r_{t-1} + 1
        kappa_new = np.concatenate(([self.kappa0], self._kappa + 1.0))[:250]
        mu_new = np.concatenate((
            [self.mu0],
            (self._kappa * self._mu + val) / (self._kappa + 1.0),
        ))[:250]
        alpha_new = np.concatenate(([self.alpha0], self._alpha + 0.5))[:250]
        beta_new = np.concatenate((
            [self.beta0],
            self._beta + 0.5 * self._kappa * ((val - self._mu) ** 2) / (self._kappa + 1.0),
        ))[:250]

        self._run_probs = new_run_probs
        self._kappa = kappa_new
        self._mu = mu_new
        self._alpha = alpha_new
        self._beta = beta_new

        # 4. Summaries & Power-Prior tempering factor gamma_t
        map_r = int(np.argmax(self._run_probs))
        exp_r = float(np.sum(np.arange(len(self._run_probs)) * self._run_probs))
        # Exclude the terminal survival index (r_t == t, no changepoint since start) when array hasn't capped yet
        interior_cap = len(self._run_probs) - 1 if self._step_idx < len(self._run_probs) else len(self._run_probs)
        cp_end = min(self.cp_window + 1, max(1, interior_cap))
        cp_prob = 0.0 if interior_cap <= 0 else float(np.sum(self._run_probs[:cp_end]))
        alert = bool(self._step_idx >= 8 and cp_prob >= self.alert_threshold)
        tempering_gamma = float(np.clip(1.0 - 0.65 * (cp_prob if alert else 0.0), 0.35, 1.0))

        return BOCPDStep(
            step=self._step_idx,
            observation=round(val, 5),
            map_run_length=map_r,
            expected_run_length=round(exp_r, 2),
            changepoint_prob=round(cp_prob, 4),
            tempering_gamma=round(tempering_gamma, 4),
            alert=alert,
        )

    def run_stream(self, values: List[float]) -> BOCPDResult:
        """Process a complete sequence and report detected changepoints."""
        self.reset()
        steps: List[BOCPDStep] = []
        cps: List[int] = []
        for v in values:
            st = self.update(v)
            steps.append(st)
            if st.alert and (not cps or (st.step - cps[-1]) > 6):
                cps.append(st.step)
        max_cp = max((s.changepoint_prob for s in steps), default=0.0)
        last_gamma = steps[-1].tempering_gamma if steps else 1.0
        return BOCPDResult(
            steps=steps,
            changepoint_steps=cps,
            max_changepoint_prob=round(max_cp, 4),
            final_tempering_gamma=round(last_gamma, 4),
        )
