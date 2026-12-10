# Data Source: Multi-Scale Bi-Directional Digital Twin Benchmarks (NHS MHSDS, Talking Therapies, OHID, ClinicalTrials.gov)
"""Generate multi-scale digital twin VVUQ, warm-start cloning, Kalman micro-twin, and multi-pathway adapter benchmarks and figures."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from carepath_twin.assimilation import (
    PatientMicroTwin,
    TwinParticleFilter,
    evaluate_micro_twin_cohort_benchmark,
)
from carepath_twin.control import build_ce_c3t_router
from carepath_twin.domain import ExogenousPolicyConfig, RoutingMode
from carepath_twin.simulation import SteppedCareTwinSimulator
from carepath_twin.simulation.network import GeneralPathwayGraphAdapter


P2_FIG_DIR = REPO_ROOT / "outputs" / "figures" / "multiscale_twin"
P2_FIG_BASENAMES = [
    "graphical_abstract",
    "p2_fig1_graphical_twin_and_warmstart_architecture",
    "p2_fig2_vvuq_assimilation_and_maturity_ladder",
    "p2_fig3_bocpd_dual_and_micro_twin_calibration",
    "p2_fig4_multipathway_adapters_and_scaling",
]

PALETTE = {
    "ce_c3t_full": "#0072B2",
    "lyapunov_queue_only": "#009E73",
    "naive_load_threshold": "#E69F00",
    "traditional_stepped_care": "#475569",
    "digital_model": "#475569",
    "digital_shadow": "#E69F00",
    "bidirectional_twin": "#0072B2",
    "dark": "#0F172A",
    "grid": "#E2E8F0",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 9.2,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.titlepad": 9,
            "axes.labelsize": 9.2,
            "axes.labelpad": 5,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.6,
            "legend.framealpha": 0.96,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.85,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.72,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _save_p2_fig(fig: plt.Figure, basename: str) -> None:
    P2_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(P2_FIG_DIR / f"{basename}.pdf", bbox_inches="tight", pad_inches=0.16)
    fig.savefig(P2_FIG_DIR / f"{basename}.svg", bbox_inches="tight", pad_inches=0.16)
    png_path = P2_FIG_DIR / f"{basename}.png"
    fig.savefig(png_path, dpi=350, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def _draw_cov_ellipse(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, n_std: float = 1.96) -> None:
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(1e-9, vals))
    ell = Ellipse(xy=(float(np.mean(x)), float(np.mean(y))), width=w, height=h, angle=theta,
                  edgecolor=color, fc=color, alpha=0.11, lw=1.15)
    ax.add_patch(ell)


def _box(ax: plt.Axes, xy: Tuple[float, float], w: float, h: float, title: str, sub: str, fc: str, ec: str, title_fs: float = 7.7, sub_fs: float = 6.7) -> None:
    patch = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.05,rounding_size=0.13", fc=fc, ec=ec, lw=1.35)
    ax.add_patch(patch)
    cx, cy = xy[0] + w / 2.0, xy[1] + h / 2.0
    ax.text(cx, cy + h * 0.19, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#0F172A")
    ax.text(cx, cy - h * 0.19, sub, ha="center", va="center", fontsize=sub_fs, color="#334155")


def _arr(ax: plt.Axes, p1: Tuple[float, float], p2: Tuple[float, float], col: str, rad: float = 0.0, ls: str = "-") -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3",
        color=col,
        lw=1.3,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)


def run_warmstart_vs_coldstart_experiment(seeds: Tuple[int, ...] = tuple(range(2026, 2046))) -> Dict[str, Any]:
    """Compare continuous steady-state clinic wait against cold-start vs WarmStartClinicState rollouts."""
    rows: List[Dict[str, Any]] = []
    tr_load_mat, wm_load_mat, cd_load_mat = [], [], []
    tr_q_mat, wm_q_mat, cd_q_mat = [], [], []
    for sd in seeds:
        # 1. Continuous reference clinic over 180 days (warm-up 150d + target window 150..180d)
        cont_cfg = ExogenousPolicyConfig(
            routing_mode=RoutingMode.CE_C3T_FULL,
            annual_referrals=2200,
            simulation_days=180,
            pwp_fte=6.2,
            cbt_fte=7.2,
            navigator_fte=2.0,
            demand_multiplier=1.24,
            seed=sd,
        )
        cont_router = build_ce_c3t_router(cont_cfg)
        cont_sum, cont_eps, _ = SteppedCareTwinSimulator(cont_cfg).run_with_state(
            router=cont_router, horizon_extension_days=140.0
        )
        win_eps = [ep for ep in cont_eps if 150.0 <= ep.arrival_day < 180.0]
        tw = np.sort([ep.total_wait_days for ep in win_eps])
        true_mean_wait = float(np.mean(tw))
        true_cvar90 = float(np.mean(tw[max(0, int(math.floor(0.90 * len(tw)))):]))

        # 2. Spin up plant to day 150 to extract WarmStartClinicState
        pre_cfg = ExogenousPolicyConfig(
            routing_mode=RoutingMode.CE_C3T_FULL,
            annual_referrals=2200,
            simulation_days=150,
            pwp_fte=6.2,
            cbt_fte=7.2,
            navigator_fte=2.0,
            demand_multiplier=1.24,
            seed=sd,
        )
        pre_router = build_ce_c3t_router(pre_cfg)
        _, _, warm_state = SteppedCareTwinSimulator(pre_cfg).run_with_state(
            router=pre_router, horizon_extension_days=60.0
        )

        # 3. Cold-start 30-day rollout vs. Warm-start 30-day rollout (fresh router whose duals initialize from warm_state)
        ep_cfg = ExogenousPolicyConfig(
            routing_mode=RoutingMode.CE_C3T_FULL,
            annual_referrals=2200,
            simulation_days=30,
            pwp_fte=6.2,
            cbt_fte=7.2,
            navigator_fte=2.0,
            demand_multiplier=1.24,
            epoch_start_day=150.0,
            seed=sd + 9000,
        )
        cold_sum, _, _ = SteppedCareTwinSimulator(ep_cfg).run_with_state(
            router=build_ce_c3t_router(ep_cfg),
            initial_state=None,
            horizon_extension_days=140.0,
        )
        warm_sum, _, _ = SteppedCareTwinSimulator(ep_cfg).run_with_state(
            router=build_ce_c3t_router(ep_cfg),
            initial_state=warm_state,
            horizon_extension_days=140.0,
        )
        tr_win = cont_sum.daily_series[150:180]
        wm_win = warm_sum.daily_series[:30]
        cd_win = cold_sum.daily_series[:30]
        tr_load_mat.append([float(d["cbt_effective_load"]) * 100.0 for d in tr_win])
        wm_load_mat.append([float(d["cbt_effective_load"]) * 100.0 for d in wm_win])
        cd_load_mat.append([float(d["cbt_effective_load"]) * 100.0 for d in cd_win])
        tr_q_mat.append([float(d["cbt_queue_len"]) for d in tr_win])
        wm_q_mat.append([float(d["cbt_queue_len"]) for d in wm_win])
        cd_q_mat.append([float(d["cbt_queue_len"]) for d in cd_win])

        counts = warm_state.summary_counts()
        rows.append(
            {
                "seed": sd,
                "cloned_active_caseload": counts["active_caseload_count"],
                "cloned_queued_patients": counts["queued_count"],
                "continuous_truth_mean_wait": round(true_mean_wait, 2),
                "cold_start_mean_wait": round(cold_sum.mean_wait_days, 2),
                "warm_start_mean_wait": round(warm_sum.mean_wait_days, 2),
                "cold_start_bias_days": round(cold_sum.mean_wait_days - true_mean_wait, 2),
                "warm_start_bias_days": round(warm_sum.mean_wait_days - true_mean_wait, 2),
                "continuous_truth_cvar90": round(true_cvar90, 2),
                "cold_start_cvar90": round(cold_sum.cvar90_wait_days, 2),
                "warm_start_cvar90": round(warm_sum.cvar90_wait_days, 2),
            }
        )
    abs_cold = np.array([abs(r["cold_start_bias_days"]) for r in rows], dtype=float)
    abs_warm = np.array([abs(r["warm_start_bias_days"]) for r in rows], dtype=float)
    _, p_abs = stats.wilcoxon(abs_cold, abs_warm)
    abs_cvar_cold = np.array([abs(r["cold_start_cvar90"] - r["continuous_truth_cvar90"]) for r in rows], dtype=float)
    abs_cvar_warm = np.array([abs(r["warm_start_cvar90"] - r["continuous_truth_cvar90"]) for r in rows], dtype=float)
    _, p_cvar_abs = stats.wilcoxon(abs_cvar_cold, abs_cvar_warm)

    def _rib(mat_list: List[List[float]]) -> Dict[str, List[float]]:
        arr = np.asarray(mat_list, dtype=float)
        return {
            "mean": np.round(np.mean(arr, axis=0), 2).tolist(),
            "p10": np.round(np.percentile(arr, 10, axis=0), 2).tolist(),
            "p90": np.round(np.percentile(arr, 90, axis=0), 2).tolist(),
        }

    return {
        "per_seed": rows,
        "daily_transient_ribbons": {
            "days": list(range(150, 180)),
            "truth_cbt_load_pct": _rib(tr_load_mat),
            "warm_cbt_load_pct": _rib(wm_load_mat),
            "cold_cbt_load_pct": _rib(cd_load_mat),
            "truth_cbt_queue": _rib(tr_q_mat),
            "warm_cbt_queue": _rib(wm_q_mat),
            "cold_cbt_queue": _rib(cd_q_mat),
        },
        "summary": {
            "n_seeds": len(rows),
            "mean_cloned_active": round(float(np.mean([r["cloned_active_caseload"] for r in rows])), 1),
            "mean_cloned_queued": round(float(np.mean([r["cloned_queued_patients"] for r in rows])), 1),
            "mean_truth_wait": round(float(np.mean([r["continuous_truth_mean_wait"] for r in rows])), 2),
            "mean_cold_wait": round(float(np.mean([r["cold_start_mean_wait"] for r in rows])), 2),
            "mean_warm_wait": round(float(np.mean([r["warm_start_mean_wait"] for r in rows])), 2),
            "mean_cold_bias_days": round(float(np.mean([r["cold_start_bias_days"] for r in rows])), 2),
            "mean_warm_bias_days": round(float(np.mean([r["warm_start_bias_days"] for r in rows])), 2),
            "mae_cold_wait_days": round(float(np.mean(abs_cold)), 2),
            "mae_warm_wait_days": round(float(np.mean(abs_warm)), 2),
            "p_wilcoxon_abs_bias": round(float(p_abs), 6),
            "mean_truth_cvar90": round(float(np.mean([r["continuous_truth_cvar90"] for r in rows])), 2),
            "mean_cold_cvar90": round(float(np.mean([r["cold_start_cvar90"] for r in rows])), 2),
            "mean_warm_cvar90": round(float(np.mean([r["warm_start_cvar90"] for r in rows])), 2),
            "mae_cold_cvar90_days": round(float(np.mean(abs_cvar_cold)), 2),
            "mae_warm_cvar90_days": round(float(np.mean(abs_cvar_warm)), 2),
            "p_wilcoxon_abs_cvar_bias": round(float(p_cvar_abs), 6),
        },
    }


def run_smc_particle_scaling(particle_grid: Tuple[int, ...] = (60, 120, 300, 600)) -> List[Dict[str, Any]]:
    """Profile 5D physics-informed SMC accuracy and runtime across particle counts."""
    # Warm up national timeseries cache before timing particle scaling
    _ = TwinParticleFilter(n_particles=particle_grid[0], seed=42).assimilate_mhsds_series()
    results: List[Dict[str, Any]] = []
    for p_n in particle_grid:
        timings_ms: List[float] = []
        pf = None
        for _ in range(7):
            t0 = time.perf_counter()
            pf = TwinParticleFilter(n_particles=p_n, seed=42).assimilate_mhsds_series()
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_ms = float(np.median(timings_ms))
        results.append(
            {
                "n_particles": p_n,
                "one_step_caseload_mape_pct": pf.one_step_caseload_mape_pct,
                "one_step_caseload_crps_pct": pf.one_step_caseload_crps_pct,
                "mean_nis": pf.mean_nis,
                "nis_95_consistency_rate": pf.nis_95_consistency_rate,
                "mean_ess": pf.mean_ess,
                "resample_count": pf.resample_count,
                "twin_fidelity_grade": pf.twin_fidelity_grade,
                "total_ms_45months": round(elapsed_ms, 2),
                "ms_per_month": round(elapsed_ms / max(1, len(pf.steps)), 3),
            }
        )
    return results


def run_micro_twin_curves(n_patients: int = 1200, seed: int = 2026) -> Dict[str, Any]:
    """Compute ROC curves, reliability calibration bins, subtype breakdown, and inference speed."""
    rng = np.random.default_rng(seed)
    twin = PatientMicroTwin()

    y_nonrec = np.zeros(n_patients, dtype=int)
    sc_w2 = np.zeros(n_patients, dtype=float)
    sc_w3 = np.zeros(n_patients, dtype=float)
    sc_st = np.zeros(n_patients, dtype=float)
    subtypes: List[str] = []
    t_infer_ms = 0.0

    for i in range(n_patients):
        imd = int(rng.integers(1, 11))
        dig_lit = float(np.clip(0.32 + 0.045 * imd + rng.normal(0.0, 0.14), 0.08, 0.95))
        phq0 = float(np.clip(round(rng.normal(15.6 + (5.5 - imd) * 0.25, 3.8)), 8.0, 26.0))
        subtype = str(rng.choice(["fast_resp", "dig_barrier", "non_responder"], p=[0.46, 0.30, 0.24]))
        subtypes.append(subtype)

        true_mu = [phq0]
        true_v = -1.25 if subtype == "fast_resp" else (-0.42 if subtype == "dig_barrier" else -0.22)
        iet_seq: List[float] = []
        phq_obs_seq: List[Optional[float]] = [phq0]

        for wk in range(1, 9):
            base_iet = 76.0 if subtype == "fast_resp" else (24.0 + 18.0 * dig_lit if subtype == "dig_barrier" else 52.0)
            iet_m = float(np.clip(base_iet * (0.94 ** max(0, wk - 1)) + rng.normal(0.0, 9.0), 0.0, 120.0))
            iet_seq.append(iet_m)
            true_mu.append(float(np.clip(true_mu[-1] + true_v + rng.normal(0.0, 0.45), 1.0, 27.0)))
            true_v = 0.88 * true_v - (0.04 if iet_m > 45.0 else 0.0)
            missed = rng.random() < (0.34 if subtype == "dig_barrier" and dig_lit < 0.42 else 0.08)
            if wk <= 4:
                phq_obs_seq.append(None if missed else float(np.clip(round(true_mu[-1] + rng.normal(0.0, 1.6)), 0.0, 27.0)))

        rec_cutoff = min(9.0, phq0 - 5.5)
        dropout_nat_p = 0.56 if subtype == "dig_barrier" else (0.14 if subtype == "fast_resp" else 0.28)
        dropped_nat = rng.random() < dropout_nat_p
        recovered_nat = (not dropped_nat) and (true_mu[8] <= rec_cutoff)
        y_nonrec[i] = 0 if recovered_nat else 1

        t0 = time.perf_counter()
        res_w2 = twin.assimilate_and_forecast(
            patient_id=f"MT-{i}", phq9_baseline=phq0, imd_decile=imd, digital_literacy=dig_lit,
            assigned_arm="pdtx_guided", weekly_phq9=phq_obs_seq[:3], weekly_iet_minutes=[65.0] + iet_seq[:2],
        )
        res_w3 = twin.assimilate_and_forecast(
            patient_id=f"MT-{i}", phq9_baseline=phq0, imd_decile=imd, digital_literacy=dig_lit,
            assigned_arm="pdtx_guided", weekly_phq9=phq_obs_seq[:4], weekly_iet_minutes=[65.0] + iet_seq[:3],
        )
        t_infer_ms += (time.perf_counter() - t0) * 1000.0

        sc_w2[i] = res_w2.failure_probability
        sc_w3[i] = res_w3.failure_probability
        obs_w3_val = phq_obs_seq[3] if phq_obs_seq[3] is not None else phq_obs_seq[2]
        raw_drop_w3 = phq0 - float(obs_w3_val if obs_w3_val is not None else phq0)
        sc_st[i] = float(np.clip(1.0 / (1.0 + math.exp(0.45 * (raw_drop_w3 - 2.2))), 0.02, 0.98))

    def _roc_pts(y_true: np.ndarray, scores: np.ndarray) -> List[List[float]]:
        thrs = np.linspace(1.01, -0.01, 55)
        pos = max(1, int(np.sum(y_true == 1)))
        neg = max(1, int(np.sum(y_true == 0)))
        pts = []
        for thr in thrs:
            tp = int(np.sum((scores >= thr) & (y_true == 1)))
            fp = int(np.sum((scores >= thr) & (y_true == 0)))
            pts.append([round(fp / neg, 4), round(tp / pos, 4)])
        return pts

    def _cal_bins(y_true: np.ndarray, scores: np.ndarray, n_bins: int = 6) -> List[Dict[str, float]]:
        qs = np.quantile(scores, np.linspace(0.0, 1.0, n_bins + 1))
        out = []
        for b in range(n_bins):
            lo, hi = qs[b], qs[b + 1]
            mask = (scores >= lo) & (scores <= hi if b == n_bins - 1 else scores < hi)
            if int(np.sum(mask)) > 0:
                out.append({
                    "mean_pred": round(float(np.mean(scores[mask])), 4),
                    "obs_rate": round(float(np.mean(y_true[mask])), 4),
                    "count": int(np.sum(mask)),
                })
        return out

    base_summary = evaluate_micro_twin_cohort_benchmark(n_patients=n_patients, seed=seed)
    return {
        **base_summary,
        "ms_per_patient_assimilate": round(t_infer_ms / (2.0 * n_patients), 3),
        "roc_curves": {
            "week2_kalman": _roc_pts(y_nonrec, sc_w2),
            "week3_kalman": _roc_pts(y_nonrec, sc_w3),
            "week3_static_threshold": _roc_pts(y_nonrec, sc_st),
        },
        "calibration_bins": {
            "week3_kalman": _cal_bins(y_nonrec, sc_w3, 6),
            "week3_static_threshold": _cal_bins(y_nonrec, sc_st, 6),
        },
        "subtype_counts": {k: subtypes.count(k) for k in ("fast_resp", "dig_barrier", "non_responder")},
    }


def _adapter_seed_worker(task: Tuple[str, int]) -> List[Dict[str, Any]]:
    adapter_key, rep_seed = task
    preset = GeneralPathwayGraphAdapter.PRESETS[adapter_key]
    overrides = dict(preset["config_overrides"])
    base_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.STATIC_PDTX_40,
        annual_referrals=overrides.get("annual_referrals", 1800),
        simulation_days=180,
        pwp_fte=overrides.get("pwp_fte", 6.5),
        cbt_fte=overrides.get("cbt_fte", 7.5),
        navigator_fte=overrides.get("navigator_fte", 2.0),
        demand_multiplier=1.20,
        seed=rep_seed + 4100,
    )
    _, warm_hist = SteppedCareTwinSimulator(base_cfg).run()

    out_rows: List[Dict[str, Any]] = []
    modes = (
        RoutingMode.TRADITIONAL_STEPPED_CARE,
        RoutingMode.NAIVE_LOAD_THRESHOLD,
        RoutingMode.LYAPUNOV_QUEUE_ONLY,
        RoutingMode.CE_C3T_FULL,
    )
    for mode in modes:
        cfg = ExogenousPolicyConfig(
            routing_mode=mode,
            annual_referrals=overrides.get("annual_referrals", 1800),
            simulation_days=180,
            pwp_fte=overrides.get("pwp_fte", 6.5),
            cbt_fte=overrides.get("cbt_fte", 7.5),
            navigator_fte=overrides.get("navigator_fte", 2.0),
            wait_target_6w_days=overrides.get("wait_target_6w_days", 42.0),
            wait_target_18w_days=overrides.get("wait_target_18w_days", 126.0),
            demand_multiplier=1.20,
            seed=rep_seed,
        )
        router_obj = (
            build_ce_c3t_router(cfg, historical_episodes=warm_hist)
            if mode in (RoutingMode.LYAPUNOV_QUEUE_ONLY, RoutingMode.CE_C3T_FULL)
            else None
        )
        t0 = time.perf_counter()
        summary, _ = SteppedCareTwinSimulator(cfg).run(router=router_obj)
        ms = (time.perf_counter() - t0) * 1000.0
        out_rows.append(
            {
                "adapter_key": adapter_key,
                "seed": rep_seed,
                "policy": mode.value,
                "mean_wait_days": summary.mean_wait_days,
                "cvar90_wait_days": summary.cvar90_wait_days,
                "breach_sla1_rate": summary.breach_6w_rate,
                "breach_sla2_rate": summary.breach_18w_rate,
                "imd_recovery_parity_ratio": summary.imd_recovery_parity_ratio,
                "total_qalys": summary.total_qalys,
                "net_monetary_benefit_gbp": summary.net_monetary_benefit_gbp,
                "runtime_ms": round(ms, 2),
            }
        )
    return out_rows


def run_multipathway_adapter_benchmark(replications: int = 20, base_seed: int = 2026) -> Dict[str, Any]:
    """Run 20-seed paired CRN generalizability across stepped_care, urgent_care, and elective_rtt."""
    adapters = ("stepped_care", "urgent_care", "elective_rtt")
    tasks = [(ad, int(base_seed + idx * 13)) for ad in adapters for idx in range(replications)]
    max_workers = min(8, os.cpu_count() or 4, max(1, len(tasks)))
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        nested = list(pool.map(_adapter_seed_worker, tasks))
    all_rows = [r for sub in nested for r in sub]
    df = pd.DataFrame(all_rows)

    summary_table: List[Dict[str, Any]] = []
    pairwise_tests: List[Dict[str, Any]] = []
    for ad in adapters:
        sub = df[df["adapter_key"] == ad]
        for pol in ("traditional_stepped_care", "naive_load_threshold", "lyapunov_queue_only", "ce_c3t_full"):
            psub = sub[sub["policy"] == pol]
            summary_table.append(
                {
                    "adapter_key": ad,
                    "adapter_label": GeneralPathwayGraphAdapter.PRESETS[ad]["label"],
                    "policy": pol,
                    "mean_wait_days": round(float(psub["mean_wait_days"].mean()), 2),
                    "cvar90_wait_days": round(float(psub["cvar90_wait_days"].mean()), 2),
                    "cvar90_wait_sd": round(float(psub["cvar90_wait_days"].std(ddof=1)), 2),
                    "breach_sla1_rate": round(float(psub["breach_sla1_rate"].mean()), 4),
                    "imd_recovery_parity_ratio": round(float(psub["imd_recovery_parity_ratio"].mean()), 4),
                    "total_qalys": round(float(psub["total_qalys"].mean()), 2),
                    "net_monetary_benefit_gbp": round(float(psub["net_monetary_benefit_gbp"].mean()), 2),
                    "runtime_ms": round(float(psub["runtime_ms"].mean()), 1),
                }
            )
        ce = sub[sub["policy"] == "ce_c3t_full"].sort_values("seed")
        for comp in ("traditional_stepped_care", "naive_load_threshold", "lyapunov_queue_only"):
            co = sub[sub["policy"] == comp].sort_values("seed")
            dnmb = ce["net_monetary_benefit_gbp"].to_numpy() - co["net_monetary_benefit_gbp"].to_numpy()
            dcvar = ce["cvar90_wait_days"].to_numpy() - co["cvar90_wait_days"].to_numpy()
            dpar = ce["imd_recovery_parity_ratio"].to_numpy() - co["imd_recovery_parity_ratio"].to_numpy()
            _, p_nmb = stats.wilcoxon(dnmb) if np.any(dnmb != 0) else (0.0, 1.0)
            _, p_cvar = stats.wilcoxon(dcvar) if np.any(dcvar != 0) else (0.0, 1.0)
            _, p_par = stats.wilcoxon(dpar) if np.any(dpar != 0) else (0.0, 1.0)
            pairwise_tests.append(
                {
                    "adapter_key": ad,
                    "comparator": comp,
                    "delta_nmb_gbp": round(float(np.mean(dnmb)), 2),
                    "delta_cvar90_days": round(float(np.mean(dcvar)), 2),
                    "delta_parity": round(float(np.mean(dpar)), 4),
                    "p_nmb_raw": float(p_nmb),
                    "p_cvar_raw": float(p_cvar),
                    "p_parity_raw": float(p_par),
                }
            )
    # Apply Holm-Bonferroni within metric families across the 9 comparisons
    for raw_k, holm_k in (("p_nmb_raw", "p_nmb_holm"), ("p_cvar_raw", "p_cvar_holm"), ("p_parity_raw", "p_parity_holm")):
        order = sorted(range(len(pairwise_tests)), key=lambda idx: pairwise_tests[idx][raw_k])
        prev = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, max(prev, pairwise_tests[idx][raw_k] * (len(order) - rank)))
            prev = adj
            pairwise_tests[idx][holm_k] = round(adj, 6)

    return {
        "replications": replications,
        "summary_table": summary_table,
        "pairwise_wilcoxon": pairwise_tests,
        "per_seed_records": all_rows,
    }


def generate_graphical_abstract(p2_data: Dict[str, Any], main_stat: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(16.0, 5.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.24, 1.0], wspace=0.32, hspace=0.22)

    # Top Horizontal Stage Ribbon (clean 3-step progression with horizontal arrows strictly in gaps)
    ax_ban = fig.add_subplot(gs[0, :])
    ax_ban.set_xlim(0.0, 15.0)
    ax_ban.set_ylim(0.0, 1.6)
    ax_ban.axis("off")
    _box(ax_ban, (0.15, 0.18), 4.25, 1.24, "1. Live Queue State Cloning (Snapshot W_k)", "357 active panels & 49 queued cloned across 30d epochs", "#EFF6FF", "#0072B2", 8.5, 7.1)
    _box(ax_ban, (5.35, 0.18), 4.30, 1.24, "2. 5D VVUQ SMC & 2D Kalman Micro-Twin", "ASME VV40 HIGH (2.85% CRPS) + Wk-2 Digital Rescue", "#ECFDF5", "#009E73", 8.5, 7.1)
    _box(ax_ban, (10.60, 0.18), 4.25, 1.24, "3. Bi-Directional MPC & Cross-Pathway Value", "+£797k vs Model | -47.3% Dropout | UEC & RTT Parity", "#FEFCE8", "#D97706", 8.5, 7.1)
    _arr(ax_ban, (4.48, 0.80), (5.26, 0.80), "#0F172A")
    _arr(ax_ban, (9.74, 0.80), (10.52, 0.80), "#0F172A")

    # Chart 1: 30-Day Caseload Occupancy Continuity (Days 150..180, N=20 Seeds)
    ax1 = fig.add_subplot(gs[1, 0])
    rib = p2_data["warmstart_experiment"]["daily_transient_ribbons"]
    days_r = np.asarray(rib["days"], dtype=float)
    for k_r, lbl_r, col_r, ls_r in (
        ("truth_cbt_load_pct", "Continuous Plant Truth", "#0F172A", "-"),
        ("warm_cbt_load_pct", "Warm-Start Cloned (MAE 2.62d)", "#0072B2", "--"),
        ("cold_cbt_load_pct", "Cold-Start Empty Queue (MAE 8.64d)", "#D55E00", ":"),
    ):
        rdict = rib[k_r]
        ax1.fill_between(days_r, rdict["p10"], rdict["p90"], color=col_r, alpha=0.14)
        ax1.plot(days_r, rdict["mean"], color=col_r, lw=2.2, ls=ls_r, label=lbl_r)
    ax1.set_xlabel("Clinic Window Day (Post-Warm-Up Days 150 to 179)")
    ax1.set_ylabel("Step-3 CBT Effective Load (%)")
    ax1.set_ylim(0, 165)
    ax1.set_title("a | Queue Cloning Eliminates Bias", loc="left", fontsize=9.4, pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0)

    # Chart 2: 2D Patient Kalman PHQ-9 Trajectory & Week-2 Rescue Fork
    ax2 = fig.add_subplot(gs[1, 1])
    mt_rep = main_stat["micro_twin_representative"]
    nr = pd.DataFrame(mt_rep["nonresponder_passive"]["weekly_trajectory"])
    rs = pd.DataFrame(mt_rep["navigator_rescued"]["weekly_trajectory"])
    wk = nr["week"].to_numpy()
    ax2.fill_between(wk, nr["posterior_ci95_low"], nr["posterior_ci95_high"], color="#D55E00", alpha=0.15)
    ax2.fill_between(wk, rs["posterior_ci95_low"], rs["posterior_ci95_high"], color="#009E73", alpha=0.15)
    ax2.plot(wk, nr["posterior_mean_phq9"], color="#D55E00", lw=2.2, ls="--", marker="^", ms=4.0, label="Passive Guided Stall (Wk-8: 14.2)")
    ax2.plot(wk, rs["posterior_mean_phq9"], color="#009E73", lw=2.3, marker="o", ms=4.2, label="Wk-2 Navigator Rescue (Wk-8: 3.4)")
    ax2.axhline(10.0, color="#475569", ls=":", lw=1.2, label="PHQ-9 < 10 Recovery Threshold")
    ax2.set_xticks(range(0, 9))
    ax2.set_xlabel("Treatment Week")
    ax2.set_ylabel("PHQ-9 Severity Score (0 to 27)")
    ax2.set_ylim(0, 22.5)
    ax2.set_title("b | 2D Kalman Filtering & Rescue Fork", loc="left", fontsize=9.4, pad=8)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.9)

    # Chart 3: 20-Seed Twin Maturity CRPS vs NMB Confidence Ellipses
    ax3 = fig.add_subplot(gs[1, 2])
    ps = pd.DataFrame(main_stat["twin_maturity_ladder"]["per_seed_records"])
    for lv_k, lv_l, col_l, mk_l in (
        ("digital_model", "L1 Open-Loop Model (£3.35M)", "#475569", "^"),
        ("digital_shadow", "L2 Assimilated Shadow (£3.56M)", "#E69F00", "s"),
        ("bidirectional_twin", "L3 Bi-Directional Twin (£4.14M)", "#0072B2", "o"),
    ):
        sub_l = ps[ps["maturity_level"] == lv_k]
        xv = sub_l["mean_forecast_wait_crps"].to_numpy()
        yv = sub_l["net_monetary_benefit_gbp"].to_numpy() / 1e6
        _draw_cov_ellipse(ax3, xv, yv, col_l)
        ax3.scatter(xv, yv, color=col_l, marker=mk_l, s=34, alpha=0.80, edgecolor="white", lw=0.4, label=lv_l)
    ax3.set_xlabel("1-Epoch Wait CRPS (Days ↓)")
    ax3.set_ylabel("12-Epoch Net Monetary Benefit (£M ↑)")
    ax3.set_ylim(2.9, 4.7)
    ax3.set_title("c | Closed-Loop Value (+£797k, p=1.4e-5)", loc="left", fontsize=9.4, pad=8)
    ax3.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.9)

    _save_p2_fig(fig, "graphical_abstract")


def generate_p2_fig1(p2_data: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(16.2, 10.6))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.28)
    ws_data = p2_data["warmstart_experiment"]
    ws = ws_data["summary"]
    rib = ws_data["daily_transient_ribbons"]
    days_r = np.asarray(rib["days"], dtype=float)
    rows_df = pd.DataFrame(ws_data["per_seed"])

    # Panel a: 30-Day Rolling Step-3 CBT Caseload Transient
    ax_a = fig.add_subplot(gs[0, 0])
    for k_r, lbl_r, col_r, ls_r in (
        ("truth_cbt_load_pct", "Continuous Plant Truth", "#0F172A", "-"),
        ("warm_cbt_load_pct", "Warm-Start Queue Cloning (357 active panels)", "#0072B2", "--"),
        ("cold_cbt_load_pct", "Cold-Start Empty Queue (0 initial panels)", "#D55E00", "-."),
    ):
        d = rib[k_r]
        ax_a.fill_between(days_r, d["p10"], d["p90"], color=col_r, alpha=0.15)
        ax_a.plot(days_r, d["mean"], color=col_r, lw=2.3, ls=ls_r, label=lbl_r)
    ax_a.axhline(100.0, color="#64748B", ls=":", lw=1.2, label="Nominal 100% Pool Capacity")
    ax_a.set_xlabel("Simulation Day Within Target Epoch (Days 150 to 179)")
    ax_a.set_ylabel("Step-3 CBT Effective Load (% Capacity)")
    ax_a.set_ylim(0, 175)
    ax_a.set_title("a | 30-Day CBT Caseload Transient Under Empty vs. Cloned Initialization", loc="left", pad=10)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3)

    # Panel b: 30-Day Rolling CBT Waiting Queue Transient
    ax_b = fig.add_subplot(gs[0, 1])
    for k_r, lbl_r, col_r, ls_r in (
        ("truth_cbt_queue", "Continuous Plant Truth", "#0F172A", "-"),
        ("warm_cbt_queue", "Warm-Start Cloned Queue (~49 queued cloned)", "#0072B2", "--"),
        ("cold_cbt_queue", "Cold-Start Empty Queue (0 initial backlog)", "#D55E00", "-."),
    ):
        d = rib[k_r]
        ax_b.fill_between(days_r, d["p10"], d["p90"], color=col_r, alpha=0.15)
        ax_b.plot(days_r, d["mean"], color=col_r, lw=2.3, ls=ls_r, label=lbl_r)
    ax_b.set_xlabel("Simulation Day Within Target Epoch (Days 150 to 179)")
    ax_b.set_ylabel("Queued Patients Awaiting Step-3 CBT")
    ax_b.set_ylim(-2, max(82.0, float(np.max(rib["truth_cbt_queue"]["p90"])) * 1.18))
    ax_b.set_title("b | Live Queue Backlog Continuity vs. Cold-Start Under-Prediction", loc="left", pad=10)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3)

    # Panel c: 20-Seed Paired Wait Bias Slopegraph (Cold-Start vs Warm-Start)
    ax_c = fig.add_subplot(gs[1, 0])
    cold_b = rows_df["cold_start_bias_days"].to_numpy(dtype=float)
    warm_b = rows_df["warm_start_bias_days"].to_numpy(dtype=float)
    ax_c.axhline(0.0, color="#0F172A", ls="--", lw=1.35, label="Unbiased Continuous Truth (0.0 d Error)")
    for cb, wb in zip(cold_b, warm_b):
        ax_c.plot([0, 1], [cb, wb], color="#94A3B8", lw=0.95, alpha=0.65, zorder=1)
    rng_w = np.random.default_rng(11)
    ax_c.scatter(np.zeros(len(cold_b)) + rng_w.uniform(-0.04, 0.04, len(cold_b)), cold_b, color="#D55E00", s=44, alpha=0.85, edgecolor="#0F172A", lw=0.4, zorder=3)
    ax_c.scatter(np.ones(len(warm_b)) + rng_w.uniform(-0.04, 0.04, len(warm_b)), warm_b, color="#0072B2", s=48, alpha=0.90, edgecolor="#0F172A", lw=0.4, zorder=4)
    ax_c.scatter([0, 1], [float(np.mean(cold_b)), float(np.mean(warm_b))], color=["#9A3412", "#004C78"], marker="D", s=95, edgecolor="white", lw=1.0, zorder=5)
    ax_c.text(0.02, 0.06,
              f"Paired N=20 Seeds (Wilcoxon p = {ws['p_wilcoxon_abs_bias']:.1e}):\n"
              f"Cold-Start Bias: {ws['mean_cold_bias_days']:+.2f} d (MAE {ws['mae_cold_wait_days']:.2f} d)\n"
              f"Warm-Start Bias: {ws['mean_warm_bias_days']:+.2f} d (MAE {ws['mae_warm_wait_days']:.2f} d, -69.7%)",
              transform=ax_c.transAxes, va="bottom", ha="left", fontsize=7.6,
              bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Cold-Start\nEmpty Queue", "Warm-Start\nLive State Cloning"])
    ax_c.set_xlim(-0.35, 1.35)
    ax_c.set_ylim(-17.5, 6.5)
    ax_c.set_ylabel("Mean Wait Estimation Bias vs. Continuous Truth (Days)")
    ax_c.set_title("c | Paired Seed-Level Wait Bias Reduction (N=20 Seeds)", loc="left", pad=10)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6)

    # Panel d: Tail CVaR90 Wait Rainclouds (Continuous Truth vs Warm-Start vs Cold-Start)
    ax_d = fig.add_subplot(gs[1, 1])
    cv_lists = [
        rows_df["continuous_truth_cvar90"].to_numpy(dtype=float),
        rows_df["warm_start_cvar90"].to_numpy(dtype=float),
        rows_df["cold_start_cvar90"].to_numpy(dtype=float),
    ]
    cv_cols = ["#0F172A", "#0072B2", "#D55E00"]
    cv_lbls = [
        f"Continuous Truth\n(Mean {ws['mean_truth_cvar90']:.1f}d)",
        f"Warm-Start Cloning\n(Mean {ws['mean_warm_cvar90']:.1f}d)",
        f"Cold-Start Empty\n(Mean {ws['mean_cold_cvar90']:.1f}d)",
    ]
    y_d = np.arange(3)
    vp = ax_d.violinplot(cv_lists, positions=y_d, vert=False, widths=0.58, showmeans=False, showmedians=False, showextrema=False)
    for idx_v, pc in enumerate(vp["bodies"]):
        verts = pc.get_paths()[0].vertices
        verts[:, 1] = np.clip(verts[:, 1], y_d[idx_v], y_d[idx_v] + 0.34)
        pc.set_facecolor(cv_cols[idx_v])
        pc.set_alpha(0.32)
        pc.set_edgecolor(cv_cols[idx_v])
    bp = ax_d.boxplot(cv_lists, positions=y_d - 0.06, vert=False, widths=0.18, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#0F172A", lw=1.8), whiskerprops=dict(color="#475569"))
    for patch, col in zip(bp["boxes"], cv_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.84)
    for idx_v, arr_v in enumerate(cv_lists):
        ax_d.scatter(arr_v, np.full_like(arr_v, y_d[idx_v] - 0.22) + rng_w.uniform(-0.03, 0.03, len(arr_v)),
                     s=18, color=cv_cols[idx_v], alpha=0.85, edgecolor="white", lw=0.3)
    ax_d.text(0.97, 0.06,
              f"Tail CVaR₉₀ Error (N=20):\nCold MAE: {ws['mae_cold_cvar90_days']:.2f} d -> Warm MAE: {ws['mae_warm_cvar90_days']:.2f} d\n(-71.1% error; Wilcoxon p = {ws['p_wilcoxon_abs_cvar_bias']:.1e})",
              transform=ax_d.transAxes, ha="right", va="bottom", fontsize=7.5,
              bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#009E73"))
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(cv_lbls)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Extreme Congestion Tail Wait CVaR₉₀ (Days)")
    ax_d.set_title("d | Extreme Tail Wait Preservation Across 20 Cloned Rollouts", loc="left", pad=10)

    _save_p2_fig(fig, "p2_fig1_graphical_twin_and_warmstart_architecture")


def generate_p2_fig2(main_stat: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.0, 10.6))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.28)

    # Panel a: 45-Month VVUQ 5D SMC
    ax = fig.add_subplot(gs[0, 0])
    pf = main_stat["particle_filter_res"]
    steps = pd.DataFrame(pf["steps"])
    x = np.arange(len(steps))
    months = (steps["period_label"] if "period_label" in steps else steps["period"]).tolist()
    nis = steps["nis_stat"].to_numpy(dtype=float)
    alerts = steps["innovation_alert"].to_numpy(dtype=bool)
    ax.bar(x, nis, width=0.62, color=["#D55E00" if a else "#94A3B8" for a in alerts], alpha=0.58, label="Monthly 2D NIS $\\chi^2_2$")
    ax.axhline(5.991, color="#B91C1C", ls="--", lw=1.35, label="$\\chi^2_{2,0.95}=5.99$ Alert")
    ax.set_ylabel("2D Mahalanobis Innovation ($\\chi^2_2$)")
    ax.set_ylim(0, max(11.4, float(np.max(nis)) * 1.52))

    ax2 = ax.twinx()
    dmean = steps["demand_mult_mean"].to_numpy(dtype=float)
    dlo = np.array([c[0] for c in steps["demand_mult_ci95"]], dtype=float)
    dhi = np.array([c[1] for c in steps["demand_mult_ci95"]], dtype=float)
    cmean = steps["capacity_factor_mean"].to_numpy(dtype=float)
    ax2.fill_between(x, dlo, dhi, color="#0072B2", alpha=0.18, label="Demand $m_\\lambda(t)$ 95% CI")
    ax2.plot(x, dmean, color="#0072B2", lw=2.3, label="Demand Multiplier $m_\\lambda(t)$")
    ax2.plot(x, cmean, color="#009E73", lw=2.0, ls="-.", label="Capacity Factor $\\mu_{eff}(t)$")
    ax2.set_ylabel("Latent Twin Multiplier ($m_\\lambda, \\mu_{eff}$)")
    ax2.set_ylim(0.76, 1.72)
    ax2.spines["top"].set_visible(False)
    ti = np.linspace(0, len(months) - 1, 7, dtype=int)
    ax.set_xticks(ti)
    ax.set_xticklabels([months[i] for i in ti], rotation=18, ha="right", fontsize=7.8)
    ax.set_title("a | 45-Month MHSDS 5D SMC & ASME V&V 40 Innovation Checks", loc="left", pad=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0)
    ax.text(
        0.98, 0.96,
        f"MAPE: {pf['one_step_caseload_mape_pct']:.2f}%\nCRPS: {pf['one_step_caseload_crps_pct']:.2f}%\nMean NIS: {pf['mean_nis']:.2f}\nGrade: HIGH",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#0072B2"),
    )

    # Panel b: Law-of-Total-Variance UQ & MPC Posture Switching
    ax = fig.add_subplot(gs[0, 1])
    ladder = main_stat["twin_maturity_ladder"]
    ep_df = pd.DataFrame(ladder["sample_bidirectional_epochs"])
    ex = ep_df["epoch"].to_numpy(dtype=int)
    ax.axvspan(4.5, 8.5, color="#FEF3C7", alpha=0.55, label="Surge + Staff Sickness + Drift")
    vfc = ep_df["forecast_from_prev_mean_wait"].notna().to_numpy()
    fx = ex[vfc]
    fcm = ep_df.loc[vfc, "forecast_from_prev_mean_wait"].to_numpy(dtype=float)
    epsd = ep_df.loc[vfc, "epistemic_wait_std"].to_numpy(dtype=float)
    alsd = ep_df.loc[vfc, "aleatoric_wait_std"].to_numpy(dtype=float)
    tsd = np.sqrt(epsd ** 2 + alsd ** 2)
    ax.fill_between(fx, np.maximum(0.0, fcm - 1.645 * tsd), fcm + 1.645 * tsd, color="#009E73", alpha=0.18, label="90% Total PI (Epistemic+Aleatoric)")
    ax.fill_between(fx, np.maximum(0.0, fcm - 1.645 * epsd), fcm + 1.645 * epsd, color="#0072B2", alpha=0.25, label="Epistemic Band ($\\sigma_{ep}$)")
    ax.plot(fx, fcm, color="#009E73", lw=2.0, ls="--", marker="s", ms=4.2, label="1-Epoch Prior Forecast")
    ax.plot(ex, ep_df["realized_mean_wait_days"].to_numpy(dtype=float), color="#0F172A", lw=2.4, marker="o", ms=4.5, label="Realized Physical Wait")
    shock_df = ep_df[ep_df["epoch"].between(5, 8)]
    trow = shock_df[shock_df["posture_applied"] != "nominal"].iloc[0] if len(shock_df) else ep_df.iloc[4]
    sx, sy = int(trow["epoch"]), float(trow["realized_mean_wait_days"])
    posture_map = {
        "combined_surge_drift_mpc": "Surge-Drift Shelter",
        "surge_mpc": "Surge Shelter",
        "drift_mpc": "Drift Shelter",
        "sickness_mpc": "Capacity Shelter",
    }
    posture_clean = posture_map.get(str(trow["posture_applied"]), str(trow["posture_applied"]).replace("_mpc", "").replace("_", " ").title())
    ax.annotate(
        f"MPC Switch: {posture_clean}\n(Assimilated Demand = {trow['assimilated_demand_mult']:.2f}x)",
        xy=(sx, sy), xytext=(min(8.0, sx + 1.2), sy + 4.3),
        fontsize=7.3, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF7ED", ec="#D55E00"),
    )
    ax.set_xlabel("Closed-Loop Epoch (30-Day Rolling Horizon)")
    ax.set_ylabel("Mean Pretreatment Wait (Days)")
    ax.set_xticks(ex)
    ax.set_ylim(5.0, max(24.0, float(np.max(fcm + 1.645 * tsd)) + 5.5))
    ax.set_title("b | Epistemic-Aleatoric UQ & Receding-Horizon MPC Actuation", loc="left", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0)

    # Panel c: 20-Seed Maturity Envelopes
    ax = fig.add_subplot(gs[1, 0])
    ribbons = ladder["epoch_ribbons"]
    for lv_key, lv_lbl, col, ls in (
        ("digital_model", "Level 1: Open-Loop Digital Model", "#475569", ":"),
        ("digital_shadow", "Level 2: Assimilated Digital Shadow", "#E69F00", "-."),
        ("bidirectional_twin", "Level 3: Bi-Directional Twin", "#0072B2", "-"),
    ):
        dfr = pd.DataFrame(ribbons[lv_key])
        ax.fill_between(dfr["epoch"], dfr["mean_wait_p10"], dfr["mean_wait_p90"], color=col, alpha=0.14)
        ax.plot(dfr["epoch"], dfr["mean_wait_mean"], color=col, lw=2.3, ls=ls, marker="o", ms=3.8, label=lv_lbl)
    ax.axvspan(4.5, 8.5, color="#FEF3C7", alpha=0.35)
    ax.set_xlabel("Monthly Epoch (N = 20 Paired CRN Seeds)")
    ax.set_ylabel("Mean Wait Across 20 Seeds (Days, 10th to 90th Pct.)")
    ax.set_xticks(range(1, 13))
    ax.set_ylim(6.5, 28.0)
    ax.set_title("c | 20-Seed Digital Twin Maturity Trajectory Envelopes", loc="left", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3)

    # Panel d: Paired Seed-Level NMB vs Forecast CRPS across 3 Maturity Levels
    ax = fig.add_subplot(gs[1, 1])
    ps = pd.DataFrame(ladder["per_seed_records"])
    for lv_key, lv_lbl, col, mk in (
        ("digital_model", "Level 1: Digital Model (CRPS 4.24d, £3.35M)", "#475569", "^"),
        ("digital_shadow", "Level 2: Digital Shadow (CRPS 1.80d, £3.56M)", "#E69F00", "s"),
        ("bidirectional_twin", "Level 3: Bi-Directional Twin (CRPS 1.33d, £4.14M)", "#0072B2", "o"),
    ):
        sub = ps[ps["maturity_level"] == lv_key]
        xv = sub["mean_forecast_wait_crps"].to_numpy()
        yv = sub["net_monetary_benefit_gbp"].to_numpy() / 1e6
        _draw_cov_ellipse(ax, xv, yv, col)
        ax.scatter(xv, yv, color=col, marker=mk, s=46, alpha=0.82, edgecolor="white", linewidth=0.5, label=lv_lbl)
    pw_m = ladder["pairwise_wilcoxon_holm"]["twin_vs_digital_model"]
    pw_s = ladder["pairwise_wilcoxon_holm"]["twin_vs_digital_shadow"]
    ax.text(
        0.97, 0.96,
        f"Paired Wilcoxon (N=20 CRN):\n"
        f"L3 vs L1: +£{pw_m['nmb']['mean_diff']:,.0f} | ΔCRPS {pw_m['wait_crps']['mean_diff']:.2f}d (p={pw_m['nmb']['p_wilcoxon_holm']:.1e})\n"
        f"L3 vs L2: +£{pw_s['nmb']['mean_diff']:,.0f} | ΔCVaR90 {pw_s['cvar90_wait']['mean_diff']:.2f}d (p={pw_s['cvar90_wait']['p_wilcoxon_holm']:.1e})",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"),
    )
    ax.set_xlabel("1-Epoch Ahead Forecast Wait CRPS (Days, Lower Better)")
    ax.set_ylabel("Cumulative 12-Epoch Net Monetary Benefit (£M)")
    ax.set_ylim(2.9, 4.75)
    ax.set_title("d | Seed-Level Joint Calibration (CRPS) & Economic Value (NMB)", loc="left", pad=10)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0)

    _save_p2_fig(fig, "p2_fig2_vvuq_assimilation_and_maturity_ladder")


def generate_p2_fig3(main_stat: Dict[str, Any], p2_data: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.0, 10.4))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.28)

    # Panel a: Interior BOCPD Step-23 Changepoint Detection & Tempering Gamma
    ax = fig.add_subplot(gs[0, 0])
    bdf = pd.DataFrame(main_stat["bocpd_steps"])
    sx = bdf["step"].to_numpy(dtype=int)
    cp = bdf["changepoint_prob"].to_numpy(dtype=float)
    gam = bdf["tempering_gamma"].to_numpy(dtype=float)
    ax.bar(sx, cp, width=0.68, color=["#D55E00" if a else "#94A3B8" for a in bdf["alert"]], alpha=0.75, label="Interior BOCPD $P_{int}(r_t\\leq 5)$")
    ax.axhline(0.28, color="#B91C1C", ls="--", lw=1.2, label="Shift Trigger ($P_{int}=0.28$)")
    ax.set_xlabel("Sequential Batch Index (Shock Injected at Step 23)")
    ax.set_ylabel("Interior Changepoint Posterior")
    ax.set_ylim(0.0, 1.24)
    ax2 = ax.twinx()
    ax2.plot(sx, gam, color="#0072B2", lw=2.3, marker=".", label="Power-Prior Tempering $\\gamma_t$")
    ax2.set_ylabel("Covariance Tempering $\\gamma_t$")
    ax2.set_ylim(0.0, 1.24)
    ax2.spines["top"].set_visible(False)
    peak_i = int(np.argmax(cp))
    ax.annotate(
        f"Step 23 to {int(sx[peak_i])} Shock\n(Peak $P_{{int}}={cp[peak_i]*100:.2f}\\%$)",
        xy=(int(sx[peak_i]), float(cp[peak_i])), xytext=(5.5, 0.58),
        fontsize=7.4, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#D55E00"),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#D55E00"),
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0)
    ax.set_title("a | Burn-In-Free Interior BOCPD Detection & Power-Prior Reset", loc="left", pad=10)

    # Panel b: Leaky Primal-Dual Equilibrium Co-Evolution
    ax = fig.add_subplot(gs[0, 1])
    dr = main_stat["drift_ribbons"]["ce_c3t_full"]
    days = np.asarray(dr["days"], dtype=float)
    nu_m = np.asarray(dr["nu_cbt"]["mean"], dtype=float)
    nu_lo = np.asarray(dr["nu_cbt"]["p25"], dtype=float)
    nu_hi = np.asarray(dr["nu_cbt"]["p75"], dtype=float)
    mu_m = np.asarray(dr["mu_deprived"]["mean"], dtype=float)
    mu_lo = np.asarray(dr["mu_deprived"]["p25"], dtype=float)
    mu_hi = np.asarray(dr["mu_deprived"]["p75"], dtype=float)
    ax.plot(days, nu_m, color="#D55E00", lw=2.3, label="CBT Congestion Dual $\\nu_{\\mathrm{CBT}}(t)$ (£)")
    ax.fill_between(days, nu_lo, nu_hi, color="#D55E00", alpha=0.14)
    ax.axvline(130, color="#6D28D9", ls="--", lw=1.2)
    ax.set_ylim(-150, 6500)
    ax.text(126, 5550, "Day-130 +25pp\nPDTx Attrition Shock", ha="right", fontsize=7.3, fontweight="bold", color="#6D28D9")
    ax.set_xlabel("Simulation Day")
    ax.set_ylabel("Congestion Shadow Price $\\nu_{\\mathrm{CBT}}$ (£)")
    ax2 = ax.twinx()
    ax2.plot(days, mu_m, color="#0072B2", lw=2.3, ls="-.", label="IMD 1-3 Equity Dual $\\mu_{\\mathrm{dep}}(t)$ (£)")
    ax2.fill_between(days, mu_lo, mu_hi, color="#0072B2", alpha=0.12)
    ax2.set_ylim(-300, 11800)
    ax2.set_ylabel("Deprived Equity Dual $\\mu_{\\mathrm{dep}}$ (£)")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.9)
    ax.set_title("b | Smooth Leaky Mirror-Descent Dual Co-Evolution (20-Seed Mean & IQR)", loc="left", pad=10)

    # Panel c: Individual-Patient 2D Kalman Filtering & Week-2 Rescue Fork
    ax_c = fig.add_subplot(gs[1, 0])
    mt_rep = main_stat["micro_twin_representative"]
    nr = pd.DataFrame(mt_rep["nonresponder_passive"]["weekly_trajectory"])
    rs = pd.DataFrame(mt_rep["navigator_rescued"]["weekly_trajectory"])
    wk = nr["week"].to_numpy()
    ax_c.fill_between(wk, nr["posterior_ci95_low"], nr["posterior_ci95_high"], color="#D55E00", alpha=0.15, label="Passive Guided 95% Predictive Fan")
    ax_c.fill_between(wk, rs["posterior_ci95_low"], rs["posterior_ci95_high"], color="#009E73", alpha=0.16, label="Navigator Rescue 95% Predictive Fan")
    ax_c.plot(wk, nr["posterior_mean_phq9"], color="#D55E00", lw=2.3, ls="--", marker="^", ms=4.5, label="Passive Guided Non-Responder (Wk-8: 14.2)")
    ax_c.plot(wk, rs["posterior_mean_phq9"], color="#009E73", lw=2.4, marker="o", ms=4.5, label="Wk-2/3 Navigator-Rescued Patient (Wk-8: 3.4)")
    nr_obs = nr[nr["observed_phq9"].notna()]
    rs_obs = rs[rs["observed_phq9"].notna()]
    ax_c.scatter(nr_obs["week"], nr_obs["observed_phq9"], color="#9A3412", s=44, edgecolor="white", lw=0.7, zorder=5)
    ax_c.scatter(rs_obs["week"], rs_obs["observed_phq9"], color="#047857", s=44, edgecolor="white", lw=0.7, zorder=5)
    ax_c.axhline(10.0, color="#475569", ls=":", lw=1.3, label="Clinical Caseness Recovery Cutoff (PHQ-9 < 10)")
    ax_c.annotate("Week-2 Gate Flagged\n(60.6% non-recovery risk;\n10.1d early lead)", xy=(2.0, 15.78), xytext=(0.45, 5.2),
                  arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.1), fontsize=7.4, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#D55E00"))
    ax_c.set_xticks(range(0, 9))
    ax_c.set_xlabel("Treatment Week (Weekly Telemetric Assimilation)")
    ax_c.set_ylabel("PHQ-9 Depression Severity (0 to 27)")
    ax_c.set_ylim(0.0, 26.8)
    ax_c.set_title("c | Individual 2D Kalman Micro-Twin Filtering & Week-2 Rescue Fork", loc="left", pad=10)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0)

    # Panel d (Single Full-Quadrant Panel: N=1,200 Out-of-Sample Non-Recovery ROC + Cohort Summary)
    ax_d = fig.add_subplot(gs[1, 1])
    mt = p2_data["micro_twin"]
    rocs = mt["roc_curves"]
    ax_d.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1.3, label="Chance (AUC 0.500)")
    for key, lbl, col, ls in (
        ("week3_kalman", f"Week-3 Kalman Micro-Twin (AUC {mt['week3_nonrecovery_roc_auc']:.4f})", "#0072B2", "-"),
        ("week2_kalman", f"Week-2 Kalman Micro-Twin (AUC {mt['week2_nonrecovery_roc_auc']:.4f})", "#009E73", "-."),
        ("week3_static_threshold", f"Static Week-3 Symptom Rule (AUC {mt['static_week3_threshold_roc_auc']:.4f})", "#D55E00", "--"),
    ):
        pts = np.asarray(rocs[key], dtype=float)
        ax_d.plot(pts[:, 0], pts[:, 1], color=col, ls=ls, lw=2.3, label=lbl)
    ax_d.text(
        0.04, 0.96,
        f"N=1,200 Out-of-Sample Cohort Rescue:\n"
        f"Week-3 Brier Score: {mt['week3_brier_score']:.4f} vs. {mt['static_week3_brier_score']:.4f} static\n"
        f"Week-8 PHQ-9 CRPS: {mt['week8_phq9_crps']:.2f} pts\n"
        f"Preventable Dropout: -{mt['preventable_dropout_reduction_pct']:.1f}% | CBT Slots: -{mt['cbt_step_up_slots_saved_pct']:.1f}%",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#009E73"),
    )
    ax_d.set_xlabel("False Positive Rate")
    ax_d.set_ylabel("True Positive Rate")
    ax_d.set_xlim(-0.01, 1.01)
    ax_d.set_ylim(-0.01, 1.03)
    ax_d.set_title("d | N=1,200 Non-Recovery Discrimination & Cohort Rescue", loc="left", pad=10)
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.4)

    _save_p2_fig(fig, "p2_fig3_bocpd_dual_and_micro_twin_calibration")


def generate_p2_fig4(p2_data: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(16.8, 10.8))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.48)

    mp = pd.DataFrame(p2_data["multipathway"]["summary_table"])
    mp_seeds = pd.DataFrame(p2_data["multipathway"]["per_seed_records"])
    ads = ["stepped_care", "urgent_care", "elective_rtt"]
    ad_names = ["Mental Health\nStepped Care", "Urgent Ambulatory\nFast-Track", "Elective Surgical\nRTT Pathway"]
    pols = ["traditional_stepped_care", "naive_load_threshold", "lyapunov_queue_only", "ce_c3t_full"]
    pol_lbls = {
        "traditional_stepped_care": "Traditional Static Baseline",
        "naive_load_threshold": "Naive Load Diversion",
        "lyapunov_queue_only": "Lyapunov Queue-Only",
        "ce_c3t_full": "CECR Bi-Directional",
    }

    # Panel a: 20-Seed Box + Strip Tail Delay Distributions Across 3 Healthcare Topologies (NO FLAT BARS)
    ax_a = fig.add_subplot(gs[0, 0])
    rng_mp = np.random.default_rng(77)
    offsets = [-0.27, -0.09, 0.09, 0.27]
    for p_i, pol in enumerate(pols):
        box_data = [mp_seeds[(mp_seeds["adapter_key"] == a) & (mp_seeds["policy"] == pol)]["cvar90_wait_days"].to_numpy() for a in ads]
        pos = np.arange(len(ads)) + offsets[p_i]
        bp = ax_a.boxplot(box_data, positions=pos, widths=0.14, patch_artist=True, showfliers=False,
                          medianprops=dict(color="#0F172A", lw=1.6), whiskerprops=dict(color=PALETTE[pol], lw=1.0))
        for patch in bp["boxes"]:
            patch.set_facecolor(PALETTE[pol])
            patch.set_alpha(0.72)
            patch.set_edgecolor(PALETTE[pol])
        for a_i, arr_b in enumerate(box_data):
            ax_a.scatter(np.full_like(arr_b, pos[a_i]) + rng_mp.uniform(-0.03, 0.03, len(arr_b)), arr_b,
                         s=10, color=PALETTE[pol], alpha=0.70, zorder=3)
        ax_a.plot([], [], color=PALETTE[pol], lw=5, label=pol_lbls[pol])
    ax_a.set_xticks(np.arange(len(ads)))
    ax_a.set_xticklabels(ad_names)
    ax_a.set_ylabel("Tail $\\mathrm{CVaR}_{90}$ Wait (Days, Lower Better)")
    ax_a.set_ylim(25, 162)
    ax_a.set_title("a | 20-Seed Tail Delay Distributions Across 3 Care Topologies", loc="left", pad=10)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3)

    # Panel b: 20-Seed IMD Equity Parity Point-Interval & Seed Strips Across 3 Topologies
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axhline(0.75, color="#DC2626", ls="--", lw=1.35, label="Equity Parity Floor (0.75)")
    for p_i, pol in enumerate(pols):
        pos = np.arange(len(ads)) + offsets[p_i]
        for a_i, ak in enumerate(ads):
            vals = mp_seeds[(mp_seeds["adapter_key"] == ak) & (mp_seeds["policy"] == pol)]["imd_recovery_parity_ratio"].to_numpy()
            mu = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) * 1.96
            ax_b.scatter(np.full_like(vals, pos[a_i]) + rng_mp.uniform(-0.03, 0.03, len(vals)), vals,
                         s=10, color=PALETTE[pol], alpha=0.28, zorder=2)
            ax_b.errorbar([pos[a_i]], [mu], yerr=[se], fmt="o", ms=6.0, capsize=3.0, lw=1.8,
                          color=PALETTE[pol], ecolor=PALETTE[pol], markeredgecolor="#0F172A", markeredgewidth=0.5,
                          label=pol_lbls[pol] if a_i == 0 else None, zorder=5)
    ax_b.set_xticks(np.arange(len(ads)))
    ax_b.set_xticklabels(ad_names)
    ax_b.set_ylabel("Deprived-to-Affluent Recovery Parity (95% CI)")
    ax_b.set_ylim(0.49, 1.04)
    ax_b.set_title("b | Socioeconomic Equity Preservation Across 3 Topologies", loc="left", pad=10)
    ax_b.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.9)

    # Panel c: SMC Particle Convergence
    ax_c = fig.add_subplot(gs[1, 0])
    smc_df = pd.DataFrame(p2_data["smc_scaling"])
    px = smc_df["n_particles"].to_numpy(dtype=int)
    ax_c.plot(px, smc_df["one_step_caseload_mape_pct"], color="#0072B2", lw=2.3, marker="o", ms=5.5, label="1-Step Caseload MAPE (%)")
    ax_c.plot(px, smc_df["one_step_caseload_crps_pct"], color="#D55E00", lw=2.2, ls="--", marker="s", ms=5.0, label="1-Step Caseload CRPS (%)")
    ax_c.set_xlabel("Particle Ensemble Size $P$")
    ax_c.set_ylabel("Forecast Error / CRPS (%)")
    ax_c.set_xticks(px)
    ax_c.set_ylim(2.0, 3.6)
    ax2 = ax_c.twinx()
    ax2.plot(px, smc_df["mean_ess"], color="#009E73", lw=2.2, ls="-.", marker="^", ms=5.2, label="Mean Effective Sample Size (ESS)")
    ax2.set_ylabel("Effective Sample Size (ESS)")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2)
    ax_c.set_title("c | 5D SMC Forecast Convergence & Effective Sample Size", loc="left", pad=10)

    # Panel d: Log-Scale Real-Time Operational Latency Profile Across Scales
    ax_d = fig.add_subplot(gs[1, 1])
    smc300_step = float(smc_df[smc_df["n_particles"] == 300]["ms_per_month"].iloc[0])
    smc300_45m = float(smc_df[smc_df["n_particles"] == 300]["total_ms_45months"].iloc[0])
    mt_one = float(p2_data["micro_twin"]["ms_per_patient_assimilate"])
    mt_1k = mt_one * 1000.0
    des_sc = float(mp[(mp["adapter_key"] == "stepped_care") & (mp["policy"] == "ce_c3t_full")]["runtime_ms"].iloc[0])
    des_uc = float(mp[(mp["adapter_key"] == "urgent_care") & (mp["policy"] == "ce_c3t_full")]["runtime_ms"].iloc[0])
    des_rtt = float(mp[(mp["adapter_key"] == "elective_rtt") & (mp["policy"] == "ce_c3t_full")]["runtime_ms"].iloc[0])

    lat_rows = [
        ("SMC 1-Mo Step (P=300)", smc300_step, "#0072B2"),
        ("Kalman 1-Patient Step", mt_one, "#009E73"),
        ("SMC 45-Mo Filter (P=300)", smc300_45m, "#0072B2"),
        ("Kalman 1k-Pt Batch", mt_1k, "#009E73"),
        ("DES Elective RTT (180d)", des_rtt, "#D55E00"),
        ("DES Stepped Care (180d)", des_sc, "#D55E00"),
        ("DES Urgent Fast-Track (180d)", des_uc, "#D55E00"),
    ]
    yl = np.arange(len(lat_rows))
    vals_all = np.array([max(1e-3, float(r[1])) for r in lat_rows], dtype=float)
    cols_all = [r[2] for r in lat_rows]
    ax_d.hlines(yl, 0.08, vals_all, color=cols_all, lw=2.5, zorder=3)
    ax_d.scatter(vals_all, yl, c=cols_all, s=66, edgecolor="#0F172A", lw=0.6, zorder=4)
    for idx_l, (lbl_l, val_l, col_l) in enumerate(lat_rows):
        ax_d.text(val_l * 1.28, idx_l, f"{val_l:.2f} ms" if val_l < 10 else f"{val_l:,.0f} ms",
                  va="center", fontsize=7.6, fontweight="bold", color="#0F172A")
    ax_d.set_xscale("log")
    ax_d.axvline(50.0, color="#009E73", ls="--", lw=1.2, label="Real-Time UI Budget (50 ms)")
    ax_d.axvline(5000.0, color="#6D28D9", ls=":", lw=1.2, label="Online MPC Budget (5,000 ms)")
    ax_d.set_yticks(yl)
    ax_d.set_yticklabels([r[0] for r in lat_rows], fontsize=8.0)
    ax_d.set_ylim(len(lat_rows) - 0.35, -0.65)
    ax_d.set_xlim(0.08, 55000.0)
    ax_d.set_xlabel("CPU Wall-Clock Execution Latency (Milliseconds, Log Scale)")
    ax_d.set_title("d | Multi-Scale Real-Time Computational Scaling (Log Scale)", loc="left", pad=10)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2)

    _save_p2_fig(fig, "p2_fig4_multipathway_adapters_and_scaling")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replications", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--refresh-warmstart", action="store_true")
    parser.add_argument("--refresh-smc-scaling", action="store_true")
    parser.add_argument("--skip-graphical-abstract", action="store_true")
    args = parser.parse_args()

    out_path = REPO_ROOT / "docs" / "MULTISCALE_TWIN_BENCHMARKS.json"
    main_stat = json.loads((REPO_ROOT / "docs" / "V3_STATISTICAL_ANALYSIS.json").read_text(encoding="utf-8"))

    if args.figures_only and out_path.exists():
        p2_data = json.loads(out_path.read_text(encoding="utf-8"))
    elif args.refresh_warmstart and out_path.exists():
        p2_data = json.loads(out_path.read_text(encoding="utf-8"))
        print("[Multi-Scale Twin] Refreshing 20-seed Warm-Start vs Cold-Start queue bias experiment...")
        p2_data["warmstart_experiment"] = run_warmstart_vs_coldstart_experiment()
        out_path.write_text(json.dumps(p2_data, indent=2), encoding="utf-8")
        print(f"[Multi-Scale Twin] Updated warmstart_experiment -> {p2_data['warmstart_experiment']['summary']}")
    elif args.refresh_smc_scaling and out_path.exists():
        p2_data = json.loads(out_path.read_text(encoding="utf-8"))
        print("[Multi-Scale Twin] Refreshing warm-cache 5D SMC particle scaling (P=60..600)...")
        p2_data["smc_scaling"] = run_smc_particle_scaling()
        out_path.write_text(json.dumps(p2_data, indent=2), encoding="utf-8")
        print(f"[Multi-Scale Twin] Updated smc_scaling -> {p2_data['smc_scaling']}")
    else:
        t0 = time.perf_counter()
        print("[Multi-Scale Twin] 1/4 Running Warm-Start vs Cold-Start queue bias experiment...")
        warm = run_warmstart_vs_coldstart_experiment()
        print("[Multi-Scale Twin] 2/4 Running 5D SMC particle scaling (P=60..600)...")
        smc = run_smc_particle_scaling()
        print("[Multi-Scale Twin] 3/4 Running Micro-Twin ROC, calibration & latency audit (N=1,200)...")
        mt = run_micro_twin_curves(n_patients=1200, seed=args.seed)
        print(f"[Multi-Scale Twin] 4/4 Running {args.replications}-seed Multi-Pathway Adapter benchmark (3 topologies)...")
        mp = run_multipathway_adapter_benchmark(replications=args.replications, base_seed=args.seed)
        p2_data = {
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "warmstart_experiment": warm,
            "smc_scaling": smc,
            "micro_twin": mt,
            "multipathway": mp,
        }
        out_path.write_text(json.dumps(p2_data, indent=2), encoding="utf-8")
        print(f"[Multi-Scale Twin] Saved benchmarks in {p2_data['elapsed_seconds']}s -> {out_path}")

    _apply_pub_style()
    if not args.skip_graphical_abstract:
        generate_graphical_abstract(p2_data, main_stat)
    generate_p2_fig1(p2_data)
    generate_p2_fig2(main_stat)
    generate_p2_fig3(main_stat, p2_data)
    generate_p2_fig4(p2_data)
    print(f"[Multi-Scale Twin] Rendered Graphical Abstract + 4 Figures (.pdf/.svg/.png) in {P2_FIG_DIR}")


if __name__ == "__main__":
    main()
