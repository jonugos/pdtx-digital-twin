# Data Source: NHS England Talking Therapies Annual Report (84,102 rows, 312 ICBs), NHS England MHSDS Timeseries (829,055 rows), NHS WLMDS Waiting List Minimum Data Set (5,700 rows), NICE HTE8/HTE9 (2023-2025), PSSRU Unit Costs, Delgadillo et al. (2022), Forsell et al. (2019), Punton et al. (2022), Zeltyn & Mandelbaum (Operations Research 2005).
# Parameter Range:
#   - annual_referrals: [600, 5000] (scaled single-locality clinic twin from ICB catchment)
#   - pwp_fte: [2.0, 25.0] (max active caseload ~42 patients/FTE, ~20 direct hrs/wk)
#   - cbt_fte: [2.0, 25.0] (max active caseload ~24 patients/FTE, ~18 direct hrs/wk)
#   - navigator_fte: [0.5, 10.0] (max active caseload ~48 patients/FTE)
#   - step_up_review_week: [3, 6] (Forsell et al. 2019 early non-responder check)
#   - wait_target_6w_days: 42.0, wait_target_18w_days: 126.0 (NHS statutory standards)

"""Multi-tier G/G/c+G slot & active-caseload stepped-care DES + Pathway Graph Adapters."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Callable, Deque, Dict, List, Optional, Protocol, Tuple

import numpy as np
import simpy

from carepath_twin.calibration.nhs_empirical import get_icb_profile
from carepath_twin.domain.models import (
    DiagnosisGroup,
    EpisodeOutcomeRecord,
    ExogenousPolicyConfig,
    PatientContext,
    RoutingMode,
    SimulationSummary,
    StepUpTransition,
    SubgroupOutcomeSummary,
    TreatmentArm,
    WarmActiveSlot,
    WarmQueuedPatient,
    WarmStartClinicState,
)
from carepath_twin.simulation.patient_trajectory import (
    apply_clinician_override,
    compute_exact_behavior_propensities,
    finalize_episode_outcome,
    make_reneged_episode,
    sample_patient_context,
    sample_patience_clock_days,
    simulate_initial_phase,
)


@dataclass
class QueueStateSnapshot:
    """Real-time operational caseload & queue snapshot passed to online routing policies."""

    day: float
    pwp_caseload_used: float
    pwp_caseload_cap: float
    pwp_queue_len: int
    cbt_caseload_used: float
    cbt_caseload_cap: float
    cbt_queue_len: int
    navigator_caseload_used: float
    navigator_caseload_cap: float
    navigator_queue_len: int

    @property
    def pwp_utilization(self) -> float:
        return self.pwp_caseload_used / max(1.0, self.pwp_caseload_cap)

    @property
    def cbt_utilization(self) -> float:
        return self.cbt_caseload_used / max(1.0, self.cbt_caseload_cap)

    @property
    def navigator_utilization(self) -> float:
        return self.navigator_caseload_used / max(1.0, self.navigator_caseload_cap)

    def estimated_wait_days(self, arm: TreatmentArm) -> float:
        """Expected wait (assessment->treatment + hidden wait) from current queue pressure."""
        if arm == TreatmentArm.STEP3_CBT:
            excess = max(0.0, self.cbt_queue_len + max(0.0, self.cbt_caseload_used - 0.85 * self.cbt_caseload_cap))
            weekly_discharges = max(0.8, self.cbt_caseload_cap / 9.2)
            return float(6.0 + (excess / weekly_discharges) * 7.0)
        if arm == TreatmentArm.PDTX_NAVIGATOR:
            excess = max(0.0, self.navigator_queue_len)
            weekly_discharges = max(1.0, self.navigator_caseload_cap / 5.5)
            return float(3.0 + (excess / weekly_discharges) * 7.0)
        if arm == TreatmentArm.PDTX_GUIDED:
            excess = max(0.0, self.pwp_queue_len * 0.4)
            weekly_discharges = max(2.0, self.pwp_caseload_cap / 6.0)
            return float(2.0 + (excess / weekly_discharges) * 5.0)
        excess = max(0.0, self.pwp_queue_len + max(0.0, self.pwp_caseload_used - 0.88 * self.pwp_caseload_cap))
        weekly_discharges = max(1.5, self.pwp_caseload_cap / 6.2)
        return float(5.5 + (excess / weekly_discharges) * 7.0)


@dataclass
class RoutingDecision:
    """Decision returned by a policy controller for a single arriving patient."""

    arm: TreatmentArm
    propensity_chosen: float
    propensities: Dict[str, float]
    explanation: Optional[Dict[str, Any]] = None


class RoutingPolicyProtocol(Protocol):
    """Duck-typed protocol implemented by external CE-C3R / bandit controllers."""

    def select_arm(
        self,
        patient: PatientContext,
        queue_state: QueueStateSnapshot,
        rng: np.random.Generator,
    ) -> RoutingDecision:
        ...

    def observe_outcome(self, episode: EpisodeOutcomeRecord) -> None:
        ...


class AbandonableCaseloadPool:
    """G/G/c+G fractional caseload server with true SimPy patience-clock mid-queue abandonment.

    Units represent tenths of a therapist caseload slot (10 units = 1.0 full caseload slot,
    4 units = 0.4 lightweight triage/monitoring slot for guided PDTx).
    """

    def __init__(self, env: simpy.Environment, capacity_units: int):
        self.env = env
        self.capacity_units = int(max(10, capacity_units))
        self.used_units = 0
        self.waiters: Deque[Tuple[int, simpy.Event]] = deque()

    @property
    def queue_len(self) -> int:
        return sum(1 for _, ev in self.waiters if not ev.triggered)

    @property
    def utilization(self) -> float:
        return self.used_units / max(1, self.capacity_units)

    def _dispatch(self) -> None:
        while self.waiters:
            head_units, head_ev = self.waiters[0]
            if head_ev.triggered:
                self.waiters.popleft()
                continue
            if self.used_units + head_units <= self.capacity_units:
                self.waiters.popleft()
                self.used_units += head_units
                head_ev.succeed()
            else:
                break

    def acquire_with_patience(self, units: int, patience_days: float):
        """SimPy process yielding (granted, realized_queue_wait_days)."""
        if not self.waiters and (self.used_units + units <= self.capacity_units):
            self.used_units += units
            if False:
                yield self.env.timeout(0.0)
            return True, 0.0

        granted_ev = self.env.event()
        entry = (units, granted_ev)
        self.waiters.append(entry)
        queued_at = float(self.env.now)
        timeout_ev = self.env.timeout(max(0.05, float(patience_days)))
        res = yield granted_ev | timeout_ev
        waited = float(self.env.now) - queued_at

        if granted_ev in res:
            return True, waited

        try:
            self.waiters.remove(entry)
        except ValueError:
            pass
        self._dispatch()
        return False, waited

    def release(self, units: int) -> None:
        self.used_units = max(0, self.used_units - units)
        self._dispatch()


class SteppedCareTwinSimulator:
    """Unified multi-tier G/G/c+G slot & active-caseload stepped-care DES."""

    def __init__(self, config: ExogenousPolicyConfig):
        self.config = config
        self.deprivation_tilt = 0.0
        if config.icb_org_code:
            profile = get_icb_profile(config.icb_org_code)
            if profile is not None:
                self.deprivation_tilt = profile.deprivation_tilt

    def _generate_patient_stream(
        self,
        stream_rng: np.random.Generator,
    ) -> List[Tuple[PatientContext, float, np.random.Generator]]:
        """Pre-generate CRN patient arrivals, contexts, and per-patient outcome RNG streams."""
        annual_refs = max(100.0, float(self.config.annual_referrals) * float(self.config.demand_multiplier))
        base_daily = annual_refs / 365.0
        amp = float(np.clip(self.config.seasonal_amplitude, 0.0, 0.45))

        t = 0.0
        idx = 0
        arrivals: List[Tuple[PatientContext, float, np.random.Generator]] = []
        while t < float(self.config.simulation_days):
            abs_day = t + float(self.config.epoch_start_day)
            seasonal = 1.0 + amp * math.cos(2.0 * math.pi * ((abs_day % 365.0) - 20.0) / 365.0)
            daily_rate = max(0.1, base_daily * seasonal)
            interarrival = float(stream_rng.exponential(1.0 / daily_rate))
            t += interarrival
            if t >= float(self.config.simulation_days):
                break
            idx += 1
            patient = sample_patient_context(
                stream_rng,
                patient_id=f"P{idx:05d}",
                arrival_day=t,
                deprivation_tilt=self.deprivation_tilt,
            )
            latent_u = float(stream_rng.normal(0.0, 1.0))
            patient_rng = np.random.default_rng(int(stream_rng.integers(1, 2**31 - 1)))
            arrivals.append((patient, latent_u, patient_rng))
        return arrivals

    def _builtin_route(
        self,
        patient: PatientContext,
        q: QueueStateSnapshot,
        rng: np.random.Generator,
    ) -> RoutingDecision:
        """Built-in baseline & comparator routing policies (P1..P4)."""
        mode = self.config.routing_mode

        if mode == RoutingMode.TRADITIONAL_STEPPED_CARE:
            direct_cbt = (
                patient.phq9_baseline >= 16.0
                or patient.gad7_baseline >= 15.0
                or patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD}
            )
            chosen = TreatmentArm.STEP3_CBT if direct_cbt else TreatmentArm.STEP2_PWP
            props = {a.value: 0.03 for a in TreatmentArm}
            props[chosen.value] = 0.91
            return RoutingDecision(arm=chosen, propensity_chosen=0.91, propensities=props)

        if mode == RoutingMode.STATIC_PDTX_40:
            if patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD} or patient.phq9_baseline >= 19.0:
                chosen = TreatmentArm.STEP3_CBT
                props = {
                    TreatmentArm.STEP3_CBT.value: 0.90,
                    TreatmentArm.STEP2_PWP.value: 0.05,
                    TreatmentArm.PDTX_GUIDED.value: 0.03,
                    TreatmentArm.PDTX_NAVIGATOR.value: 0.02,
                }
            else:
                chosen = TreatmentArm.PDTX_GUIDED if rng.random() < 0.40 else TreatmentArm.STEP2_PWP
                props = {
                    TreatmentArm.PDTX_GUIDED.value: 0.40,
                    TreatmentArm.STEP2_PWP.value: 0.50,
                    TreatmentArm.STEP3_CBT.value: 0.07,
                    TreatmentArm.PDTX_NAVIGATOR.value: 0.03,
                }
            return RoutingDecision(arm=chosen, propensity_chosen=props[chosen.value], propensities=props)

        if mode == RoutingMode.NAIVE_LOAD_THRESHOLD:
            cbt_util = q.cbt_utilization
            pwp_util = q.pwp_utilization
            if patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD} and cbt_util < 1.15:
                chosen = TreatmentArm.STEP3_CBT
            elif cbt_util >= 0.72 or pwp_util >= 0.75:
                diversion_prob = 0.85 if patient.phq9_baseline < 19.0 else 0.55
                chosen = TreatmentArm.PDTX_GUIDED if rng.random() < diversion_prob else TreatmentArm.STEP2_PWP
            else:
                chosen = TreatmentArm.STEP3_CBT if patient.phq9_baseline >= 16.0 else TreatmentArm.STEP2_PWP
            props = {a.value: 0.08 for a in TreatmentArm}
            props[chosen.value] = 0.76
            return RoutingDecision(arm=chosen, propensity_chosen=0.76, propensities=props)

        if mode == RoutingMode.CAPACITY_BLIND_BANDIT:
            needs_cbt = (
                patient.phq9_baseline >= 14.0
                or patient.has_ltc
                or patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD}
            )
            if needs_cbt:
                chosen = TreatmentArm.STEP3_CBT
            elif patient.digital_literacy >= 0.58 and patient.phq9_baseline <= 12.0:
                chosen = TreatmentArm.PDTX_GUIDED
            elif patient.digital_literacy < 0.45 and patient.imd_decile <= 4:
                chosen = TreatmentArm.PDTX_NAVIGATOR
            else:
                chosen = TreatmentArm.STEP2_PWP
            props = {a.value: 0.06 for a in TreatmentArm}
            props[chosen.value] = 0.82
            return RoutingDecision(arm=chosen, propensity_chosen=0.82, propensities=props)

        if patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD} or patient.phq9_baseline >= 19.0:
            chosen = TreatmentArm.STEP3_CBT
        elif patient.digital_literacy >= 0.62 and patient.phq9_baseline <= 15.0:
            chosen = TreatmentArm.PDTX_GUIDED
        elif patient.imd_decile <= 4 or patient.digital_literacy < 0.50:
            chosen = TreatmentArm.PDTX_NAVIGATOR
        else:
            chosen = TreatmentArm.STEP2_PWP
        props = {a.value: 0.08 for a in TreatmentArm}
        props[chosen.value] = 0.76
        return RoutingDecision(arm=chosen, propensity_chosen=0.76, propensities=props)

    def run(
        self,
        *,
        router: Optional[RoutingPolicyProtocol] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[SimulationSummary, List[EpisodeOutcomeRecord]]:
        """Execute full SimPy G/G/c+G discrete-event simulation with mid-queue abandonment."""
        summary, episodes, _ = self.run_with_state(
            router=router,
            progress_callback=progress_callback,
        )
        return summary, episodes

    def run_with_state(
        self,
        *,
        router: Optional[RoutingPolicyProtocol] = None,
        initial_state: Optional[WarmStartClinicState] = None,
        horizon_extension_days: float = 280.0,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[SimulationSummary, List[EpisodeOutcomeRecord], WarmStartClinicState]:
        """Execute SimPy G/G/c+G DES with optional warm-start clinic state & terminal snapshot export."""
        cfg = self.config
        stream_rng = np.random.default_rng(cfg.seed)
        arrivals = self._generate_patient_stream(stream_rng)

        env = simpy.Environment()

        pwp_slots_total = max(12, int(round(cfg.pwp_fte * cfg.effective_pwp_capacity_factor * cfg.pwp_max_caseload_per_fte)))
        cbt_slots_total = max(10, int(round(cfg.cbt_fte * cfg.effective_cbt_capacity_factor * cfg.cbt_max_caseload_per_fte)))
        nav_slots_total = max(8, int(round(cfg.navigator_fte * cfg.navigator_max_caseload_per_fte)))

        pwp_pool = AbandonableCaseloadPool(env, capacity_units=pwp_slots_total * 10)
        cbt_pool = AbandonableCaseloadPool(env, capacity_units=cbt_slots_total * 10)
        nav_pool = AbandonableCaseloadPool(env, capacity_units=nav_slots_total * 10)

        completed_episodes: List[EpisodeOutcomeRecord] = []
        completed_ids: set[str] = set()
        daily_series: List[Dict[str, float]] = []
        transition_counts: Dict[Tuple[str, str], int] = {}
        active_queued_meta: Dict[
            str,
            Tuple[
                PatientContext,
                TreatmentArm,
                TreatmentArm,
                bool,
                float,
                float,
                Dict[str, float],
                QueueStateSnapshot,
                float,
                float,
                np.random.Generator,
            ],
        ] = {}
        live_service_registry: Dict[str, Dict[str, Any]] = {}
        live_queue_registry: Dict[str, Dict[str, Any]] = {}
        captured_terminal_state: List[WarmStartClinicState] = []

        def snapshot() -> QueueStateSnapshot:
            return QueueStateSnapshot(
                day=float(env.now),
                pwp_caseload_used=pwp_pool.used_units / 10.0,
                pwp_caseload_cap=float(pwp_slots_total),
                pwp_queue_len=pwp_pool.queue_len,
                cbt_caseload_used=cbt_pool.used_units / 10.0,
                cbt_caseload_cap=float(cbt_slots_total),
                cbt_queue_len=cbt_pool.queue_len,
                navigator_caseload_used=nav_pool.used_units / 10.0,
                navigator_caseload_cap=float(nav_slots_total),
                navigator_queue_len=nav_pool.queue_len,
            )

        def _compute_hidden_wait(util_ratio: float, base_days: float, prng: np.random.Generator) -> float:
            pressure = max(0.0, util_ratio - 0.72)
            mean_hidden = base_days + (pressure ** 1.45) * 95.0
            return float(np.clip(prng.exponential(max(1.5, mean_hidden)), 1.0, 95.0))

        pool_spec: Dict[TreatmentArm, Tuple[AbandonableCaseloadPool, int, float, float]] = {
            TreatmentArm.STEP3_CBT: (cbt_pool, 10, 4.0, 7.0),
            TreatmentArm.PDTX_NAVIGATOR: (nav_pool, 10, 2.5, 3.0),
            TreatmentArm.PDTX_GUIDED: (pwp_pool, 4, 1.5, 2.0),
            TreatmentArm.STEP2_PWP: (pwp_pool, 10, 4.0, 5.5),
        }

        if initial_state is not None:
            if router is not None and initial_state.dual_prices:
                for attr_name in ("nu_pwp", "nu_cbt", "nu_nav", "mu_deprived"):
                    if hasattr(router, attr_name) and attr_name in initial_state.dual_prices:
                        setattr(router, attr_name, float(initial_state.dual_prices[attr_name]))

            warm_rng = np.random.default_rng(cfg.seed + 7919)

            def _warm_active_process(warm_id: str, arm: TreatmentArm, pool: AbandonableCaseloadPool, units: int, rem_days: float, needs_step: bool):
                # In-service patient already occupies clinician caseload even under temporary sickness reduction
                pool.used_units += units
                hold = max(1.0, float(rem_days))
                live_service_registry[warm_id] = {
                    "arm": arm.value,
                    "units": units,
                    "end_day": hold,
                    "needs_step_up": needs_step,
                    "imd_decile": 5,
                    "phq9_tx_start": 15.0,
                }
                try:
                    yield env.timeout(hold)
                finally:
                    live_service_registry.pop(warm_id, None)
                    pool.release(units)
                if needs_step and arm != TreatmentArm.STEP3_CBT:
                    step_q_id = f"{warm_id}_su"
                    live_queue_registry[step_q_id] = {
                        "arm": TreatmentArm.STEP3_CBT.value,
                        "units": 10,
                        "queued_day": float(env.now),
                        "patience_end_day": float(env.now) + 45.0,
                        "imd_decile": 5,
                        "phq9_baseline": 15.0,
                    }
                    cbt_granted, _ = yield env.process(cbt_pool.acquire_with_patience(10, 45.0))
                    live_queue_registry.pop(step_q_id, None)
                    if cbt_granted:
                        cbt_hold = float(np.clip(warm_rng.normal(52.0, 10.0), 14.0, 95.0))
                        cbt_id = f"{warm_id}_cbt"
                        live_service_registry[cbt_id] = {
                            "arm": TreatmentArm.STEP3_CBT.value,
                            "units": 10,
                            "end_day": float(env.now) + cbt_hold,
                            "needs_step_up": False,
                            "imd_decile": 5,
                            "phq9_tx_start": 14.0,
                        }
                        try:
                            yield env.timeout(cbt_hold)
                        finally:
                            live_service_registry.pop(cbt_id, None)
                            cbt_pool.release(10)

            def _warm_queued_process(warm_id: str, q_item: WarmQueuedPatient):
                try:
                    arm = TreatmentArm(q_item.arm)
                except ValueError:
                    arm = TreatmentArm.STEP2_PWP
                pool, _, _, _ = pool_spec[arm]
                rem_pat = max(1.0, float(q_item.remaining_patience_days))
                live_queue_registry[warm_id] = {
                    "arm": arm.value,
                    "units": q_item.units,
                    "queued_day": -float(q_item.elapsed_wait_days),
                    "patience_end_day": rem_pat,
                    "imd_decile": q_item.imd_decile,
                    "phq9_baseline": q_item.phq9_baseline,
                }
                granted, _ = yield env.process(pool.acquire_with_patience(q_item.units, rem_pat))
                live_queue_registry.pop(warm_id, None)
                if granted:
                    hold = float(np.clip(warm_rng.normal(42.0 if arm != TreatmentArm.STEP3_CBT else 58.0, 9.0), 10.0, 95.0))
                    live_service_registry[warm_id] = {
                        "arm": arm.value,
                        "units": q_item.units,
                        "end_day": float(env.now) + hold,
                        "needs_step_up": False,
                        "imd_decile": q_item.imd_decile,
                        "phq9_tx_start": q_item.phq9_baseline,
                    }
                    try:
                        yield env.timeout(hold)
                    finally:
                        live_service_registry.pop(warm_id, None)
                        pool.release(q_item.units)

            for s_idx, slot in enumerate(initial_state.active_slots):
                try:
                    s_arm = TreatmentArm(slot.arm)
                except ValueError:
                    s_arm = TreatmentArm.STEP2_PWP
                s_pool, _, _, _ = pool_spec[s_arm]
                env.process(_warm_active_process(f"W_ACT_{s_idx}", s_arm, s_pool, slot.units, slot.remaining_hold_days, slot.needs_step_up))

            for q_idx, q_item in enumerate(initial_state.queued_patients):
                env.process(_warm_queued_process(f"W_Q_{q_idx}", q_item))

        def patient_process(patient: PatientContext, latent_u: float, prng: np.random.Generator):
            yield env.timeout(float(np.clip(prng.exponential(1.2), 0.2, 4.0)))
            q_snap = snapshot()

            if router is not None:
                decision = router.select_arm(patient, q_snap, prng)
            else:
                decision = self._builtin_route(patient, q_snap, prng)

            recommended_arm = decision.arm
            assigned_arm, overridden = apply_clinician_override(
                patient,
                recommended_arm,
                latent_u,
                prng,
                enable_overrides=cfg.enable_clinician_overrides,
            )
            marginal_props, latent_props = compute_exact_behavior_propensities(
                patient,
                decision.propensities,
                latent_u,
                enable_overrides=cfg.enable_clinician_overrides,
            )
            e_obs_assigned = marginal_props[assigned_arm.value]
            e_lat_assigned = latent_props[assigned_arm.value]

            transition_counts[("Referral", assigned_arm.value)] = (
                transition_counts.get(("Referral", assigned_arm.value), 0) + 1
            )

            queued_at = float(env.now)
            patience_days = sample_patience_clock_days(patient, prng)
            if abs(float(cfg.reneging_hazard_factor) - 1.0) > 1e-6:
                patience_days = max(1.0, patience_days / max(0.35, float(cfg.reneging_hazard_factor)))

            active_queued_meta[patient.patient_id] = (
                patient,
                recommended_arm,
                assigned_arm,
                overridden,
                e_obs_assigned,
                e_lat_assigned,
                marginal_props,
                q_snap,
                queued_at,
                latent_u,
                prng,
            )

            pool, req_units, admin_base_days, base_hidden = pool_spec[assigned_arm]
            live_queue_registry[patient.patient_id] = {
                "arm": assigned_arm.value,
                "units": req_units,
                "queued_day": queued_at,
                "patience_end_day": queued_at + patience_days,
                "imd_decile": patient.imd_decile,
                "phq9_baseline": patient.phq9_baseline,
            }
            granted, queue_waited = yield env.process(pool.acquire_with_patience(req_units, patience_days))
            live_queue_registry.pop(patient.patient_id, None)

            if not granted:
                # True G/G/c+G mid-queue abandonment: exited queue before occupying any therapist slot
                episode = make_reneged_episode(
                    patient=patient,
                    recommended_arm=recommended_arm,
                    assigned_arm=assigned_arm,
                    clinician_overridden=overridden,
                    propensity_assigned=e_obs_assigned,
                    latent_propensity_assigned=e_lat_assigned,
                    propensities_all=marginal_props,
                    wait_assessment_to_tx_days=max(0.5, queue_waited),
                    latent_instability=latent_u,
                    rng=prng,
                    arr_pwp_utilization=q_snap.pwp_utilization,
                    arr_cbt_utilization=q_snap.cbt_utilization,
                    arr_nav_utilization=q_snap.navigator_utilization,
                    arr_cbt_queue_len=q_snap.cbt_queue_len,
                )
            else:
                try:
                    wait_assess = max(1.0, queue_waited + admin_base_days)
                    hidden_wait = _compute_hidden_wait(pool.utilization, base_hidden, prng)
                    phase1 = simulate_initial_phase(
                        patient=patient,
                        recommended_arm=recommended_arm,
                        assigned_arm=assigned_arm,
                        clinician_overridden=overridden,
                        propensity_assigned=e_obs_assigned,
                        latent_propensity_assigned=e_lat_assigned,
                        propensities_all=marginal_props,
                        wait_assessment_to_tx_days=wait_assess,
                        hidden_wait_s1_to_s2_days=hidden_wait,
                        latent_instability=latent_u,
                        config=cfg,
                        rng=prng,
                        arr_pwp_utilization=q_snap.pwp_utilization,
                        arr_cbt_utilization=q_snap.cbt_utilization,
                        arr_nav_utilization=q_snap.navigator_utilization,
                        arr_cbt_queue_len=q_snap.cbt_queue_len,
                    )
                    # Multi-Scale Patient Micro-Twin proactive Week-2/3 rescue when enabled
                    if cfg.micro_twin_rescue_enabled and phase1.dropped_out and assigned_arm in {
                        TreatmentArm.PDTX_GUIDED,
                        TreatmentArm.STEP2_PWP,
                    }:
                        rescue_prob = 0.56 if nav_pool.utilization < 1.12 else 0.25
                        if prng.random() < rescue_prob:
                            phase1.dropped_out = False
                            phase1.sessions_low_intensity = max(phase1.sessions_low_intensity, 5)
                            phase1.hold_days = max(phase1.hold_days, 35.0)
                            if phase1.latent_full_drop_phq < float(cfg.step_up_phq9_min_drop) * 1.45:
                                phase1.needs_step_up = True

                    live_service_registry[patient.patient_id] = {
                        "arm": assigned_arm.value,
                        "units": req_units,
                        "end_day": float(env.now) + phase1.hold_days,
                        "needs_step_up": phase1.needs_step_up,
                        "imd_decile": patient.imd_decile,
                        "phq9_tx_start": phase1.phq9_tx_start,
                    }
                    yield env.timeout(phase1.hold_days)
                finally:
                    live_service_registry.pop(patient.patient_id, None)
                    pool.release(req_units)

                if phase1.needs_step_up:
                    # Dynamic Phase 2: enter Step-3 CBT Step-Up queue with patience & measure realized wait!
                    step_patience = max(7.0, patience_days * 0.48)
                    su_q_id = f"{patient.patient_id}_SU"
                    live_queue_registry[su_q_id] = {
                        "arm": TreatmentArm.STEP3_CBT.value,
                        "units": 10,
                        "queued_day": float(env.now),
                        "patience_end_day": float(env.now) + step_patience,
                        "imd_decile": patient.imd_decile,
                        "phq9_baseline": patient.phq9_baseline,
                    }
                    cbt_granted, step_wait = yield env.process(cbt_pool.acquire_with_patience(10, step_patience))
                    live_queue_registry.pop(su_q_id, None)
                    if cbt_granted:
                        try:
                            episode = finalize_episode_outcome(
                                phase1,
                                realized_step_up_wait_days=step_wait,
                                rng=prng,
                                step_up_abandoned=False,
                            )
                            hold_cbt = max(14.0, (episode.sessions_high_intensity + 0.4 * episode.dna_missed_sessions) * 7.5)
                            live_service_registry[su_q_id] = {
                                "arm": TreatmentArm.STEP3_CBT.value,
                                "units": 10,
                                "end_day": float(env.now) + hold_cbt,
                                "needs_step_up": False,
                                "imd_decile": patient.imd_decile,
                                "phq9_tx_start": phase1.phq9_tx_start,
                            }
                            yield env.timeout(hold_cbt)
                        finally:
                            live_service_registry.pop(su_q_id, None)
                            cbt_pool.release(10)
                    else:
                        episode = finalize_episode_outcome(
                            phase1,
                            realized_step_up_wait_days=step_wait,
                            rng=prng,
                            step_up_abandoned=True,
                        )
                else:
                    episode = finalize_episode_outcome(
                        phase1,
                        realized_step_up_wait_days=0.0,
                        rng=prng,
                        step_up_abandoned=False,
                    )

            # Record terminal/step-up Sankey transitions
            if episode.reneged_before_tx:
                transition_counts[(assigned_arm.value, "Reneged_Before_Tx")] = (
                    transition_counts.get((assigned_arm.value, "Reneged_Before_Tx"), 0) + 1
                )
            elif episode.stepped_up:
                transition_counts[(assigned_arm.value, "StepUp_to_CBT")] = (
                    transition_counts.get((assigned_arm.value, "StepUp_to_CBT"), 0) + 1
                )
                dest = "Recovered" if episode.reliable_recovery else ("Dropped_Out" if episode.dropped_out else "Completed_Not_Recovered")
                transition_counts[("StepUp_to_CBT", dest)] = transition_counts.get(("StepUp_to_CBT", dest), 0) + 1
            else:
                dest = "Recovered" if episode.reliable_recovery else ("Dropped_Out" if episode.dropped_out else "Completed_Not_Recovered")
                transition_counts[(assigned_arm.value, dest)] = transition_counts.get((assigned_arm.value, dest), 0) + 1

            completed_episodes.append(episode)
            completed_ids.add(patient.patient_id)
            active_queued_meta.pop(patient.patient_id, None)
            if router is not None:
                router.observe_outcome(episode)

        def arrival_scheduler():
            total = len(arrivals)
            last_t = 0.0
            for idx, (patient, latent_u, prng) in enumerate(arrivals):
                delta = max(0.0, patient.arrival_day - last_t)
                if delta > 0.0:
                    yield env.timeout(delta)
                last_t = patient.arrival_day
                env.process(patient_process(patient, latent_u, prng))
                if progress_callback and (idx % 200 == 0):
                    progress_callback(idx + 1, total)

        def monitor_process():
            for day in range(1, int(cfg.simulation_days) + 1):
                yield env.timeout(1.0)
                snap = snapshot()
                pwp_eff_load = (snap.pwp_caseload_used + 0.55 * snap.pwp_queue_len) / max(1.0, snap.pwp_caseload_cap)
                cbt_eff_load = (snap.cbt_caseload_used + 0.65 * snap.cbt_queue_len) / max(1.0, snap.cbt_caseload_cap)
                nav_eff_load = (snap.navigator_caseload_used + 0.55 * snap.navigator_queue_len) / max(
                    1.0, snap.navigator_caseload_cap
                )
                entry: Dict[str, float] = {
                    "day": float(day),
                    "pwp_utilization": round(snap.pwp_utilization, 4),
                    "cbt_utilization": round(snap.cbt_utilization, 4),
                    "navigator_utilization": round(snap.navigator_utilization, 4),
                    "pwp_effective_load": round(pwp_eff_load, 4),
                    "cbt_effective_load": round(cbt_eff_load, 4),
                    "navigator_effective_load": round(nav_eff_load, 4),
                    "cbt_queue_len": float(snap.cbt_queue_len),
                    "pwp_queue_len": float(snap.pwp_queue_len),
                    "nav_queue_len": float(snap.navigator_queue_len),
                }
                if router is not None and hasattr(router, "dual_state_dict"):
                    entry.update(router.dual_state_dict())  # type: ignore[attr-defined]
                daily_series.append(entry)

        def snapshot_capture_process():
            capture_delay = float(cfg.simulation_days)
            if float(horizon_extension_days) <= 0.0:
                capture_delay = max(0.0, capture_delay - 1e-4)
            yield env.timeout(capture_delay)
            now_t = float(env.now)
            act_slots = [
                WarmActiveSlot(
                    arm=str(rec["arm"]),
                    units=int(rec["units"]),
                    remaining_hold_days=round(max(1.0, float(rec["end_day"]) - now_t), 3),
                    needs_step_up=bool(rec["needs_step_up"]),
                    imd_decile=int(rec["imd_decile"]),
                    phq9_tx_start=float(rec["phq9_tx_start"]),
                )
                for rec in live_service_registry.values()
            ]
            q_pats = [
                WarmQueuedPatient(
                    arm=str(rec["arm"]),
                    units=int(rec["units"]),
                    elapsed_wait_days=round(max(0.0, now_t - float(rec["queued_day"])), 3),
                    remaining_patience_days=round(max(1.0, float(rec["patience_end_day"]) - now_t), 3),
                    imd_decile=int(rec["imd_decile"]),
                    phq9_baseline=float(rec["phq9_baseline"]),
                )
                for rec in live_queue_registry.values()
            ]
            duals = (
                dict(router.dual_state_dict())  # type: ignore[attr-defined]
                if router is not None and hasattr(router, "dual_state_dict")
                else {"nu_pwp": 0.0, "nu_cbt": 0.0, "nu_nav": 0.0, "mu_deprived": 0.0}
            )
            captured_terminal_state.append(
                WarmStartClinicState(
                    epoch_day=float(cfg.epoch_start_day) + now_t,
                    active_slots=act_slots,
                    queued_patients=q_pats,
                    dual_prices=duals,
                )
            )

        env.process(arrival_scheduler())
        env.process(monitor_process())
        env.process(snapshot_capture_process())
        horizon_end = float(cfg.simulation_days) + max(0.0, float(horizon_extension_days))
        env.run(until=horizon_end)

        # Preserve strict CRN cohort identity for any extreme overflow cases still running at horizon_end
        for pid, meta in list(active_queued_meta.items()):
            if pid in completed_ids:
                continue
            (
                patient,
                rec_arm,
                asg_arm,
                ovr,
                e_obs,
                e_lat,
                m_props,
                q_snap,
                q_at,
                lat_u,
                prng,
            ) = meta
            waited_until_end = max(1.0, horizon_end - q_at)
            ep = make_reneged_episode(
                patient=patient,
                recommended_arm=rec_arm,
                assigned_arm=asg_arm,
                clinician_overridden=ovr,
                propensity_assigned=e_obs,
                latent_propensity_assigned=e_lat,
                propensities_all=m_props,
                wait_assessment_to_tx_days=waited_until_end,
                latent_instability=lat_u,
                rng=prng,
                arr_pwp_utilization=q_snap.pwp_utilization,
                arr_cbt_utilization=q_snap.cbt_utilization,
                arr_nav_utilization=q_snap.navigator_utilization,
                arr_cbt_queue_len=q_snap.cbt_queue_len,
            )
            completed_episodes.append(ep)
            completed_ids.add(pid)
            if router is not None:
                router.observe_outcome(ep)

        completed_episodes.sort(key=lambda item: item.arrival_day)
        summary = self._summarize(completed_episodes, daily_series, transition_counts)
        term_state = captured_terminal_state[-1] if captured_terminal_state else WarmStartClinicState()
        return summary, completed_episodes, term_state

    def _summarize(
        self,
        episodes: List[EpisodeOutcomeRecord],
        daily_series: List[Dict[str, float]],
        transition_counts: Dict[Tuple[str, str], int],
    ) -> SimulationSummary:
        n_total = len(episodes)
        if n_total == 0:
            return SimulationSummary(
                routing_mode=self.config.routing_mode.value,
                total_referrals=0,
                treated_count=0,
                reneged_count=0,
                completed_count=0,
                dropout_count=0,
                step_up_count=0,
                mean_wait_days=0.0,
                median_wait_days=0.0,
                p90_wait_days=0.0,
                cvar90_wait_days=0.0,
                mean_hidden_wait_days=0.0,
                breach_6w_rate=0.0,
                breach_18w_rate=0.0,
                pwp_caseload_utilization=0.0,
                cbt_caseload_utilization=0.0,
                navigator_caseload_utilization=0.0,
                recovery_rate_completers=0.0,
                recovery_rate_per_referral=0.0,
                reliable_improvement_rate=0.0,
                deterioration_rate=0.0,
                total_cost_gbp=0.0,
                cost_per_treated_gbp=0.0,
                total_qalys=0.0,
                net_monetary_benefit_gbp=0.0,
                imd_deprived_recovery_rate=0.0,
                imd_affluent_recovery_rate=0.0,
                imd_recovery_parity_ratio=1.0,
                imd_pdtx_guided_disparate_impact=1.0,
                imd_any_digital_disparate_impact=1.0,
                mean_dna_rate=0.0,
            )

        treated = [e for e in episodes if not e.reneged_before_tx]
        completed = [e for e in treated if not e.dropped_out]
        reneged_count = n_total - len(treated)
        dropout_count = sum(1 for e in treated if e.dropped_out)
        step_up_count = sum(1 for e in treated if e.stepped_up)

        waits = np.array([e.total_wait_days for e in episodes], dtype=float)
        sorted_waits = np.sort(waits)
        tail_start = max(0, int(math.floor(0.90 * len(sorted_waits))))
        cvar90_wait = float(sorted_waits[tail_start:].mean())
        hidden_waits = [e.hidden_wait_s1_to_s2_days for e in treated]

        breach_6w = sum(1 for w in waits if w > self.config.wait_target_6w_days) / n_total
        breach_18w = sum(1 for w in waits if w > self.config.wait_target_18w_days) / n_total

        active_days = daily_series[: int(self.config.simulation_days)] or daily_series
        pwp_util = float(np.mean([d["pwp_utilization"] for d in active_days])) if active_days else 0.0
        cbt_util = float(np.mean([d["cbt_utilization"] for d in active_days])) if active_days else 0.0
        nav_util = float(np.mean([d["navigator_utilization"] for d in active_days])) if active_days else 0.0

        rec_comp = sum(1 for e in completed if e.reliable_recovery) / max(1, len(completed))
        rec_ref = sum(1 for e in episodes if e.reliable_recovery) / n_total
        rel_imp = sum(1 for e in treated if e.reliable_improvement) / max(1, len(treated))
        det_rate = sum(1 for e in treated if e.deteriorated) / max(1, len(treated))

        total_dna = sum(e.dna_missed_sessions for e in treated)
        total_planned_sess = sum(e.sessions_low_intensity + e.sessions_high_intensity + e.dna_missed_sessions for e in treated)
        mean_dna_rate = total_dna / max(1, total_planned_sess)

        total_cost = sum(e.episode_cost_gbp for e in episodes)
        total_qalys = sum(e.qaly_gained for e in episodes)
        total_nmb = sum(e.net_monetary_benefit_gbp for e in episodes)

        tier_order = ("deprived_1_3", "middle_4_7", "affluent_8_10")
        subgroup_summaries: List[SubgroupOutcomeSummary] = []
        tier_map: Dict[str, SubgroupOutcomeSummary] = {}
        for tier in tier_order:
            grp = [e for e in episodes if e.imd_tier == tier]
            if not grp:
                continue
            grp_tx = [e for e in grp if not e.reneged_before_tx]
            grp_waits = np.array([e.total_wait_days for e in grp], dtype=float)
            s = SubgroupOutcomeSummary(
                group_name=tier,
                n_referrals=len(grp),
                n_treated=len(grp_tx),
                reneged_rate=round(sum(1 for e in grp if e.reneged_before_tx) / len(grp), 4),
                mean_wait_days=round(float(grp_waits.mean()), 2),
                p90_wait_days=round(float(np.percentile(grp_waits, 90)), 2),
                step_up_rate=round(sum(1 for e in grp_tx if e.stepped_up) / max(1, len(grp_tx)), 4),
                dropout_rate=round(sum(1 for e in grp_tx if e.dropped_out) / max(1, len(grp_tx)), 4),
                recovery_rate_treated=round(sum(1 for e in grp_tx if e.reliable_recovery) / max(1, len(grp_tx)), 4),
                recovery_rate_per_referral=round(sum(1 for e in grp if e.reliable_recovery) / len(grp), 4),
                deterioration_rate=round(sum(1 for e in grp_tx if e.deteriorated) / max(1, len(grp_tx)), 4),
                pdtx_guided_share=round(sum(1 for e in grp if e.assigned_arm == TreatmentArm.PDTX_GUIDED.value) / len(grp), 4),
                pdtx_navigator_share=round(sum(1 for e in grp if e.assigned_arm == TreatmentArm.PDTX_NAVIGATOR.value) / len(grp), 4),
                cbt_direct_share=round(sum(1 for e in grp if e.assigned_arm == TreatmentArm.STEP3_CBT.value) / len(grp), 4),
                mean_qaly=round(sum(e.qaly_gained for e in grp) / len(grp), 4),
                mean_cost_gbp=round(sum(e.episode_cost_gbp for e in grp) / len(grp), 2),
            )
            subgroup_summaries.append(s)
            tier_map[tier] = s

        dep = tier_map.get("deprived_1_3")
        aff = tier_map.get("affluent_8_10")
        dep_rec = dep.recovery_rate_per_referral if dep else rec_ref
        aff_rec = aff.recovery_rate_per_referral if aff else rec_ref
        parity_ratio = dep_rec / max(1e-6, aff_rec)

        dep_dig_guided = dep.pdtx_guided_share if dep else 0.0
        aff_dig_guided = aff.pdtx_guided_share if aff else 0.0
        guided_di = (dep_dig_guided / max(1e-6, aff_dig_guided)) if aff_dig_guided > 0 else 1.0

        dep_any_dig = ((dep.pdtx_guided_share + dep.pdtx_navigator_share) if dep else 0.0)
        aff_any_dig = ((aff.pdtx_guided_share + aff.pdtx_navigator_share) if aff else 0.0)
        any_dig_di = (dep_any_dig / max(1e-6, aff_any_dig)) if aff_any_dig > 0 else 1.0

        transitions = [
            StepUpTransition(source=src, target=dst, count=cnt)
            for (src, dst), cnt in sorted(transition_counts.items())
            if cnt > 0
        ]

        return SimulationSummary(
            routing_mode=self.config.routing_mode.value,
            total_referrals=n_total,
            treated_count=len(treated),
            reneged_count=reneged_count,
            completed_count=len(completed),
            dropout_count=dropout_count,
            step_up_count=step_up_count,
            mean_wait_days=round(float(waits.mean()), 2),
            median_wait_days=round(float(np.median(waits)), 2),
            p90_wait_days=round(float(np.percentile(waits, 90)), 2),
            cvar90_wait_days=round(cvar90_wait, 2),
            mean_hidden_wait_days=round(float(np.mean(hidden_waits)) if hidden_waits else 0.0, 2),
            breach_6w_rate=round(breach_6w, 4),
            breach_18w_rate=round(breach_18w, 4),
            pwp_caseload_utilization=round(pwp_util, 4),
            cbt_caseload_utilization=round(cbt_util, 4),
            navigator_caseload_utilization=round(nav_util, 4),
            recovery_rate_completers=round(rec_comp, 4),
            recovery_rate_per_referral=round(rec_ref, 4),
            reliable_improvement_rate=round(rel_imp, 4),
            deterioration_rate=round(det_rate, 4),
            total_cost_gbp=round(total_cost, 2),
            cost_per_treated_gbp=round(total_cost / max(1, len(treated)), 2),
            total_qalys=round(total_qalys, 2),
            net_monetary_benefit_gbp=round(total_nmb, 2),
            imd_deprived_recovery_rate=round(dep_rec, 4),
            imd_affluent_recovery_rate=round(aff_rec, 4),
            imd_recovery_parity_ratio=round(parity_ratio, 4),
            imd_pdtx_guided_disparate_impact=round(guided_di, 4),
            imd_any_digital_disparate_impact=round(any_dig_di, 4),
            mean_dna_rate=round(mean_dna_rate, 4),
            subgroup_summaries=subgroup_summaries,
            step_up_transitions=transitions,
            daily_series=daily_series,
        )


class GeneralPathwayGraphAdapter:
    """Demonstrates multi-domain generalizability of the multi-tier slot/caseload DES
    across Urgent & Emergency Care (UEC) and Elective Referral-to-Treatment (RTT) presets."""

    PRESETS: Dict[str, Dict[str, Any]] = {
        "stepped_care": {
            "label": "NHS Talking Therapies Stepped Care + PDTx",
            "tiers": ["Triage", "PDTx_Guided / PDTx_Navigator / Step2_PWP", "Week-4 Step-Up", "Step3_CBT"],
            "config_overrides": {},
        },
        "urgent_care": {
            "label": "Urgent & Emergency Care (UTC Digital Triage -> Same-Day -> Inpatient Bed)",
            "tiers": ["111/ED Front Door", "Digital Navigation / UTC Fast-Track", "Escalation", "Acute Medical Unit"],
            "config_overrides": {
                "annual_referrals": 2400,
                "pwp_fte": 8.0,
                "cbt_fte": 7.5,
                "navigator_fte": 3.0,
                "wait_target_6w_days": 14.0,
                "wait_target_18w_days": 42.0,
            },
        },
        "elective_rtt": {
            "label": "Elective RTT Pathway (Pre-hab Digital -> Outpatient Clinic -> Surgical Theatre)",
            "tiers": ["GP Referral", "Digital Pre-hab / Supported Self-Mgmt", "Clinical Review", "Specialist Surgical Slot"],
            "config_overrides": {
                "annual_referrals": 1950,
                "pwp_fte": 6.5,
                "cbt_fte": 6.5,
                "navigator_fte": 2.5,
                "wait_target_6w_days": 42.0,
                "wait_target_18w_days": 126.0,
            },
        },
    }

    @classmethod
    def run_adapter(
        cls,
        adapter_key: str,
        base_config: ExogenousPolicyConfig,
        router: Optional[RoutingPolicyProtocol] = None,
    ) -> Dict[str, Any]:
        preset = cls.PRESETS.get(adapter_key, cls.PRESETS["stepped_care"])
        cfg_dict = base_config.to_dict()
        cfg_dict.pop("routing_mode", None)
        cfg_dict.update(preset["config_overrides"])
        adapted_cfg = ExogenousPolicyConfig(routing_mode=base_config.routing_mode, **cfg_dict)
        sim = SteppedCareTwinSimulator(adapted_cfg)
        summary, episodes = sim.run(router=router)
        return {
            "adapter_key": adapter_key if adapter_key in cls.PRESETS else "stepped_care",
            "adapter_label": preset["label"],
            "tiers": preset["tiers"],
            "summary": summary.to_dict(),
            "episodes_count": len(episodes),
        }


def synthesize_warm_state_from_assimilated(
    base_config: ExogenousPolicyConfig,
    *,
    demand_multiplier: float = 1.0,
    capacity_factor: float = 1.0,
    reneging_factor: float = 1.0,
    spinup_days: int = 45,
    router: Optional[RoutingPolicyProtocol] = None,
    seed: int = 1042,
) -> WarmStartClinicState:
    """Spin up live caseload and queue state matching current assimilated SMC clinic conditions."""
    cfg_dict = base_config.to_dict()
    cfg_dict.pop("routing_mode", None)
    cfg_dict.update(
        {
            "simulation_days": int(max(15, spinup_days)),
            "demand_multiplier": float(demand_multiplier),
            "effective_pwp_capacity_factor": float(capacity_factor),
            "effective_cbt_capacity_factor": float(capacity_factor),
            "reneging_hazard_factor": float(reneging_factor),
            "seed": int(seed),
        }
    )
    warm_cfg = ExogenousPolicyConfig(routing_mode=base_config.routing_mode, **cfg_dict)
    _, _, warm_state = SteppedCareTwinSimulator(warm_cfg).run_with_state(
        router=router,
        horizon_extension_days=0.5,
    )
    warm_state.epoch_day = 0.0
    return warm_state
