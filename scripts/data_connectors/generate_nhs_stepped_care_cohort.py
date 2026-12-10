"""
NHS Stepped-Care Longitudinal Patient Cohort Generator
=====================================================
Generates a clinically and operationally realistic cohort of 5,000 patients
calibrated to NHS England Talking Therapies (IAPT) national benchmark statistics.

Outputs:
1. Parquet & CSV dataset: backend/data/processed/nhs_stepped_care_cohort.parquet
2. Database seeding option for closed-loop Bayesian learning and model health audits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import uuid
from datetime import datetime, timedelta, date
from pathlib import Path

import numpy as np
import pandas as pd

# Setup paths
REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


def generate_cohort(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    random.seed(seed)
    
    start_date = datetime(2025, 1, 1)
    
    records = []
    
    for i in range(n_samples):
        patient_id = f"NHS-PTX-{i+1:05d}"
        
        # Demographics
        age = int(np.clip(rng.normal(38.5, 13.5), 18, 79))
        if age <= 25:
            age_band = "18-25"
        elif age <= 40:
            age_band = "26-40"
        elif age <= 64:
            age_band = "41-64"
        else:
            age_band = "65+"
            
        gender_draw = rng.random()
        if gender_draw < 0.65:
            gender = "Female"
            gender_code = 0
        elif gender_draw < 0.99:
            gender = "Male"
            gender_code = 1
        else:
            gender = "Non-binary/Other"
            gender_code = 2
            
        # IMD Decile (1 = most deprived, 10 = least deprived)
        # NHS referrals have slight skew towards lower deciles
        imd_decile = int(np.clip(rng.choice(range(1, 11), p=[0.14, 0.13, 0.12, 0.11, 0.10, 0.09, 0.09, 0.08, 0.07, 0.07]), 1, 10))
        
        ethnicity = rng.choice(
            ["White British", "White Other", "Asian/Asian British", "Black/Black British", "Mixed/Other"],
            p=[0.74, 0.08, 0.09, 0.05, 0.04]
        )
        
        referral_source = rng.choice(
            ["GP Referral", "Self-referral", "Community/Secondary Care", "Occupational Health"],
            p=[0.55, 0.35, 0.07, 0.03]
        )
        
        primary_condition = rng.choice(
            ["Depression", "Generalized Anxiety (GAD)", "Mixed Anxiety & Depression", "Panic Disorder", "Social Anxiety", "PTSD/OCD"],
            p=[0.38, 0.32, 0.18, 0.05, 0.04, 0.03]
        )
        
        # Baseline severity (PHQ-9 0-27, GAD-7 0-21)
        base_phq = int(np.clip(rng.normal(15.2, 4.3), 5, 27))
        base_gad = int(np.clip(rng.normal(13.8, 3.9), 4, 21))
        
        comorbid_ltc = bool(rng.random() < (0.28 if age > 50 else 0.12))
        
        # Triage and Stepped Care Allocation:
        # Step 2: Mild to moderate (base_phq < 17 and base_gad < 15 and not PTSD/OCD)
        # Step 3: High severity or complex
        is_step2_eligible = (base_phq <= 17 and base_gad <= 15 and primary_condition not in ["PTSD/OCD"])
        
        # Policy triage allocation
        if is_step2_eligible:
            # 75% allocated to PDTx if eligible, unless digital exclusion / preference
            if rng.random() < 0.75:
                allocated_step = "Step 2"
                modality = "PDTx_guided_digital"
            else:
                allocated_step = "Step 2"
                modality = "Step2_guided_self_help"
        else:
            allocated_step = "Step 3"
            modality = "F2F_individual_CBT"
            
        # Clinician override:
        # e.g., patient requests F2F despite Step 2 eligibility (~10%), or severe complexity
        clinician_override = False
        override_reason = None
        if allocated_step == "Step 2" and rng.random() < 0.11:
            clinician_override = True
            allocated_step = "Step 3"
            modality = "F2F_individual_CBT"
            override_reason = rng.choice(["patient_digital_preference", "clinical_complexity", "risk_factors", "severe_social_isolation"])
        elif allocated_step == "Step 3" and is_step2_eligible and rng.random() < 0.04:
            clinician_override = True
            allocated_step = "Step 2"
            modality = "PDTx_guided_digital"
            override_reason = "rapid_access_request"
            
        # Referral timestamp spread across year
        ref_offset_days = int(rng.uniform(0, 365))
        referral_date = start_date + timedelta(days=ref_offset_days)
        
        # Wait times:
        # Assessment wait (Triage): mean 14 days
        assessment_wait_days = int(np.clip(rng.exponential(14.0), 2, 70))
        
        # Treatment wait:
        # Digital PDTx has near-instant onboarding (mean 3 days)
        # F2F CBT has specialist queue wait (mean 32 days, higher in lower IMD / understaffed areas)
        if "PDTx" in modality:
            treatment_wait_days = int(np.clip(rng.exponential(3.5), 1, 14))
        else:
            wait_mult = 1.2 if imd_decile <= 3 else 1.0
            treatment_wait_days = int(np.clip(rng.normal(32.0 * wait_mult, 12.0), 7, 120))
            
        total_wait_days = assessment_wait_days + treatment_wait_days
        wait_breach_6w = bool(total_wait_days > 42)
        wait_breach_18w = bool(total_wait_days > 126)
        
        # Course Completion & Outcomes:
        # Calibrated to NHS Talking Therapies:
        # Completers: ~65%
        # Dropout: ~35% (higher in IMD 1-3 if unsupported, lower in PDTx with proactive PWP follow-up)
        dropout_prob = 0.32 if "PDTx" in modality else 0.36
        if imd_decile <= 3:
            dropout_prob += 0.06
        elif imd_decile >= 8:
            dropout_prob -= 0.04
            
        did_dropout = bool(rng.random() < dropout_prob)
        
        if did_dropout:
            completion_status = rng.choice(["Dropped Out Early (1-2 sessions)", "Dropped Out Late (3+ sessions)"], p=[0.65, 0.35])
            sessions_attended = int(rng.integers(1, 3) if "Early" in completion_status else rng.integers(3, 5))
            digital_modules = int(rng.integers(0, 3)) if "PDTx" in modality else 0
            
            # Limited improvement or slight worsening
            phq_delta = int(np.clip(rng.normal(2.0, 2.5), -3, 6))
            gad_delta = int(np.clip(rng.normal(1.8, 2.2), -2, 5))
        else:
            completion_status = "Finished Course"
            if "PDTx" in modality:
                sessions_attended = int(np.clip(rng.normal(5.8, 1.4), 4, 10))
                digital_modules = int(np.clip(rng.normal(7.2, 1.1), 5, 8))
            else:
                sessions_attended = int(np.clip(rng.normal(8.6, 2.2), 6, 16))
                digital_modules = 0
                
            # Meaningful clinical improvement
            # Completers achieve NHS target of ~51% clinical recovery
            recovers_draw = rng.random() < 0.52
            if recovers_draw:
                final_target_phq = int(rng.integers(2, 9))
                final_target_gad = int(rng.integers(1, 7))
                phq_delta = base_phq - final_target_phq
                gad_delta = base_gad - final_target_gad
            else:
                phq_delta = int(np.clip(rng.normal(5.5, 2.8), 1, base_phq - 10))
                gad_delta = int(np.clip(rng.normal(4.8, 2.4), 1, base_gad - 8))
            
        final_phq = max(0, min(27, base_phq - phq_delta))
        final_gad = max(0, min(21, base_gad - gad_delta))
        
        actual_phq_change = base_phq - final_phq
        actual_gad_change = base_gad - final_gad
        
        # NHS Standard definitions:
        # Reliable Improvement: >=6 pts drop on PHQ-9 OR >=4 pts drop on GAD-7, with no worsening (<=1 increase on either)
        reliable_improvement = bool((actual_phq_change >= 6 or actual_gad_change >= 4) and (actual_phq_change >= -1 and actual_gad_change >= -1))
        
        # Clinical Recovery: final_phq < 10 and final_gad < 8 (for those who started at/above clinical threshold)
        at_caseness_baseline = bool(base_phq >= 10 or base_gad >= 8)
        clinical_recovery = bool(at_caseness_baseline and (final_phq < 10 and final_gad < 8))
        
        # Reliable Recovery: Both
        reliable_recovery = bool(reliable_improvement and clinical_recovery)
        
        # Relapse within 6 months
        relapse_prob = 0.18 if reliable_recovery else (0.35 if reliable_improvement else 0.52)
        relapse_6m = bool(rng.random() < relapse_prob)
        
        # Health Economics:
        # Cost per episode
        if "PDTx" in modality:
            episode_cost_gbp = 420.0 + (sessions_attended * 35.0)  # software license + PWP support hours
        elif "Step2" in modality:
            episode_cost_gbp = 680.0 + (sessions_attended * 65.0)
        else:
            episode_cost_gbp = 1200.0 + (sessions_attended * 145.0)  # specialist Band 7 CBT clinician
            
        # QALY gained (mapped from PHQ-9 change using standard Revicki / Ara EQ-5D health utility crosswalk)
        utility_gain_annual = np.clip(actual_phq_change * 0.015 + actual_gad_change * 0.011, -0.05, 0.40)
        duration_years = 1.0 if not relapse_6m else 0.5
        qaly_gained = round(float(utility_gain_annual * duration_years), 4)
        
        records.append({
            "patient_id": patient_id,
            "referral_date": referral_date.strftime("%Y-%m-%d"),
            "age": age,
            "age_band": age_band,
            "gender": gender,
            "gender_code": gender_code,
            "imd_decile": imd_decile,
            "ethnicity": ethnicity,
            "referral_source": referral_source,
            "primary_condition": primary_condition,
            "baseline_phq9": base_phq,
            "baseline_gad7": base_gad,
            "comorbid_ltc": comorbid_ltc,
            "allocated_step": allocated_step,
            "treatment_modality": modality,
            "clinician_override": clinician_override,
            "override_reason": override_reason or "none",
            "assessment_wait_days": assessment_wait_days,
            "treatment_wait_days": treatment_wait_days,
            "total_wait_days": total_wait_days,
            "wait_breach_6w": wait_breach_6w,
            "wait_breach_18w": wait_breach_18w,
            "completion_status": completion_status,
            "sessions_attended": sessions_attended,
            "digital_modules_completed": digital_modules,
            "final_phq9": final_phq,
            "final_gad7": final_gad,
            "phq9_change": actual_phq_change,
            "gad7_change": actual_gad_change,
            "reliable_improvement": reliable_improvement,
            "clinical_recovery": clinical_recovery,
            "reliable_recovery": reliable_recovery,
            "relapse_6m": relapse_6m,
            "episode_cost_gbp": round(episode_cost_gbp, 2),
            "qaly_gained": qaly_gained
        })
        
    df = pd.DataFrame(records)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate NHS Stepped-Care Patient Cohort")
    parser.add_argument("--samples", type=int, default=5000, help="Number of patient episodes (default: 5000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output-dir", type=str, default="backend/data/processed", help="Output directory")
    parser.add_argument("--seed-database", action="store_true", help="Seed sqlite database with decisions & feedback")
    args = parser.parse_args()
    
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating NHS Stepped-Care Cohort (n={args.samples}, seed={args.seed})...")
    df = generate_cohort(n_samples=args.samples, seed=args.seed)
    
    parquet_path = out_dir / "nhs_stepped_care_cohort.parquet"
    csv_path = out_dir / "nhs_stepped_care_cohort.csv"
    
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    
    # Print clinical validation summaries matching NHS England IAPT targets
    print("\n=== Cohort Validation Against NHS England Standards ===")
    print(f"Total Patient Episodes: {len(df):,}")
    print(f"Modality Split:")
    for mod, count in df["treatment_modality"].value_counts().items():
        print(f"  - {mod}: {count:,} ({count/len(df)*100:.1f}%)")
    print(f"Mean Wait Time: {df['total_wait_days'].mean():.1f} days (6w breach: {df['wait_breach_6w'].mean()*100:.1f}%, 18w breach: {df['wait_breach_18w'].mean()*100:.1f}%)")
    print(f"Course Finished: {(df['completion_status'] == 'Finished Course').mean()*100:.1f}%")
    print(f"Reliable Improvement: {df['reliable_improvement'].mean()*100:.1f}% (NHS Benchmark: ~66.8%)")
    print(f"Clinical Recovery: {df['clinical_recovery'].mean()*100:.1f}% (NHS Benchmark: ~51.2%)")
    print(f"Reliable Recovery: {df['reliable_recovery'].mean()*100:.1f}% (NHS Benchmark: ~48.5%)")
    print(f"Mean Cost: £{df['episode_cost_gbp'].mean():.2f}")
    print(f"Mean QALY Gained: {df['qaly_gained'].mean():.4f}")
    print(f"Saved: {parquet_path}")
    print(f"Saved: {csv_path}")
    
    if args.seed_database:
        seed_database(df)


def seed_database(df: pd.DataFrame, max_rows: int = 1000):
    """Seed SQLite database with decisions and feedback for closed-loop learning."""
    from database import models
    from database.config import SessionLocal
    
    db = SessionLocal()
    try:
        print(f"\nSeeding {min(len(df), max_rows)} patients and outcome feedback into database...")
        # Clear previous cohort seeds
        db.query(models.LearningFeedback).filter(models.LearningFeedback.feedback_reason.like("cohort_seed:%")).delete(synchronize_session=False)
        db.query(models.ClinicalDecision).filter(models.ClinicalDecision.recommendation_rationale.like("cohort_seed:%")).delete(synchronize_session=False)
        db.query(models.OutcomeObservation).filter(models.OutcomeObservation.data_source == "nhs_stepped_care_cohort").delete(synchronize_session=False)
        db.commit()
        
        sample_df = df.head(max_rows)
        for _, row in sample_df.iterrows():
            pt_id = str(uuid.uuid4())
            dec_id = str(uuid.uuid4())
            
            # Create decision
            decision = models.ClinicalDecision(
                id=dec_id,
                patient_id=pt_id,
                decision_type="stepped_care_allocation",
                recommended_action="pdtx" if "PDTx" in row["treatment_modality"] else "f2f_cbt",
                recommendation_rationale="cohort_seed:stepped_care_model",
                model_version="v2.2_calibrated",
                model_confidence=0.82 if row["reliable_recovery"] else 0.68,
                overridden=bool(row["clinician_override"]),
                override_reason=row["override_reason"] if row["clinician_override"] else None,
                decision_date=datetime.strptime(row["referral_date"], "%Y-%m-%d"),
            )
            db.add(decision)
            
            # Create outcome observation for Bayesian prior updating
            obs_success = bool(row["reliable_recovery"])
            param_key = "success_rate_pdtx" if "PDTx" in row["treatment_modality"] else "success_rate_f2f"
            
            obs = models.OutcomeObservation(
                id=str(uuid.uuid4()),
                parameter_name=param_key,
                success=obs_success,
                patient_id=pt_id,
                treatment_allocation_id=dec_id,
                pathway_type="pdtx" if "PDTx" in row["treatment_modality"] else "f2f",
                severity_at_start="moderate" if row["baseline_phq9"] < 17 else "severe",
                age_group=row["age_band"],
                phq9_start=int(row["baseline_phq9"]),
                phq9_end=int(row["final_phq9"]),
                sessions_completed=int(row["sessions_attended"]),
                data_source="nhs_stepped_care_cohort",
                observed_at=datetime.strptime(row["referral_date"], "%Y-%m-%d") + timedelta(days=int(row["total_wait_days"]) + 60),
                incorporated=False,
            )
            db.add(obs)
            
            # Create structured learning feedback
            feedback = models.LearningFeedback(
                id=str(uuid.uuid4()),
                feedback_type="observed_outcome",
                patient_id=pt_id,
                decision_id=dec_id,
                original_prediction={"recommended_action": decision.recommended_action, "confidence": decision.model_confidence},
                original_confidence=decision.model_confidence,
                feedback_reason="cohort_seed:longitudinal_outcome",
                feedback_category="clinical_outcome",
                observed_outcome={
                    "success": obs_success,
                    "reliable_improvement": bool(row["reliable_improvement"]),
                    "clinical_recovery": bool(row["clinical_recovery"]),
                    "phq9_change": int(row["phq9_change"]),
                    "gad7_change": int(row["gad7_change"]),
                    "imd_decile": int(row["imd_decile"]),
                    "completion_status": row["completion_status"],
                },
                provided_by="NHS_Talking_Therapies_Audit",
                incorporated=False,
            )
            db.add(feedback)
            
        db.commit()
        print("Database successfully seeded with calibrated longitudinal feedback!")
    except Exception as e:
        db.rollback()
        print(f"Error seeding database: {e}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
