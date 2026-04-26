"""
01_cohort_construction.py
=========================
Builds the ESI 4-5 analytic cohort from MIMIC-IV-ED v2.2 raw tables.

Input:  MIMIC-IV-ED CSV files (edstays, triage, pyxis, medrecon, patients)
Output: cohort_esi45.csv — 28,104 rows (pre missing-feature exclusion)

NOTE: This script documents the cohort construction pipeline for
reproducibility. To run it, you need the raw MIMIC-IV-ED v2.2 files
downloaded from PhysioNet (requires credentialed access).

If you already have cohort_esi45.csv, skip to 02_model_training.py.

Reference: results_handoff_stage0.md (locked cohort definition)
"""

import pandas as pd
import numpy as np
import re
import os

# =============================================================================
# Configuration
# =============================================================================

# Paths — adjust to your MIMIC-IV-ED download location
MIMIC_ED_DIR = os.environ.get("MIMIC_ED_DIR", "./mimic-iv-ed/2.2/ed/")
MIMIC_HOSP_DIR = os.environ.get("MIMIC_HOSP_DIR", "./mimic-iv/3.1/hosp/")
OUTPUT_PATH = "../cohort_esi45.csv"

RANDOM_SEED = 42

# Physiologic bounds for vital sign cleaning
VITAL_BOUNDS = {
    "temperature": (92, 108),    # °F
    "heartrate": (30, 220),      # bpm
    "o2sat": (50, 100),          # %
    "sbp": (50, 260),            # mmHg
    "dbp": (20, 180),            # mmHg
}

# OTC medications excluded from "non-trivial" medication criterion
OTC_PATTERNS = [
    r"acetaminophen(?!.*oxycodone)(?!.*hydrocodone)(?!.*codeine)",
    r"ibuprofen",
    r"aspirin",
    r"saline",
    r"dextrose",
    r"sodium chloride",
]

# Chief complaint regex categories (19 categories + "other")
CC_CATEGORIES = {
    "extremity_injury": r"(ankle|knee|foot|toe|wrist|hand|finger|shoulder|elbow|arm|leg|hip|shin|calf|thumb|forearm)\s*(pain|injury|injur|swollen|swelling|sprain|strain|fracture|broken|hurt|twisted|fx)",
    "laceration_wound": r"(laceration|lac\b|cut\b|wound|stab|puncture|avulsion|skin tear|bite.*hand|bite.*finger)",
    "back_neck_pain": r"(back|lumbar|neck|cervical|spine|spinal)\s*(pain|ache|injury|strain|spasm)",
    "ent_ear_eye": r"(ear\s*pain|ear\s*ache|earache|otitis|eye\s*pain|eye\s*injury|eye\s*swollen|conjunctiv|foreign\s*body.*eye|sore\s*throat|pharyngitis|tonsil|strep|nosebleed|epistaxis|nasal|sinus)",
    "fall_trauma": r"(fall|fell|mva|mvc|motor\s*vehicle|assault|assaulted|head\s*injury|head\s*trauma|concussion|struck|hit\s*by)",
    "skin_rash": r"(rash|hives|urticaria|cellulitis|abscess|skin\s*infection|dermatit|eczema|psoriasis|bug\s*bite|insect\s*bite|itching|pruritus)",
    "urinary_abdominal": r"(dysuria|urinary|uti\b|abd.*pain|abdominal|stomach\s*pain|nausea|vomit|diarrhea|constipat|flank\s*pain)",
    "animal_bite_rabies": r"(animal\s*bite|dog\s*bite|cat\s*bite|rabies|bat\s*exposure|raccoon)",
    "dental": r"(dental|tooth|toothache|molar|wisdom\s*tooth|jaw\s*pain|mandib)",
    "suture_staple_removal": r"(suture\s*remov|staple\s*remov|stitch\s*remov|suture\s*check|wound\s*check|wound\s*recheck)",
    "respiratory": r"(cough|shortness\s*of\s*breath|sob\b|dyspnea|wheez|bronchit|asthma\s*exacerb|flu|influenza|ili\b|upper\s*resp)",
    "med_refill": r"(med\s*refill|medication\s*refill|prescription\s*refill|rx\s*refill|refill\s*med|need\s*prescription)",
    "alcohol_substance": r"(alcohol|intoxicat|etoh|drunk|withdrawal|detox|substance|overdose|od\b)",
    "headache": r"(headache|migraine|head\s*ache|cephalgia)",
    "genitourinary": r"(testicular|scrotal|vaginal\s*bleed|vaginal\s*discharge|penile|genital|std\b|sti\b|pelvic\s*pain)",
    "vaccine_exposure": r"(vaccine|vaccination|immunization|tetanus|td\b|tdap|exposure|needle\s*stick|occupational\s*exposure)",
    "psychiatric": r"(anxiety|panic|depression|suicid|psych|mental\s*health|insomnia|agitat)",
    "chest_pain_cardiac": r"(chest\s*pain|palpitation|tachycardia|bradycardia|irregular\s*heart|afib|atrial\s*fib)",
}


# =============================================================================
# Step 1: Load and merge MIMIC-IV-ED tables
# =============================================================================

def load_mimic_tables():
    """Load raw MIMIC-IV-ED tables and merge into a single ED encounter frame."""
    print("Loading MIMIC-IV-ED tables...")

    edstays = pd.read_csv(os.path.join(MIMIC_ED_DIR, "edstays.csv.gz"))
    triage = pd.read_csv(os.path.join(MIMIC_ED_DIR, "triage.csv.gz"))
    pyxis = pd.read_csv(os.path.join(MIMIC_ED_DIR, "pyxis.csv.gz"))
    medrecon = pd.read_csv(os.path.join(MIMIC_ED_DIR, "medrecon.csv.gz"))
    patients = pd.read_csv(os.path.join(MIMIC_HOSP_DIR, "patients.csv.gz"))

    # Merge triage onto edstays
    df = edstays.merge(triage, on=["subject_id", "stay_id"], how="left")

    # Add patient age
    df = df.merge(
        patients[["subject_id", "anchor_age"]],
        on="subject_id",
        how="left",
    )

    print(f"  Total ED encounters: {len(df):,}")
    return df, pyxis, medrecon


# =============================================================================
# Step 2: Apply inclusion/exclusion criteria
# =============================================================================

def apply_inclusion_exclusion(df):
    """Filter to adult ESI 4-5 encounters, exclude LWBS/AMA."""
    # Adult only
    df = df[df["anchor_age"] >= 18].copy()
    print(f"  After age >= 18: {len(df):,}")

    # ESI 4 or 5
    df = df[df["acuity"].isin([4, 5])].copy()
    print(f"  After ESI 4-5 filter: {len(df):,}")

    # Exclude undefined outcomes
    exclude_disp = [
        "LEFT WITHOUT BEING SEEN",
        "ELOPED",
        "LEFT AGAINST MEDICAL ADVICE",
    ]
    df = df[~df["disposition"].isin(exclude_disp)].copy()
    print(f"  After LWBS/AMA exclusion: {len(df):,}")

    return df


# =============================================================================
# Step 3: Compute outcome label
# =============================================================================

def compute_outcome(df, pyxis):
    """
    Composite 'needed the ED' label (y=1 if ANY criterion met):
      (a) Admitted or transferred
      (b) Linked to hospitalization via hadm_id
      (c) >= 1 non-trivial Pyxis medication dispensed
      (d) ED LOS >= 4 hours
    """
    # Compute LOS in hours
    df["intime"] = pd.to_datetime(df["intime"])
    df["outtime"] = pd.to_datetime(df["outtime"])
    df["los_hours"] = (df["outtime"] - df["intime"]).dt.total_seconds() / 3600

    # Criterion (a): Admitted or transferred
    df["crit_a_admitted_transfer"] = df["disposition"].isin(["ADMITTED", "TRANSFER"])

    # Criterion (b): Linked hospitalization
    df["crit_b_linked_hadm"] = df["hadm_id"].notna()

    # Criterion (d): LOS >= 4 hours
    df["crit_d_los_4h"] = df["los_hours"] >= 4

    # Criterion (c): Non-trivial Pyxis medication
    otc_regex = "|".join(OTC_PATTERNS)
    pyxis_stays = pyxis[pyxis["stay_id"].isin(df["stay_id"])].copy()
    pyxis_stays["is_otc"] = pyxis_stays["name"].str.lower().str.contains(
        otc_regex, regex=True, na=False
    )
    nontrivial = (
        pyxis_stays[~pyxis_stays["is_otc"]]
        .groupby("stay_id")
        .size()
        .reset_index(name="n_nontrivial_meds")
    )
    df = df.merge(nontrivial, on="stay_id", how="left")
    df["n_nontrivial_meds"] = df["n_nontrivial_meds"].fillna(0).astype(int)
    df["crit_c_nontrivial_med"] = df["n_nontrivial_meds"] > 0

    # Combined outcome
    df["needed_ED"] = (
        df["crit_a_admitted_transfer"]
        | df["crit_b_linked_hadm"]
        | df["crit_c_nontrivial_med"]
        | df["crit_d_los_4h"]
    )

    pos_rate = df["needed_ED"].mean()
    print(f"  Positive rate ('needed ED'): {pos_rate:.1%}")
    print(f"    (a) Admitted/transferred: {df['crit_a_admitted_transfer'].mean():.1%}")
    print(f"    (b) Linked hospitalization: {df['crit_b_linked_hadm'].mean():.1%}")
    print(f"    (c) Non-trivial medication: {df['crit_c_nontrivial_med'].mean():.1%}")
    print(f"    (d) LOS >= 4h: {df['crit_d_los_4h'].mean():.1%}")

    return df


# =============================================================================
# Step 4: Engineer features
# =============================================================================

def map_chief_complaint(cc_text):
    """Map a single chief complaint string to one of 19 categories or 'other'."""
    if pd.isna(cc_text):
        return "other"
    cc_lower = str(cc_text).lower().strip()
    for category, pattern in CC_CATEGORIES.items():
        if re.search(pattern, cc_lower):
            return category
    return "other"


def engineer_features(df, medrecon):
    """Add derived features: cc_category, pain_num, n_home_meds."""

    # Chief complaint category mapping
    df["chief_first"] = df["chiefcomplaint"].str.lower().str.strip()
    df["cc_category"] = df["chief_first"].apply(map_chief_complaint)
    coverage = (df["cc_category"] != "other").mean()
    print(f"  Chief complaint regex coverage: {coverage:.1%}")

    # Pain score: parse numeric from free-text pain field
    df["pain_num"] = pd.to_numeric(df["pain"], errors="coerce")

    # Home medication count from medrecon table
    home_meds = (
        medrecon[medrecon["subject_id"].isin(df["subject_id"])]
        .groupby("stay_id")["name"]
        .nunique()
        .reset_index(name="n_home_meds")
    )
    df = df.merge(home_meds, on="stay_id", how="left")
    df["n_home_meds"] = df["n_home_meds"].fillna(0).astype(int)

    # Apply physiologic-bound cleaning (out-of-bounds → NaN)
    for col, (lo, hi) in VITAL_BOUNDS.items():
        mask = (df[col] < lo) | (df[col] > hi)
        n_cleaned = mask.sum()
        if n_cleaned > 0:
            print(f"    {col}: {n_cleaned} values outside [{lo}, {hi}] → NaN")
        df.loc[mask, col] = np.nan

    return df


# =============================================================================
# Main pipeline
# =============================================================================

def main():
    print("=" * 60)
    print("Paper 1 — Cohort Construction")
    print("=" * 60)

    # Check if raw MIMIC files exist
    if not os.path.exists(os.path.join(MIMIC_ED_DIR, "edstays.csv.gz")):
        print(
            f"\nMIMIC-IV-ED files not found at {MIMIC_ED_DIR}."
            "\nThis script requires raw MIMIC-IV-ED v2.2 tables from PhysioNet."
            "\nIf you already have cohort_esi45.csv, skip to 02_model_training.py."
        )
        return

    df, pyxis, medrecon = load_mimic_tables()
    df = apply_inclusion_exclusion(df)
    df = compute_outcome(df, pyxis)
    df = engineer_features(df, medrecon)

    # Save pre-exclusion cohort (28,104 rows; missing-feature exclusion
    # is applied in 02_model_training.py)
    cols_to_save = [
        "subject_id", "stay_id", "hadm_id", "acuity", "gender", "race",
        "anchor_age", "intime", "outtime", "los_hours", "disposition",
        "arrival_transport", "temperature", "heartrate", "resprate",
        "o2sat", "sbp", "dbp", "pain", "chiefcomplaint",
        "crit_a_admitted_transfer", "crit_b_linked_hadm", "crit_d_los_4h",
        "n_nontrivial_meds", "crit_c_nontrivial_med", "needed_ED",
        "chief_first", "cc_category", "pain_num", "n_home_meds",
    ]
    df_out = df[[c for c in cols_to_save if c in df.columns]]
    df_out.to_csv(OUTPUT_PATH, index=False)

    print(f"\n✅ Cohort saved to {OUTPUT_PATH}")
    print(f"   Rows: {len(df_out):,}")
    print(f"   Columns: {len(df_out.columns)}")
    print(f"   Unique patients: {df_out['subject_id'].nunique():,}")


if __name__ == "__main__":
    main()
