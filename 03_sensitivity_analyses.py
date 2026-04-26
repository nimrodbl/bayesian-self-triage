"""
03_sensitivity_analyses.py
==========================
Four pre-specified sensitivity analyses:
  (a) LOS threshold: 3h, 4h, 6h
  (b) ESI subgroup: ESI-4 vs ESI-5
  (c) Injury/imaging category exclusion
  (d) Text encoding: regex vs LSA vs combined

Input:  ../cohort_esi45.csv, ../model_results_intermediate.json
Output: Updates ../model_results_intermediate.json with sensitivity results
        ../test_predictions_lsa.csv

Reference: results_handoff_stage1.md §6
"""

import json
import warnings
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
)
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
N_BOOTSTRAP = 2000

FEATURES_CONTINUOUS = [
    "anchor_age", "temperature", "heartrate", "o2sat",
    "sbp", "dbp", "pain_num", "n_home_meds",
]
FEATURES_CATEGORICAL = ["gender", "cc_category", "acuity", "arrival_transport"]

VITAL_BOUNDS = {
    "temperature": (92, 108),
    "heartrate": (30, 220),
    "o2sat": (50, 100),
    "sbp": (50, 260),
    "dbp": (20, 180),
}


def load_and_clean():
    df = pd.read_csv("../cohort_esi45.csv")
    for col, (lo, hi) in VITAL_BOUNDS.items():
        mask = (df[col] < lo) | (df[col] > hi)
        df.loc[mask, col] = np.nan
    all_features = FEATURES_CONTINUOUS + FEATURES_CATEGORICAL
    df = df.dropna(subset=all_features).copy()
    return df


def encode_features(df):
    encoders = {}
    for col in FEATURES_CATEGORICAL:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


def subject_split(df):
    y = df["needed_ED"].astype(int).values
    groups = df["subject_id"].values
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_SEED)
    train_idx, temp_idx = next(gss1.split(df, y, groups))
    df_temp = df.iloc[temp_idx]
    y_temp = y[temp_idx]
    groups_temp = groups[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_SEED)
    cal_idx_rel, test_idx_rel = next(gss2.split(df_temp, y_temp, groups_temp))
    cal_idx = temp_idx[cal_idx_rel]
    test_idx = temp_idx[test_idx_rel]
    return df.iloc[train_idx].copy(), df.iloc[cal_idx].copy(), df.iloc[test_idx].copy()


def train_nb_combined(train, cal, test, cont_features=None, cat_features_enc=None):
    """Train combined Gaussian+Categorical NB with Platt scaling. Returns calibrated proba."""
    if cont_features is None:
        cont_features = FEATURES_CONTINUOUS
    if cat_features_enc is None:
        cat_features_enc = [c + "_enc" for c in FEATURES_CATEGORICAL]

    y_train = train["needed_ED"].astype(int).values
    y_cal = cal["needed_ED"].astype(int).values
    y_test = test["needed_ED"].astype(int).values

    gnb = GaussianNB()
    gnb.fit(train[cont_features].values, y_train)

    cnb = CategoricalNB()
    cnb.fit(train[cat_features_enc].values, y_train)

    def combined_proba(X_cont, X_cat):
        log_g = gnb.predict_log_proba(X_cont)
        log_c = cnb.predict_log_proba(X_cat)
        log_prior = np.log(gnb.class_prior_)
        combined = log_g + log_c - log_prior
        log_norm = combined - np.logaddexp(combined[:, 0], combined[:, 1])[:, np.newaxis]
        return np.exp(log_norm)[:, 1]

    # Platt scaling
    from sklearn.linear_model import LogisticRegression
    proba_cal = combined_proba(cal[cont_features].values, cal[cat_features_enc].values)
    platt = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    platt.fit(proba_cal.reshape(-1, 1), y_cal)

    proba_test_raw = combined_proba(test[cont_features].values, test[cat_features_enc].values)
    proba_test = platt.predict_proba(proba_test_raw.reshape(-1, 1))[:, 1]

    return proba_test, y_test


def bootstrap_ci(y_true, proba, n_boot=N_BOOTSTRAP):
    rng = np.random.RandomState(RANDOM_SEED)
    n = len(y_true)
    aurocs, auprcs = [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        y_b, p_b = y_true[idx], proba[idx]
        if len(np.unique(y_b)) < 2:
            continue
        aurocs.append(roc_auc_score(y_b, p_b))
        auprcs.append(average_precision_score(y_b, p_b))
    return {
        "auroc_lo": float(np.percentile(aurocs, 2.5)),
        "auroc_hi": float(np.percentile(aurocs, 97.5)),
        "auprc_lo": float(np.percentile(auprcs, 2.5)),
        "auprc_hi": float(np.percentile(auprcs, 97.5)),
    }


def metrics(y_true, proba):
    return {
        "auroc": float(roc_auc_score(y_true, proba)),
        "auprc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
    }


# =============================================================================
# Sensitivity A: LOS threshold
# =============================================================================

def sensitivity_los(df_raw):
    """Retrain NB with different LOS thresholds in outcome criterion (d)."""
    print("\n--- Sensitivity A: LOS Threshold ---")
    results = {}
    for hours in [3, 4, 6]:
        df = df_raw.copy()
        df["crit_d_los"] = df["los_hours"] >= hours
        df["needed_ED"] = (
            df["crit_a_admitted_transfer"]
            | df["crit_b_linked_hadm"]
            | df["crit_c_nontrivial_med"]
            | df["crit_d_los"]
        )
        df, _ = encode_features(df)
        train, cal, test = subject_split(df)
        proba, y_test = train_nb_combined(train, cal, test)
        m = metrics(y_test, proba)
        pos_rate = float(df["needed_ED"].mean())
        results[f"{hours}h"] = {**m, "positive_rate": pos_rate, "n_model": len(df)}
        print(f"  ≥{hours}h: pos_rate={pos_rate:.3f}, AUROC={m['auroc']:.4f}, "
              f"AUPRC={m['auprc']:.4f}, Brier={m['brier']:.4f}")
    return results


# =============================================================================
# Sensitivity B: ESI subgroup
# =============================================================================

def sensitivity_esi_subgroup(df):
    """Evaluate NB separately on ESI-4 and ESI-5 subgroups (full cohort model)."""
    print("\n--- Sensitivity B: ESI Subgroup ---")
    df, _ = encode_features(df)
    train, cal, test = subject_split(df)
    proba, y_test = train_nb_combined(train, cal, test)

    results = {}
    for esi in [4, 5]:
        mask = test["acuity"] == esi
        y_sub = y_test[mask.values]
        p_sub = proba[mask.values]
        m = metrics(y_sub, p_sub)
        ci = bootstrap_ci(y_sub, p_sub)
        key = f"ESI-{esi}"
        results[key] = {
            **m, **ci,
            "n_test": int(mask.sum()),
            "pos_rate": float(y_sub.mean()),
        }
        print(f"  {key}: n={mask.sum()}, AUROC={m['auroc']:.3f} "
              f"[{ci['auroc_lo']:.3f}–{ci['auroc_hi']:.3f}]")

    # Also full ESI subgroup analysis (trained on each subgroup separately)
    for esi in [4, 5]:
        df_sub = df[df["acuity"] == esi].copy()
        train_s, cal_s, test_s = subject_split(df_sub)
        proba_s, y_s = train_nb_combined(train_s, cal_s, test_s)
        m = metrics(y_s, proba_s)
        print(f"  ESI-{esi} (separate model): n={len(df_sub)}, AUROC={m['auroc']:.3f}")

    return results


# =============================================================================
# Sensitivity C: Injury/imaging exclusion
# =============================================================================

def sensitivity_injury_exclusion(df):
    """Test whether AUROC ceiling is driven by imaging-dependent categories."""
    print("\n--- Sensitivity C: Injury/Imaging Exclusion ---")

    injury_cats = ["extremity_injury", "fall_trauma"]
    procedural_cats = ["laceration_wound", "suture_staple_removal"]

    configs = {
        "baseline_full": None,
        "exclude_injury_trauma": injury_cats,
        "only_injury_trauma": None,  # special handling
        "exclude_injury_procedural": injury_cats + procedural_cats,
    }

    results = {}
    for name, exclude_cats in configs.items():
        df_sub = df.copy()
        if name == "only_injury_trauma":
            df_sub = df_sub[df_sub["cc_category"].isin(injury_cats)].copy()
        elif exclude_cats:
            df_sub = df_sub[~df_sub["cc_category"].isin(exclude_cats)].copy()

        df_sub, _ = encode_features(df_sub)
        train, cal, test = subject_split(df_sub)
        proba, y_test = train_nb_combined(train, cal, test)
        m = metrics(y_test, proba)
        results[name] = {
            **m,
            "n": len(df_sub),
            "pos_rate": float(df_sub["needed_ED"].mean()),
        }
        print(f"  {name}: n={len(df_sub):,}, AUROC={m['auroc']:.3f}, AUPRC={m['auprc']:.3f}")

    return results


# =============================================================================
# Sensitivity D: Text encoding (LSA substitute for ClinicalBERT)
# =============================================================================

def sensitivity_lsa(df):
    """
    Compare regex-based cc_category against LSA embeddings of raw chief complaint.
    TF-IDF (word 1-2grams + char 3-5grams) + TruncatedSVD to 50 dims.
    """
    print("\n--- Sensitivity D: Text Encoding (LSA) ---")

    df, _ = encode_features(df)
    train, cal, test = subject_split(df)

    # Fit TF-IDF + SVD on training chief complaints
    tfidf = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=5000,
        sublinear_tf=True, strip_accents="unicode",
    )
    tfidf_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=5000,
        sublinear_tf=True, strip_accents="unicode",
    )

    cc_train = train["chiefcomplaint"].fillna("").astype(str)
    cc_cal = cal["chiefcomplaint"].fillna("").astype(str)
    cc_test = test["chiefcomplaint"].fillna("").astype(str)

    # Word + char TF-IDF combined
    from scipy.sparse import hstack
    X_train_tfidf = hstack([tfidf.fit_transform(cc_train), tfidf_char.fit_transform(cc_train)])
    X_cal_tfidf = hstack([tfidf.transform(cc_cal), tfidf_char.transform(cc_cal)])
    X_test_tfidf = hstack([tfidf.transform(cc_test), tfidf_char.transform(cc_test)])

    # SVD to 50 dims
    svd = TruncatedSVD(n_components=50, random_state=RANDOM_SEED)
    X_train_lsa = svd.fit_transform(X_train_tfidf)
    X_cal_lsa = svd.transform(X_cal_tfidf)
    X_test_lsa = svd.transform(X_test_tfidf)
    explained_var = svd.explained_variance_ratio_.sum()
    print(f"  SVD explained variance: {explained_var:.1%}")

    y_train = train["needed_ED"].astype(int).values
    y_cal = cal["needed_ED"].astype(int).values
    y_test = test["needed_ED"].astype(int).values

    # --- Variant 1: LSA-only (no regex cc_category) ---
    # Continuous: standard features + LSA dims
    # Categorical: gender, acuity, arrival_transport (no cc_category)
    cont_cols_lsa = FEATURES_CONTINUOUS
    cat_cols_lsa_enc = ["gender_enc", "acuity_enc", "arrival_transport_enc"]  # no cc_category

    # Build augmented continuous features with LSA
    X_train_cont_lsa = np.hstack([train[cont_cols_lsa].values, X_train_lsa])
    X_cal_cont_lsa = np.hstack([cal[cont_cols_lsa].values, X_cal_lsa])
    X_test_cont_lsa = np.hstack([test[cont_cols_lsa].values, X_test_lsa])

    gnb_lsa = GaussianNB()
    gnb_lsa.fit(X_train_cont_lsa, y_train)
    cnb_lsa = CategoricalNB()
    cnb_lsa.fit(train[cat_cols_lsa_enc].values, y_train)

    def combined_proba_lsa(X_cont, X_cat):
        log_g = gnb_lsa.predict_log_proba(X_cont)
        log_c = cnb_lsa.predict_log_proba(X_cat)
        log_prior = np.log(gnb_lsa.class_prior_)
        combined = log_g + log_c - log_prior
        log_norm = combined - np.logaddexp(combined[:, 0], combined[:, 1])[:, np.newaxis]
        return np.exp(log_norm)[:, 1]

    from sklearn.linear_model import LogisticRegression
    proba_cal_lsa = combined_proba_lsa(X_cal_cont_lsa, cal[cat_cols_lsa_enc].values)
    platt_lsa = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    platt_lsa.fit(proba_cal_lsa.reshape(-1, 1), y_cal)
    proba_test_lsa = platt_lsa.predict_proba(
        combined_proba_lsa(X_test_cont_lsa, test[cat_cols_lsa_enc].values).reshape(-1, 1)
    )[:, 1]

    m_lsa = metrics(y_test, proba_test_lsa)
    ci_lsa = bootstrap_ci(y_test, proba_test_lsa)
    print(f"  LSA-only: AUROC={m_lsa['auroc']:.3f} [{ci_lsa['auroc_lo']:.3f}–{ci_lsa['auroc_hi']:.3f}]")

    # --- Variant 2: Regex + LSA combined ---
    cat_cols_full_enc = [c + "_enc" for c in FEATURES_CATEGORICAL]  # includes cc_category
    X_train_cont_combo = np.hstack([train[cont_cols_lsa].values, X_train_lsa])
    X_cal_cont_combo = np.hstack([cal[cont_cols_lsa].values, X_cal_lsa])
    X_test_cont_combo = np.hstack([test[cont_cols_lsa].values, X_test_lsa])

    gnb_combo = GaussianNB()
    gnb_combo.fit(X_train_cont_combo, y_train)
    cnb_combo = CategoricalNB()
    cnb_combo.fit(train[cat_cols_full_enc].values, y_train)

    def combined_proba_combo(X_cont, X_cat):
        log_g = gnb_combo.predict_log_proba(X_cont)
        log_c = cnb_combo.predict_log_proba(X_cat)
        log_prior = np.log(gnb_combo.class_prior_)
        combined = log_g + log_c - log_prior
        log_norm = combined - np.logaddexp(combined[:, 0], combined[:, 1])[:, np.newaxis]
        return np.exp(log_norm)[:, 1]

    proba_cal_combo = combined_proba_combo(X_cal_cont_combo, cal[cat_cols_full_enc].values)
    platt_combo = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    platt_combo.fit(proba_cal_combo.reshape(-1, 1), y_cal)
    proba_test_combo = platt_combo.predict_proba(
        combined_proba_combo(X_test_cont_combo, test[cat_cols_full_enc].values).reshape(-1, 1)
    )[:, 1]

    m_combo = metrics(y_test, proba_test_combo)
    ci_combo = bootstrap_ci(y_test, proba_test_combo)
    print(f"  Regex+LSA: AUROC={m_combo['auroc']:.3f} [{ci_combo['auroc_lo']:.3f}–{ci_combo['auroc_hi']:.3f}]")

    # Save LSA predictions
    lsa_preds = test[["subject_id", "stay_id"]].copy()
    lsa_preds["lsa_only"] = proba_test_lsa
    lsa_preds["regex_plus_lsa"] = proba_test_combo
    lsa_preds.to_csv("../test_predictions_lsa.csv", index=False)

    return {
        "lsa_only": {
            **m_lsa, **ci_lsa,
            "n_test": len(y_test),
            "svd_explained_var": float(explained_var),
        },
        "regex_plus_lsa": {
            **m_combo, **ci_combo,
            "n_test": len(y_test),
        },
    }


# =============================================================================
# Category-stratified performance
# =============================================================================

def category_stratified(df):
    """Compute NB AUROC per chief complaint category on the test set."""
    print("\n--- Category-Stratified Performance ---")
    df, _ = encode_features(df)
    train, cal, test = subject_split(df)
    proba, y_test = train_nb_combined(train, cal, test)

    results = {}
    for cat in test["cc_category"].value_counts().head(12).index:
        mask = test["cc_category"] == cat
        n_cat = mask.sum()
        if n_cat < 30:
            continue
        y_sub = y_test[mask.values]
        p_sub = proba[mask.values]
        if len(np.unique(y_sub)) < 2:
            continue
        m = metrics(y_sub, p_sub)
        ci = bootstrap_ci(y_sub, p_sub)
        results[cat] = {"n_test": int(n_cat), **m, **ci}
        print(f"  {cat}: n={n_cat}, AUROC={m['auroc']:.3f} "
              f"[{ci['auroc_lo']:.3f}–{ci['auroc_hi']:.3f}]")

    return results


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Paper 1 — Sensitivity Analyses")
    print("=" * 60)

    df = load_and_clean()

    # Load existing results
    with open("../model_results_intermediate.json") as f:
        results = json.load(f)

    # Run all sensitivities
    results["sensitivity_los_threshold"] = sensitivity_los(df)
    results["sensitivity_esi_subgroup"] = sensitivity_esi_subgroup(df)
    results["sensitivity_category_exclusion"] = sensitivity_injury_exclusion(df)

    lsa_results = sensitivity_lsa(df)
    results["sensitivity_lsa_text"] = lsa_results["lsa_only"]
    results["sensitivity_combined_regex_lsa"] = lsa_results["regex_plus_lsa"]

    results["bootstrap_ci_by_category"] = category_stratified(df)

    # Save updated results
    with open("../model_results_intermediate.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\n✅ Sensitivity results saved to model_results_intermediate.json")


if __name__ == "__main__":
    main()
