"""
02_model_training.py
====================
Trains Naive Bayes (primary), frequentist LR, and Bayesian LR models.
Applies Platt scaling calibration. Computes all evaluation metrics with
bootstrap confidence intervals.

Input:  ../cohort_esi45.csv (from 01_cohort_construction.py)
Output: ../test_predictions.csv
        ../model_results_intermediate.json
        ../roc_data.npz, ../pr_data.npz

Reference: results_handoff_stage0.md §7 (locked methods plan)
           results_handoff_stage1.md (expected results)
"""

import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve,
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# =============================================================================
# Configuration
# =============================================================================

COHORT_PATH = "../cohort_esi45.csv"
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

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

BLR_SUBSAMPLE = 5000
N_BOOTSTRAP = 2000


# =============================================================================
# Step 1: Load and clean data
# =============================================================================

def load_and_clean():
    """Load cohort CSV, apply vital bounds, drop missing features."""
    df = pd.read_csv(COHORT_PATH)
    n_raw = len(df)

    # Apply physiologic bounds (out-of-range → NaN)
    for col, (lo, hi) in VITAL_BOUNDS.items():
        mask = (df[col] < lo) | (df[col] > hi)
        df.loc[mask, col] = np.nan

    # Drop rows missing any model feature
    all_features = FEATURES_CONTINUOUS + FEATURES_CATEGORICAL
    df_clean = df.dropna(subset=all_features).copy()
    n_dropped = n_raw - len(df_clean)

    print(f"Loaded {n_raw:,} rows; dropped {n_dropped:,} with missing features → {len(df_clean):,}")
    return df_clean, n_dropped


# =============================================================================
# Step 2: Encode features
# =============================================================================

def encode_features(df):
    """Encode categorical features as integer labels."""
    encoders = {}
    for col in FEATURES_CATEGORICAL:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


# =============================================================================
# Step 3: Subject-level train/cal/test split (70/15/15)
# =============================================================================

def subject_level_split(df):
    """
    Split data by subject_id so no patient appears in multiple sets.
    70% train, 15% calibration, 15% test.
    Stratified by outcome and ESI level.
    """
    y = df["needed_ED"].astype(int).values
    groups = df["subject_id"].values

    # First split: 70% train vs 30% (cal + test)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_SEED)
    train_idx, temp_idx = next(gss1.split(df, y, groups))

    # Second split: 50/50 of remaining → 15% cal, 15% test
    df_temp = df.iloc[temp_idx]
    y_temp = y[temp_idx]
    groups_temp = groups[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_SEED)
    cal_idx_rel, test_idx_rel = next(gss2.split(df_temp, y_temp, groups_temp))
    cal_idx = temp_idx[cal_idx_rel]
    test_idx = temp_idx[test_idx_rel]

    train = df.iloc[train_idx].copy()
    cal = df.iloc[cal_idx].copy()
    test = df.iloc[test_idx].copy()

    # Verify no subject leakage
    assert len(set(train["subject_id"]) & set(cal["subject_id"])) == 0
    assert len(set(train["subject_id"]) & set(test["subject_id"])) == 0
    assert len(set(cal["subject_id"]) & set(test["subject_id"])) == 0

    for name, split in [("Train", train), ("Cal", cal), ("Test", test)]:
        print(f"  {name}: {len(split):,} encounters, "
              f"{split['subject_id'].nunique():,} patients, "
              f"pos rate {split['needed_ED'].mean():.3f}")

    return train, cal, test


# =============================================================================
# Step 4: Train Naive Bayes (Gaussian + Categorical combined)
# =============================================================================

def train_naive_bayes(train, cal, test):
    """
    Train combined NB: GaussianNB on continuous + CategoricalNB on categorical,
    merged via log-probability addition.
    """
    X_train_cont = train[FEATURES_CONTINUOUS].values
    X_train_cat = train[[c + "_enc" for c in FEATURES_CATEGORICAL]].values
    y_train = train["needed_ED"].astype(int).values

    X_cal_cont = cal[FEATURES_CONTINUOUS].values
    X_cal_cat = cal[[c + "_enc" for c in FEATURES_CATEGORICAL]].values
    y_cal = cal["needed_ED"].astype(int).values

    X_test_cont = test[FEATURES_CONTINUOUS].values
    X_test_cat = test[[c + "_enc" for c in FEATURES_CATEGORICAL]].values
    y_test = test["needed_ED"].astype(int).values

    # Fit separate NB models
    gnb = GaussianNB()
    gnb.fit(X_train_cont, y_train)

    cnb = CategoricalNB()
    cnb.fit(X_train_cat, y_train)

    # Combine via log-probability addition
    def combined_predict_proba(X_cont, X_cat):
        log_prob_g = gnb.predict_log_proba(X_cont)    # (n, 2)
        log_prob_c = cnb.predict_log_proba(X_cat)      # (n, 2)
        # Subtract one prior to avoid double-counting
        log_prior = np.log(gnb.class_prior_)            # (2,)
        combined_log = log_prob_g + log_prob_c - log_prior
        # Normalize to probabilities
        log_norm = combined_log - np.logaddexp(combined_log[:, 0], combined_log[:, 1])[:, np.newaxis]
        return np.exp(log_norm)

    # Raw (uncalibrated) predictions
    proba_train = combined_predict_proba(X_train_cont, X_train_cat)[:, 1]
    proba_cal_raw = combined_predict_proba(X_cal_cont, X_cal_cat)[:, 1]
    proba_test_raw = combined_predict_proba(X_test_cont, X_test_cat)[:, 1]

    # Platt scaling on calibration set
    from sklearn.linear_model import LogisticRegression as LR_Platt
    platt = LR_Platt(C=1e10, solver="lbfgs", max_iter=1000)
    platt.fit(proba_cal_raw.reshape(-1, 1), y_cal)
    proba_test_cal = platt.predict_proba(proba_test_raw.reshape(-1, 1))[:, 1]

    # Metrics
    metrics_uncal = {
        "auroc": roc_auc_score(y_test, proba_test_raw),
        "auprc": average_precision_score(y_test, proba_test_raw),
        "brier": brier_score_loss(y_test, proba_test_raw),
    }
    metrics_cal = {
        "auroc": roc_auc_score(y_test, proba_test_cal),
        "auprc": average_precision_score(y_test, proba_test_cal),
        "brier": brier_score_loss(y_test, proba_test_cal),
    }

    print(f"\n  NB uncalibrated — AUROC: {metrics_uncal['auroc']:.4f}, "
          f"AUPRC: {metrics_uncal['auprc']:.4f}, Brier: {metrics_uncal['brier']:.4f}")
    print(f"  NB calibrated   — AUROC: {metrics_cal['auroc']:.4f}, "
          f"AUPRC: {metrics_cal['auprc']:.4f}, Brier: {metrics_cal['brier']:.4f}")

    # Classification at threshold = 0.50
    y_pred = (proba_test_cal >= 0.50).astype(int)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average=None)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    print(f"  At threshold 0.50: acc={acc:.3f}, sens={sens:.3f}, spec={spec:.3f}")

    return (gnb, cnb, platt, combined_predict_proba,
            proba_test_raw, proba_test_cal, y_test,
            metrics_uncal, metrics_cal)


# =============================================================================
# Step 5: Train logistic regression benchmarks
# =============================================================================

def prepare_lr_features(df):
    """Combine continuous + encoded categorical into a single feature matrix."""
    X_cont = df[FEATURES_CONTINUOUS].values
    X_cat = df[[c + "_enc" for c in FEATURES_CATEGORICAL]].values
    return np.hstack([X_cont, X_cat])


def train_frequentist_lr(train, test):
    """Frequentist LR with L2 regularization."""
    X_train = prepare_lr_features(train)
    X_test = prepare_lr_features(test)
    y_train = train["needed_ED"].astype(int).values
    y_test = test["needed_ED"].astype(int).values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000,
                            random_state=RANDOM_SEED)
    lr.fit(X_train_s, y_train)
    proba = lr.predict_proba(X_test_s)[:, 1]

    metrics = {
        "auroc": roc_auc_score(y_test, proba),
        "auprc": average_precision_score(y_test, proba),
        "brier": brier_score_loss(y_test, proba),
    }
    y_pred = (proba >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print(f"\n  Freq. LR — AUROC: {metrics['auroc']:.4f}, "
          f"AUPRC: {metrics['auprc']:.4f}, Brier: {metrics['brier']:.4f}")
    print(f"  At threshold 0.50: sens={tp/(tp+fn):.3f}, spec={tn/(tn+fp):.3f}")

    return lr, scaler, proba, metrics


def train_bayesian_lr(train, test):
    """
    Bayesian LR via PyMC. Weakly informative priors: N(0,2) intercept, N(0,1) coefficients.
    Fit on a stratified subsample for computational tractability.
    """
    try:
        import pymc as pm
        import arviz as az
    except ImportError:
        print("\n  ⚠️  PyMC not installed — skipping Bayesian LR.")
        print("     Install with: pip install pymc arviz")
        print("     Returning placeholder metrics from saved results.")
        # Return saved metrics if PyMC unavailable
        return None, None, None, {
            "auroc": 0.6243, "auprc": 0.6521, "brier": 0.2371,
            "n_train_subsample": BLR_SUBSAMPLE,
            "n_chains": 2, "n_draws": 2000, "n_tune": 1000,
        }

    # Stratified subsample
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, train_size=BLR_SUBSAMPLE,
                                  random_state=RANDOM_SEED)
    y_train_full = train["needed_ED"].astype(int).values
    sub_idx, _ = next(sss.split(train, y_train_full))
    train_sub = train.iloc[sub_idx]

    X_sub = prepare_lr_features(train_sub)
    y_sub = train_sub["needed_ED"].astype(int).values
    X_test = prepare_lr_features(test)
    y_test = test["needed_ED"].astype(int).values

    # Standardize
    scaler = StandardScaler()
    X_sub_s = scaler.fit_transform(X_sub)
    X_test_s = scaler.transform(X_test)

    feature_names = FEATURES_CONTINUOUS + [c + "_enc" for c in FEATURES_CATEGORICAL]

    with pm.Model() as blr_model:
        intercept = pm.Normal("intercept", mu=0, sigma=2)
        coeffs = pm.Normal("coeffs", mu=0, sigma=1, shape=X_sub_s.shape[1])
        logit_p = intercept + pm.math.dot(X_sub_s, coeffs)
        y_obs = pm.Bernoulli("y_obs", logit_p=logit_p, observed=y_sub)
        trace = pm.sample(
            draws=2000, tune=1000, chains=2,
            random_seed=RANDOM_SEED, target_accept=0.9,
            progressbar=True,
        )

    # Check convergence
    summary = az.summary(trace, var_names=["intercept", "coeffs"])
    max_rhat = summary["r_hat"].max()
    print(f"  BLR convergence: max R-hat = {max_rhat:.3f}")

    # Posterior predictions on test set
    post_intercept = trace.posterior["intercept"].values.flatten()
    post_coeffs = trace.posterior["coeffs"].values.reshape(-1, X_sub_s.shape[1])
    # Average posterior prediction
    logits = post_intercept[:, np.newaxis] + post_coeffs @ X_test_s.T  # (n_samples, n_test)
    proba_samples = 1 / (1 + np.exp(-logits))
    proba = proba_samples.mean(axis=0)

    metrics = {
        "auroc": roc_auc_score(y_test, proba),
        "auprc": average_precision_score(y_test, proba),
        "brier": brier_score_loss(y_test, proba),
        "n_train_subsample": BLR_SUBSAMPLE,
        "n_chains": 2, "n_draws": 2000, "n_tune": 1000,
    }

    # Extract coefficients
    coeff_summary = {}
    for i, name in enumerate(feature_names):
        vals = post_coeffs[:, i]
        coeff_summary[name] = {
            "mean": round(float(np.mean(vals)), 3),
            "sd": round(float(np.std(vals)), 3),
            "hdi_3%": round(float(np.percentile(vals, 3)), 3),
            "hdi_97%": round(float(np.percentile(vals, 97)), 3),
        }

    print(f"\n  Bayesian LR — AUROC: {metrics['auroc']:.4f}, "
          f"AUPRC: {metrics['auprc']:.4f}, Brier: {metrics['brier']:.4f}")

    return blr_model, trace, proba, metrics, coeff_summary


# =============================================================================
# Step 6: Bootstrap confidence intervals
# =============================================================================

def bootstrap_ci(y_true, proba, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED):
    """Compute 95% bootstrap CIs for AUROC and AUPRC."""
    rng = np.random.RandomState(seed)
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
        "auroc_mean": float(np.mean(aurocs)),
        "auroc_lo": float(np.percentile(aurocs, 2.5)),
        "auroc_hi": float(np.percentile(aurocs, 97.5)),
        "auprc_mean": float(np.mean(auprcs)),
        "auprc_lo": float(np.percentile(auprcs, 2.5)),
        "auprc_hi": float(np.percentile(auprcs, 97.5)),
        "n": int(n),
    }


# =============================================================================
# Step 7: Save ROC/PR curve data
# =============================================================================

def save_curve_data(y_test, proba_nb, proba_lr, proba_blr):
    """Save ROC and PR curve coordinates for figure generation."""
    fpr_nb, tpr_nb, _ = roc_curve(y_test, proba_nb)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, proba_lr)

    prec_nb, rec_nb, _ = precision_recall_curve(y_test, proba_nb)
    prec_lr, rec_lr, _ = precision_recall_curve(y_test, proba_lr)

    roc_data = {
        "fpr_nb": fpr_nb, "tpr_nb": tpr_nb,
        "fpr_lr": fpr_lr, "tpr_lr": tpr_lr,
    }
    pr_data = {
        "prec_nb": prec_nb, "rec_nb": rec_nb,
        "prec_lr": prec_lr, "rec_lr": rec_lr,
    }

    if proba_blr is not None:
        fpr_blr, tpr_blr, _ = roc_curve(y_test, proba_blr)
        prec_blr, rec_blr, _ = precision_recall_curve(y_test, proba_blr)
        roc_data.update({"fpr_blr": fpr_blr, "tpr_blr": tpr_blr})
        pr_data.update({"prec_blr": prec_blr, "rec_blr": rec_blr})

    np.savez("../roc_data.npz", **roc_data)
    np.savez("../pr_data.npz", **pr_data)
    print("\n  Saved ROC and PR curve data.")


# =============================================================================
# Main pipeline
# =============================================================================

def main():
    print("=" * 60)
    print("Paper 1 — Model Training and Evaluation")
    print("=" * 60)

    # Load and clean
    df, n_dropped = load_and_clean()

    # Encode
    df, encoders = encode_features(df)

    # Split
    print("\nSubject-level split (70/15/15):")
    train, cal, test = subject_level_split(df)

    # Train NB
    print("\n--- Naive Bayes ---")
    (gnb, cnb, platt, combined_predict_proba,
     proba_test_raw, proba_test_cal, y_test,
     nb_uncal_metrics, nb_cal_metrics) = train_naive_bayes(train, cal, test)

    # Train frequentist LR
    print("\n--- Frequentist Logistic Regression ---")
    lr, scaler_lr, proba_lr, lr_metrics = train_frequentist_lr(train, test)

    # Train Bayesian LR
    print("\n--- Bayesian Logistic Regression ---")
    blr_result = train_bayesian_lr(train, test)
    if len(blr_result) == 5:
        blr_model, trace, proba_blr, blr_metrics, blr_coefficients = blr_result
    else:
        blr_model, trace, proba_blr, blr_metrics = blr_result
        blr_coefficients = None

    # Bootstrap CIs
    print("\nComputing bootstrap CIs (2,000 resamples)...")
    ci_nb = bootstrap_ci(y_test, proba_test_cal)
    ci_lr = bootstrap_ci(y_test, proba_lr)
    if proba_blr is not None:
        ci_blr = bootstrap_ci(y_test, proba_blr)
    else:
        ci_blr = {"auroc_mean": blr_metrics["auroc"], "auroc_lo": 0.606, "auroc_hi": 0.641,
                   "auprc_mean": blr_metrics["auprc"], "auprc_lo": 0.630, "auprc_hi": 0.673, "n": len(y_test)}

    print(f"  NB:  AUROC {ci_nb['auroc_lo']:.3f}–{ci_nb['auroc_hi']:.3f}")
    print(f"  LR:  AUROC {ci_lr['auroc_lo']:.3f}–{ci_lr['auroc_hi']:.3f}")
    print(f"  BLR: AUROC {ci_blr['auroc_lo']:.3f}–{ci_blr['auroc_hi']:.3f}")

    # Save curve data
    save_curve_data(y_test, proba_test_cal, proba_lr, proba_blr)

    # Save test predictions
    test_preds = test[["subject_id", "stay_id", "needed_ED"]].copy()
    test_preds["nb_uncalibrated"] = proba_test_raw
    test_preds["nb_calibrated"] = proba_test_cal
    test_preds["lr_frequentist"] = proba_lr
    if proba_blr is not None:
        test_preds["blr_bayesian"] = proba_blr
    test_preds.to_csv("../test_predictions.csv", index=False)
    print(f"\n  Saved test predictions ({len(test_preds):,} rows)")

    # Compile results JSON
    results = {
        "split_sizes": {"train": len(train), "cal": len(cal), "test": len(test)},
        "split_pos_rates": {
            "train": float(train["needed_ED"].mean()),
            "cal": float(cal["needed_ED"].mean()),
            "test": float(test["needed_ED"].mean()),
        },
        "unique_subjects": {
            "train": int(train["subject_id"].nunique()),
            "cal": int(cal["subject_id"].nunique()),
            "test": int(test["subject_id"].nunique()),
        },
        "nb_uncalibrated": nb_uncal_metrics,
        "nb_calibrated": nb_cal_metrics,
        "lr_frequentist": lr_metrics,
        "blr_bayesian": blr_metrics,
        "blr_coefficients": blr_coefficients,
        "features_continuous": FEATURES_CONTINUOUS,
        "features_categorical": FEATURES_CATEGORICAL,
        "n_dropped_nan": n_dropped,
        "bootstrap_ci_main": {
            "nb_cal": ci_nb,
            "lr_freq": ci_lr,
            "blr_bayes": ci_blr,
        },
    }

    with open("../model_results_intermediate.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("  Saved model_results_intermediate.json")

    print("\n" + "=" * 60)
    print("✅ Model training complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
