"""
04_figures.py
=============
Generates publication-quality figures for Paper 1.

Figure 1: 4-panel model evaluation (ROC, PR, Calibration, DCA)
Figure 2: BLR coefficient forest plot with 94% HDI

Input:  ../roc_data.npz, ../pr_data.npz
        ../test_predictions.csv
        ../model_results_intermediate.json
Output: ../figure1_model_evaluation.pdf/.png
        ../figure2_blr_coefficients.pdf/.png

Reference: manuscript_outline_stage2.md (Figure specifications)
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.calibration import calibration_curve

# Style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "figure.dpi": 300,
})

COLORS = {
    "nb": "#2166ac",      # blue
    "lr": "#b2182b",      # red
    "blr": "#4dac26",     # green
    "ref": "#999999",     # grey
}


# =============================================================================
# Figure 1: 4-panel model evaluation
# =============================================================================

def figure1():
    """ROC, PR, Calibration, and Decision Curve Analysis."""
    print("Generating Figure 1...")

    # Load data
    roc = np.load("../roc_data.npz")
    pr = np.load("../pr_data.npz")
    preds = pd.read_csv("../test_predictions.csv")
    with open("../model_results_intermediate.json") as f:
        results = json.load(f)

    # Handle both column naming conventions
    y_col = "needed_ED" if "needed_ED" in preds.columns else "y_true"
    nb_col = "nb_calibrated" if "nb_calibrated" in preds.columns else "nb_cal"
    nb_raw_col = "nb_uncalibrated" if "nb_uncalibrated" in preds.columns else "nb_uncal"
    lr_col = "lr_frequentist" if "lr_frequentist" in preds.columns else "lr_freq"
    blr_col = "blr_bayesian" if "blr_bayesian" in preds.columns else "blr_bayes"

    y_test = preds[y_col].astype(int).values
    proba_nb = preds[nb_col].values
    proba_lr = preds[lr_col].values
    has_blr = blr_col in preds.columns
    if has_blr:
        proba_blr = preds[blr_col].values

    ci = results["bootstrap_ci_main"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))

    # --- Panel A: ROC curves ---
    ax = axes[0, 0]
    auroc_nb = results["nb_calibrated"]["auroc"]
    auroc_lr = results["lr_frequentist"]["auroc"]

    ax.plot(roc["fpr_nb"], roc["tpr_nb"], color=COLORS["nb"], linewidth=1.5,
            label=f'NB (AUROC {auroc_nb:.3f} [{ci["nb_cal"]["auroc_lo"]:.3f}–{ci["nb_cal"]["auroc_hi"]:.3f}])')
    ax.plot(roc["fpr_lr"], roc["tpr_lr"], color=COLORS["lr"], linewidth=1.5,
            label=f'LR (AUROC {auroc_lr:.3f} [{ci["lr_freq"]["auroc_lo"]:.3f}–{ci["lr_freq"]["auroc_hi"]:.3f}])')
    if "fpr_blr" in roc:
        auroc_blr = results["blr_bayesian"]["auroc"]
        ax.plot(roc["fpr_blr"], roc["tpr_blr"], color=COLORS["blr"], linewidth=1.5,
                label=f'BLR (AUROC {auroc_blr:.3f})')
    ax.plot([0, 1], [0, 1], "--", color=COLORS["ref"], linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("A. Receiver Operating Characteristic")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    # --- Panel B: PR curves ---
    ax = axes[0, 1]
    auprc_nb = results["nb_calibrated"]["auprc"]
    auprc_lr = results["lr_frequentist"]["auprc"]
    prevalence = y_test.mean()

    ax.plot(pr["rec_nb"], pr["prec_nb"], color=COLORS["nb"], linewidth=1.5,
            label=f'NB (AUPRC {auprc_nb:.3f})')
    ax.plot(pr["rec_lr"], pr["prec_lr"], color=COLORS["lr"], linewidth=1.5,
            label=f'LR (AUPRC {auprc_lr:.3f})')
    if "rec_blr" in pr:
        auprc_blr = results["blr_bayesian"]["auprc"]
        ax.plot(pr["rec_blr"], pr["prec_blr"], color=COLORS["blr"], linewidth=1.5,
                label=f'BLR (AUPRC {auprc_blr:.3f})')
    ax.axhline(y=prevalence, linestyle="--", color=COLORS["ref"], linewidth=0.8,
               label=f"Prevalence ({prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("B. Precision-Recall")
    ax.legend(loc="upper right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.02)

    # --- Panel C: Calibration curves ---
    ax = axes[1, 0]
    proba_nb_raw = preds[nb_raw_col].values

    for label, proba, color, ls in [
        ("NB uncalibrated", proba_nb_raw, COLORS["nb"], "--"),
        ("NB calibrated", proba_nb, COLORS["nb"], "-"),
        ("LR", proba_lr, COLORS["lr"], "-"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac_pos, color=color, linestyle=ls, linewidth=1.5,
                marker="o", markersize=4, label=label)

    ax.plot([0, 1], [0, 1], "--", color=COLORS["ref"], linewidth=0.8, label="Perfect")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Proportion")
    ax.set_title("C. Calibration")
    ax.legend(loc="upper left")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    # --- Panel D: Decision Curve Analysis ---
    ax = axes[1, 1]
    thresholds = np.linspace(0.05, 0.95, 100)
    n = len(y_test)
    prevalence = y_test.mean()

    for label, proba, color in [
        ("NB calibrated", proba_nb, COLORS["nb"]),
        ("LR", proba_lr, COLORS["lr"]),
    ]:
        net_benefits = []
        for t in thresholds:
            y_pred = (proba >= t).astype(int)
            tp = ((y_pred == 1) & (y_test == 1)).sum()
            fp = ((y_pred == 1) & (y_test == 0)).sum()
            nb = (tp / n) - (fp / n) * (t / (1 - t))
            net_benefits.append(nb)
        ax.plot(thresholds, net_benefits, color=color, linewidth=1.5, label=label)

    # Treat all
    treat_all = [prevalence - (1 - prevalence) * (t / (1 - t)) for t in thresholds]
    ax.plot(thresholds, treat_all, "--", color=COLORS["ref"], linewidth=0.8, label="Treat all")
    ax.axhline(y=0, linestyle=":", color="black", linewidth=0.5, label="Treat none")

    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title("D. Decision Curve Analysis")
    ax.legend(loc="upper right")
    ax.set_xlim(0.05, 0.80)
    ax.set_ylim(-0.05, max(treat_all[:20]) + 0.05)

    plt.tight_layout()
    fig.savefig("../figure1_model_evaluation.pdf", bbox_inches="tight")
    fig.savefig("../figure1_model_evaluation.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("  ✅ Figure 1 saved.")


# =============================================================================
# Figure 2: BLR coefficient forest plot
# =============================================================================

def figure2():
    """Forest plot of BLR posterior coefficients with 94% HDI."""
    print("Generating Figure 2...")

    with open("../model_results_intermediate.json") as f:
        results = json.load(f)

    coeffs = results.get("blr_coefficients")
    if coeffs is None:
        print("  ⚠️  No BLR coefficients found — skipping Figure 2.")
        return

    # Sort by absolute mean coefficient
    items = sorted(coeffs.items(), key=lambda x: abs(x[1]["mean"]), reverse=True)

    labels = []
    means = []
    lows = []
    highs = []

    # Readable feature names
    name_map = {
        "anchor_age": "Age",
        "temperature": "Temperature",
        "heartrate": "Heart rate",
        "o2sat": "O₂ saturation",
        "sbp": "Systolic BP",
        "dbp": "Diastolic BP",
        "pain_num": "Pain score",
        "n_home_meds": "Home medications",
        "gender_enc": "Gender (male)",
        "cc_category_enc": "Chief complaint cat.",
        "acuity_enc": "ESI level (4→5)",
        "arrival_transport_enc": "Arrival transport",
    }

    for feat, vals in items:
        labels.append(name_map.get(feat, feat))
        means.append(vals["mean"])
        lows.append(vals["hdi_3%"])
        highs.append(vals["hdi_97%"])

    means = np.array(means)
    lows = np.array(lows)
    highs = np.array(highs)
    y_pos = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7, 5))

    # Color by whether HDI excludes zero
    colors = []
    for lo, hi in zip(lows, highs):
        if lo > 0 or hi < 0:
            colors.append(COLORS["nb"])  # informative
        else:
            colors.append(COLORS["ref"])  # includes zero

    ax.barh(y_pos, means, xerr=[means - lows, highs - means],
            color=colors, alpha=0.7, edgecolor="none", height=0.6,
            capsize=3, ecolor="black", error_kw={"linewidth": 1})
    ax.axvline(x=0, color="black", linewidth=0.8, linestyle="-")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Posterior Coefficient (94% HDI)")
    ax.set_title("Bayesian Logistic Regression — Feature Importance")

    # Add annotation
    ax.text(0.98, 0.02, "Blue = HDI excludes 0\nGrey = HDI includes 0",
            transform=ax.transAxes, fontsize=7, ha="right", va="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    plt.tight_layout()
    fig.savefig("../figure2_blr_coefficients.pdf", bbox_inches="tight")
    fig.savefig("../figure2_blr_coefficients.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("  ✅ Figure 2 saved.")


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("Paper 1 — Figure Generation")
    print("=" * 60)
    figure1()
    figure2()
    print("\n✅ All figures generated.")


if __name__ == "__main__":
    main()
