# Replication Package — Paper 1

**Paper:** A Bayesian Framework for Patient-Facing Self-Triage of Low-Acuity Emergency Department Visits: Retrospective Validation on MIMIC-IV-ED

---

## Repository Structure

This replication package is split across two locations due to PhysioNet data-use requirements. MIMIC-IV-ED is distributed under the PhysioNet Credentialed Health Data License 1.5.0, which requires that all derived datasets — including analytic cohorts and patient-level predictions — remain on PhysioNet under the same credentialed access terms. They may not be posted on GitHub or any other public platform.

### GitHub (public) — analysis code and aggregate outputs

```
scripts/
  01_cohort_construction.py
  02_model_training.py
  03_sensitivity_analyses.py
  04_figures.py
  README.md

model_results_intermediate.json
figure1_model_evaluation.pdf
figure1_model_evaluation.png
figure2_blr_coefficients.pdf
figure2_blr_coefficients.png
table1_demographics.md
```

### PhysioNet (credentialed access) — derived patient-level data

```
cohort_esi45.csv
test_predictions.csv
test_predictions_lsa.csv
roc_data.npz
pr_data.npz
```

To request access: visit https://physionet.org/, complete the credentialing process, and sign the MIMIC-IV-ED data use agreement.

---

## Pipeline

Run scripts in order from the `scripts/` directory:

```
01_cohort_construction.py   -> cohort_esi45.csv        (requires raw MIMIC-IV-ED files)
02_model_training.py        -> test_predictions.csv, model_results_intermediate.json, roc/pr data
03_sensitivity_analyses.py  -> updates model_results_intermediate.json, test_predictions_lsa.csv
04_figures.py               -> figure1_model_evaluation.pdf/png, figure2_blr_coefficients.pdf/png
```

Script 01 requires the raw MIMIC-IV-ED v2.2 tables from PhysioNet. Scripts 02-04 require only `cohort_esi45.csv` (available from the PhysioNet companion repository listed above).

Set environment variables to point to your MIMIC download (script 01 only):

```bash
export MIMIC_ED_DIR="/path/to/mimic-iv-ed/2.2/ed/"
export MIMIC_HOSP_DIR="/path/to/mimic-iv/3.1/hosp/"
```

## Requirements

```
Python 3.10+
numpy
pandas
scikit-learn >= 1.3
scipy
matplotlib
pymc >= 5.0 (optional — Bayesian LR; script 02 falls back gracefully if unavailable)
arviz (optional — Bayesian LR diagnostics)
```

Install: `pip install numpy pandas scikit-learn scipy matplotlib pymc arviz`

## Reproducibility

All scripts use `random_state=42`. The subject-level GroupShuffleSplit produces deterministic 70/15/15 train/calibration/test splits. All reported metrics were verified to match the manuscript within rounding precision.

## Output Descriptions

| File | Contents | Location |
|------|----------|----------|
| `cohort_esi45.csv` | Analytic cohort: 28,104 rows x 30 columns (pre missing-feature exclusion) | PhysioNet |
| `test_predictions.csv` | Test-set predicted probabilities from NB, LR, BLR | PhysioNet |
| `test_predictions_lsa.csv` | LSA sensitivity analysis predictions | PhysioNet |
| `roc_data.npz` | ROC curve coordinates (per-patient) | PhysioNet |
| `pr_data.npz` | Precision-recall curve coordinates (per-patient) | PhysioNet |
| `model_results_intermediate.json` | Aggregate metrics, coefficients, bootstrap CIs, sensitivity results | GitHub |
| `figure1_model_evaluation.pdf/png` | 4-panel: ROC, PR, calibration, DCA | GitHub |
| `figure2_blr_coefficients.pdf/png` | BLR coefficient forest plot with 94% HDI | GitHub |
| `table1_demographics.md` | Baseline characteristics by outcome group | GitHub |

## License

Code in this repository is released under the MIT License. Derived data files on PhysioNet are distributed under the PhysioNet Credentialed Health Data License 1.5.0.
