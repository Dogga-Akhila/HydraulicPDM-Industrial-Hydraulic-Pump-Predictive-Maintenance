"""
RAPS Conformal Calibration & Evaluation
=========================================

Calibrates a RAPS (Regularized Adaptive Prediction Sets) conformal predictor
on top of the trained FaultDetector model, then evaluates coverage and
average prediction-set size on the test split.

Run `train_mamba_ssm.py` first — this script loads its output checkpoint
(`hydraulic_model.pt`) and reuses its model class / data loading / test-set
inference so there is a single source of truth for the classifier.

Expected data layout (in addition to what train_mamba_ssm.py needs):
    {DATA_DIR}/cal.pt    -> {"X": FloatTensor [N, T, C], "y": LongTensor [N]}
                            used for RAPS calibration

Outputs (written to OUTPUT_DIR):
    raps_calibration.pkl                                RAPS q_hat / lambda / alpha
    raps_metrics.json                                    coverage / avg set size
    raps_tradeoff.png                                    coverage vs. set-size sweep over alpha
    raps_scores.npy / raps_set_sizes.npy / raps_coverage_flags.npy
    model_package.zip                                   checkpoint + RAPS calibration
    results_package.zip                                 all metrics/plots for the paper

Requirements: torch, numpy, scipy, joblib (plus everything train_mamba_ssm.py needs)
"""

import json
import shutil

import joblib
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.special import softmax as sp_softmax

from train_mamba_ssm import (
    FaultDetector, load_split, evaluate_model,
    DEVICE, OUTPUT_DIR, NUM_CLASSES, BATCH_SIZE_EVAL,
)

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
RAPS_LAMBDA = 0.01
RAPS_ALPHA = 0.10
RAPS_ALPHA_SWEEP = [0.05, 0.10, 0.15, 0.20]


# -----------------------------------------------------------------------
# RAPS conformal calibration + evaluation
# -----------------------------------------------------------------------
def raps_score(p, label, lam=RAPS_LAMBDA):
    idx = np.argsort(p)[::-1]
    rank = int(np.where(idx == label)[0][0])
    return 1.0 - p[label] + lam * rank


def raps_set(p, q_hat, lam=RAPS_LAMBDA):
    idx = np.argsort(p)[::-1]
    selected = []
    for rank, j in enumerate(idx):
        score = 1 - p[j] + lam * rank
        if score <= q_hat:
            selected.append(j)
    return selected


def calibrate_raps(model, cal_dl):
    """Computes RAPS scores on the calibration split and derives q_hat at 1 - alpha."""
    probs_cal, labels_cal = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in cal_dl:
            probs_cal.append(sp_softmax(model(xb.to(DEVICE)).cpu().numpy(), axis=1))
            labels_cal.append(yb.numpy())
    probs_cal = np.concatenate(probs_cal)
    labels_cal = np.concatenate(labels_cal)

    scores_cal = np.array([
        raps_score(probs_cal[i], int(labels_cal[i])) for i in range(len(labels_cal))
    ])
    q_hat = float(np.quantile(scores_cal, 1 - RAPS_ALPHA))

    joblib.dump(
        {"q_hat": q_hat, "lambda": RAPS_LAMBDA, "alpha": RAPS_ALPHA},
        OUTPUT_DIR / "raps_calibration.pkl",
    )
    print("RAPS calibration done. q_hat =", q_hat)
    return q_hat, scores_cal


def evaluate_raps(probs_test, labels_test, q_hat, scores_cal):
    """Evaluates coverage / average set size on the test split and saves raw arrays."""
    coverage_flags, set_sizes = [], []
    for i in range(len(probs_test)):
        s = raps_set(probs_test[i], q_hat, RAPS_LAMBDA)
        coverage_flags.append(int(labels_test[i] in s))
        set_sizes.append(len(s))

    coverage_flags = np.array(coverage_flags)
    set_sizes = np.array(set_sizes)

    coverage = float(coverage_flags.mean())
    avg_set_size = float(set_sizes.mean())
    print("RAPS Coverage:", coverage)
    print("Avg Set Size:", avg_set_size)

    raps_metrics = {
        "coverage": coverage,
        "avg_set_size": avg_set_size,
        "alpha": RAPS_ALPHA,
        "lambda": RAPS_LAMBDA,
        "q_hat": q_hat,
    }
    json.dump(raps_metrics, open(OUTPUT_DIR / "raps_metrics.json", "w"), indent=2)

    np.save(OUTPUT_DIR / "raps_scores.npy", scores_cal)
    np.save(OUTPUT_DIR / "raps_set_sizes.npy", set_sizes)
    np.save(OUTPUT_DIR / "raps_coverage_flags.npy", coverage_flags)

    return raps_metrics


def raps_tradeoff_curve(scores_cal, probs_test, labels_test, alphas=RAPS_ALPHA_SWEEP):
    """Sweeps alpha to show the coverage / set-size tradeoff, saved as raps_tradeoff.png."""
    coverages, sizes = [], []
    for a in alphas:
        q = np.quantile(scores_cal, 1 - a)
        cov, sz = 0, []
        for i in range(len(probs_test)):
            s = raps_set(probs_test[i], q, RAPS_LAMBDA)
            if labels_test[i] in s:
                cov += 1
            sz.append(len(s))
        coverages.append(cov / len(probs_test))
        sizes.append(np.mean(sz))

    plt.figure()
    plt.plot(alphas, coverages, marker="o", label="Coverage")
    plt.plot(alphas, sizes, marker="o", label="Set Size")
    plt.legend()
    plt.title("RAPS Tradeoff")
    plt.savefig(OUTPUT_DIR / "raps_tradeoff.png")
    plt.close()


# -----------------------------------------------------------------------
# Packaging (runs last — by now both classification and RAPS artifacts exist)
# -----------------------------------------------------------------------
def package_outputs():
    """Bundles artifacts into model_package.zip (inference) and results_package.zip (paper)."""
    model_dir = OUTPUT_DIR / "model_package"
    model_dir.mkdir(exist_ok=True)
    for fname in ["hydraulic_model.pt", "raps_calibration.pkl"]:
        src = OUTPUT_DIR / fname
        if src.exists():
            shutil.copy(src, model_dir / fname)
        else:
            print(f"⚠️ Missing (model package): {fname}")
    shutil.make_archive(str(OUTPUT_DIR / "model_package"), "zip", model_dir)

    results_dir = OUTPUT_DIR / "results_package"
    results_dir.mkdir(exist_ok=True)
    for f in OUTPUT_DIR.glob("*"):
        if f.suffix in {".png", ".json", ".csv", ".npy"}:
            shutil.copy(f, results_dir / f.name)
    shutil.make_archive(str(OUTPUT_DIR / "results_package"), "zip", results_dir)

    print("\n✅ Packaging complete")
    print(" -", OUTPUT_DIR / "model_package.zip")
    print(" -", OUTPUT_DIR / "results_package.zip")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    test_dl = load_split("test", BATCH_SIZE_EVAL)
    cal_dl = load_split("cal", BATCH_SIZE_EVAL)

    model = FaultDetector(nc=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(OUTPUT_DIR / "hydraulic_model.pt", map_location=DEVICE))
    model.eval()

    probs, preds, trues = evaluate_model(model, test_dl)

    q_hat, scores_cal = calibrate_raps(model, cal_dl)
    evaluate_raps(probs, trues, q_hat, scores_cal)
    raps_tradeoff_curve(scores_cal, probs, trues)

    package_outputs()

    print("\n✅ RAPS calibration + evaluation complete.")


if __name__ == "__main__":
    main()
