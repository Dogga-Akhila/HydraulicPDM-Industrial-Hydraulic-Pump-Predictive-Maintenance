"""
Bidirectional Mamba-SSM Fault Detector — Training & Classification Evaluation
==============================================================================

Trains a bidirectional selective-state-space (Mamba-style) fault classifier
on hydraulic sensor data and evaluates it on a held-out test set.

Run this file first. It produces `hydraulic_model.pt`, which `train_raps.py`
loads to calibrate and evaluate a RAPS conformal predictor on top of this
classifier.

Expected data layout (produced by the preprocessing pipeline):
    {DATA_DIR}/train.pt  -> {"X": FloatTensor [N, T, C], "y": LongTensor [N]}
    {DATA_DIR}/val.pt    -> same format, used for early stopping
    {DATA_DIR}/test.pt   -> same format, held out for final evaluation

Outputs (written to OUTPUT_DIR):
    hydraulic_model.pt                   best checkpoint (by val macro-F1)
    classification_report.json           sklearn per-class report
    test_metrics.csv                     overall + per-class metrics table
    confusion_matrix.png / .npy
    training_curve.png
    roc_curve.png / pr_curve.png

Requirements: torch, numpy, scipy, scikit-learn, pandas, matplotlib, seaborn, tqdm
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from scipy.special import softmax as sp_softmax
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
    roc_curve, precision_recall_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# -----------------------------------------------------------------------
# Config — override DATA_DIR / OUTPUT_DIR via env vars to run outside Kaggle,
# e.g. `HYDRAULIC_DATA_DIR=./data HYDRAULIC_OUTPUT_DIR=./output python train_mamba_ssm.py`
# -----------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("HYDRAULIC_DATA_DIR", "/kaggle/input/datasets/akhiladogga/hydraulic1"))
OUTPUT_DIR = Path(os.environ.get("HYDRAULIC_OUTPUT_DIR", "/kaggle/working/output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 3
SEED = 42

BATCH_SIZE_TRAIN = 128
BATCH_SIZE_EVAL = 256
EPOCHS = 15
LR = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
GRAD_CLIP_NORM = 1.0
PATIENCE = 5

torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"Device: {DEVICE}")


# -----------------------------------------------------------------------
# Model: Bidirectional Selective-State-Space Fault Detector
# -----------------------------------------------------------------------
class SelectiveGate(nn.Module):
    """Selective state-space (Mamba-style) gating block."""

    def __init__(self, d=256, ds=16):
        super().__init__()
        self.in_p = nn.Linear(d, d * 2)
        self.conv = nn.Conv1d(d, d, 4, padding=3, groups=d)
        self.x_p = nn.Linear(d, ds * 2 + 1)
        self.dt_p = nn.Linear(1, d)
        self.out_p = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.ds = ds
        A = torch.arange(1, ds + 1).float().unsqueeze(0).expand(d, -1)
        self.A_log = nn.Parameter(torch.log(A))

    def forward(self, x):
        B, T, D = x.shape
        res = x

        xz = self.in_p(x)
        xp, z = xz[..., :D], xz[..., D:]

        xp = self.conv(xp.transpose(1, 2))[..., :T].transpose(1, 2)
        xp = nn.functional.silu(xp)

        xdb = self.x_p(xp)
        dt = nn.functional.softplus(self.dt_p(xdb[..., :1]))
        Bm = xdb[..., 1:1 + self.ds]
        Cm = xdb[..., 1 + self.ds:]

        A = -torch.exp(self.A_log.float())
        h = torch.zeros(B, D, self.ds, device=x.device)

        ys = []
        for t in range(T):
            dA = torch.exp(dt[:, t].unsqueeze(-1) * A.unsqueeze(0))
            dB = dt[:, t].unsqueeze(-1) * Bm[:, t].unsqueeze(1)
            h = dA * h + dB * xp[:, t].unsqueeze(-1)
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))

        y = torch.stack(ys, 1) * nn.functional.silu(z)
        return self.norm(self.out_p(y) + res)


class FaultDetector(nn.Module):
    """Bidirectional selective-SSM classifier with a learned Gabor filterbank front-end."""

    def __init__(self, ns=8, K=32, d=256, layers=4, nc=3):
        super().__init__()
        self.mu = nn.Parameter(torch.linspace(2, 48, K))
        self.sigma = nn.Parameter(torch.ones(K) * 4)
        self.K = K
        self.ns = ns

        self.proj = nn.Linear(K * ns, d)
        self.norm_in = nn.LayerNorm(d)

        self.fwd = nn.ModuleList([SelectiveGate(d) for _ in range(layers)])
        self.bwd = nn.ModuleList([SelectiveGate(d) for _ in range(layers)])
        self.merge = nn.Linear(d * 2, d)
        self.pool = nn.Linear(d, 1)

        self.head = nn.Sequential(
            nn.Linear(d, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, nc),
        )

    def filterbank(self, x):
        B, T, C = x.shape
        freqs = torch.fft.rfftfreq(T, 1 / 100).to(x.device)
        Xf = torch.fft.rfft(x, dim=1)

        parts = []
        for k in range(self.K):
            H = torch.exp(-0.5 * ((freqs - self.mu[k]) / (self.sigma[k].abs() + 1e-6)) ** 2)
            parts.append(torch.fft.irfft(Xf * H.unsqueeze(0).unsqueeze(-1), n=T, dim=1))
        return torch.cat(parts, dim=-1)

    def forward(self, x):
        xf = self.norm_in(self.proj(self.filterbank(x)))

        hf = xf
        for layer in self.fwd:
            hf = layer(hf)

        hb = torch.flip(xf, [1])
        for layer in self.bwd:
            hb = layer(hb)
        hb = torch.flip(hb, [1])

        h = self.merge(torch.cat([hf, hb], -1))
        w = torch.softmax(self.pool(h), dim=1)
        return self.head((h * w).sum(1))


# -----------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------
def load_split(name, batch_size, shuffle=False):
    """Loads {DATA_DIR}/{name}.pt (expects a dict with 'X' and 'y') into a DataLoader."""
    data = torch.load(DATA_DIR / f"{name}.pt")
    ds = TensorDataset(data["X"], data["y"])
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=True)


# -----------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------
def train_model(model, train_dl, val_dl, epochs=EPOCHS, lr=LR):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    history = {"train_loss": [], "val_f1": []}
    best_f1 = 0.0
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        loop = tqdm(train_dl, desc=f"Epoch {epoch}", leave=False)

        for xb, yb in loop:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                out = model(xb)
                loss = loss_fn(out, yb)

            opt.zero_grad()
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(opt)
            scaler.update()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        sched.step()

        # Validation
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                out = model(xb.to(DEVICE))
                preds.extend(out.argmax(1).cpu().numpy())
                trues.extend(yb.numpy())

        f1 = f1_score(trues, preds, average="macro")
        acc = accuracy_score(trues, preds)
        avg_loss = total_loss / len(train_dl)

        history["train_loss"].append(avg_loss)
        history["val_f1"].append(f1)

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), OUTPUT_DIR / "hydraulic_model.pt")
            no_improve = 0
        else:
            no_improve += 1

        print(f"\nEpoch {epoch} Summary")
        print(f"Train Loss : {avg_loss:.4f}")
        print(f"Val F1     : {f1:.4f}")
        print(f"Val Acc    : {acc:.4f}")
        print(f"Best F1    : {best_f1:.4f}")
        print("Pred Dist  :", np.bincount(preds, minlength=NUM_CLASSES))
        print("-" * 50)

        if no_improve >= PATIENCE:
            print("⏹️ Early stopping triggered")
            break

    print("\n✅ Training Complete")
    print(f"Best F1 Score: {best_f1:.4f}")
    return history, best_f1


# -----------------------------------------------------------------------
# Test-set evaluation
# -----------------------------------------------------------------------
def evaluate_model(model, data_dl):
    """Single forward pass over a data loader. Returns (probs, preds, trues) as numpy arrays."""
    probs, preds, trues = [], [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in data_dl:
            out = model(xb.to(DEVICE))
            p = sp_softmax(out.cpu().numpy(), axis=1)
            probs.extend(p)
            preds.extend(np.argmax(p, axis=1))
            trues.extend(yb.numpy())
    return np.array(probs), np.array(preds), np.array(trues)


def save_classification_report(trues, preds):
    report = classification_report(trues, preds, output_dict=True)
    json.dump(report, open(OUTPUT_DIR / "classification_report.json", "w"), indent=2)
    return report


def save_confusion_matrix(trues, preds):
    cm = confusion_matrix(trues, preds)
    np.save(OUTPUT_DIR / "confusion_matrix.npy", cm)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png")
    plt.close()
    return cm


def save_training_curve(history):
    plt.figure()
    plt.plot(history["train_loss"], label="Loss")
    plt.plot(history["val_f1"], label="F1")
    plt.legend()
    plt.title("Training Curve")
    plt.savefig(OUTPUT_DIR / "training_curve.png")
    plt.close()


def save_roc_pr_curves(trues, probs, num_classes=NUM_CLASSES):
    y_bin = label_binarize(trues, classes=list(range(num_classes)))

    plt.figure()
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        plt.plot(fpr, tpr, label=f"class {i}")
    plt.legend()
    plt.title("ROC Curve")
    plt.savefig(OUTPUT_DIR / "roc_curve.png")
    plt.close()

    plt.figure()
    for i in range(num_classes):
        p, r, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        plt.plot(r, p, label=f"class {i}")
    plt.legend()
    plt.title("PR Curve")
    plt.savefig(OUTPUT_DIR / "pr_curve.png")
    plt.close()


def save_per_class_metrics_csv(trues, preds):
    acc = accuracy_score(trues, preds)
    precision_macro = precision_score(trues, preds, average="macro")
    recall_macro = recall_score(trues, preds, average="macro")
    f1_macro = f1_score(trues, preds, average="macro")
    precision_weighted = precision_score(trues, preds, average="weighted")
    recall_weighted = recall_score(trues, preds, average="weighted")
    f1_weighted = f1_score(trues, preds, average="weighted")

    precision_per_class = precision_score(trues, preds, average=None)
    recall_per_class = recall_score(trues, preds, average=None)
    f1_per_class = f1_score(trues, preds, average=None)

    rows = [{
        "Class": "Overall",
        "Accuracy": acc,
        "Precision_macro": precision_macro,
        "Recall_macro": recall_macro,
        "F1_macro": f1_macro,
        "Precision_weighted": precision_weighted,
        "Recall_weighted": recall_weighted,
        "F1_weighted": f1_weighted,
    }]
    for i in range(len(precision_per_class)):
        rows.append({
            "Class": f"Class_{i}",
            "Accuracy": "",
            "Precision_macro": precision_per_class[i],
            "Recall_macro": recall_per_class[i],
            "F1_macro": f1_per_class[i],
            "Precision_weighted": "",
            "Recall_weighted": "",
            "F1_weighted": "",
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)
    print("Saved test metrics to:", OUTPUT_DIR / "test_metrics.csv")
    return df


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    train_dl = load_split("train", BATCH_SIZE_TRAIN, shuffle=True)
    val_dl = load_split("val", BATCH_SIZE_EVAL)
    test_dl = load_split("test", BATCH_SIZE_EVAL)

    model = FaultDetector(nc=NUM_CLASSES).to(DEVICE)
    history, best_f1 = train_model(model, train_dl, val_dl)

    # Reload the best checkpoint (by val macro-F1) before final evaluation
    model.load_state_dict(torch.load(OUTPUT_DIR / "hydraulic_model.pt", map_location=DEVICE))
    model.eval()

    probs, preds, trues = evaluate_model(model, test_dl)
    print("Test Accuracy:", accuracy_score(trues, preds))
    print("Test F1 (macro):", f1_score(trues, preds, average="macro"))

    save_classification_report(trues, preds)
    save_confusion_matrix(trues, preds)
    save_training_curve(history)
    save_roc_pr_curves(trues, probs)
    save_per_class_metrics_csv(trues, preds)

    print("\n✅ Training + classification evaluation complete.")
    print("Next: run train_raps.py to calibrate and evaluate RAPS conformal prediction.")


if __name__ == "__main__":
    main()
