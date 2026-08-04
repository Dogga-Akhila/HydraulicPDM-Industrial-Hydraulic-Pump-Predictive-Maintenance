"""
Hydraulic Pump Predictive Maintenance — Preprocessing
===========================================================
Extracts, resamples, windows, normalizes and splits the PHM 2006
hydraulic sensor data into train/val/cal/test tensors, plus a
separate normalized time-series export consumed by the VAR causal
discovery script.

Dataset: PHM 2006 Hydraulic System Benchmark
"""

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import resample
from sklearn.model_selection import train_test_split

# =============================================================
# Global config
# =============================================================
SEED = 42

RAW_DIR = Path("../data/raw")
OUT_DIR = Path("../data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "rhino").mkdir(parents=True, exist_ok=True)  # consumed by train_causal_var.py
REPORTS_DIR = OUT_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
print("Setup complete")

# ---- Extract raw archive if present (skips cleanly if already extracted) ----
zip_path = RAW_DIR / "archive.zip"
if zip_path.exists():
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(RAW_DIR)
    print("Dataset extracted successfully")
else:
    print(f"No archive.zip found in {RAW_DIR} — assuming raw sensor files are already there")

files = list(RAW_DIR.glob("*"))
print("Files found:")
for f in files:
    print(f.name)


# =============================================================
# Load + resample sensors to a common rate/length
# =============================================================
SENSOR_FILES = {
    "PS1": (100, 6000), "PS2": (100, 6000), "PS3": (100, 6000),
    "PS4": (100, 6000), "PS5": (100, 6000), "PS6": (100, 6000),
    "FS1": (10, 600),
    "VS1": (1, 60),
}
SENSOR_ORDER = list(SENSOR_FILES.keys())  # fixes sensor-axis order for all downstream scripts
TARGET_HZ = 100
CYCLE_LEN = 6000

arrays = {}
for name, (hz, length) in SENSOR_FILES.items():
    fp = RAW_DIR / f"{name}.txt"
    if not fp.exists():
        print(f"Missing {name}")
        continue
    arr = pd.read_csv(fp, sep=r"\s+", header=None).values.astype(np.float32)
    print(f"{name} original: {arr.shape}, Hz={hz}")
    if hz < TARGET_HZ:
        arr = np.array([resample(row, CYCLE_LEN) for row in arr])
    else:
        arr = arr[:, :CYCLE_LEN]
    arrays[name] = arr
    print(f"{name} processed: {arr.shape}")

cycle_counts = [v.shape[0] for v in arrays.values()]
print("Min cycles across sensors:", min(cycle_counts))

# Quick look at one processed sensor
plt.figure(figsize=(10, 3))
plt.plot(arrays["PS1"][0][:500])
plt.title("Sample PS1 Signal")
plt.savefig(REPORTS_DIR / "sample_ps1_signal.png", bbox_inches='tight')
plt.close()


# =============================================================
# Labels
# =============================================================
profile_df = pd.read_csv(RAW_DIR / "profile.txt", sep=r"\s+", header=None)
pump_labels = profile_df[2].values.astype(np.int64)  # internal pump leakage condition
print("Labels shape:", pump_labels.shape)
print("Unique labels:", np.unique(pump_labels))
print("Label distribution:", np.bincount(pump_labels))


# =============================================================
# Assemble 3D tensor: (cycles, time, sensors)
# =============================================================
n_cycles = min(min(v.shape[0] for v in arrays.values()), len(pump_labels))
data_3d = np.stack([arrays[k][:n_cycles] for k in SENSOR_ORDER if k in arrays], axis=2)
pump_labels = pump_labels[:n_cycles]
print("Final data shape:", data_3d.shape, "(cycles, time, sensors)")

# ---- Diagnostics ----
flat = data_3d.reshape(-1, data_3d.shape[-1])
corr = np.corrcoef(flat.T + 1e-8)
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm",
            xticklabels=SENSOR_ORDER, yticklabels=SENSOR_ORDER)
plt.title("Sensor Correlation")
plt.savefig(REPORTS_DIR / "sensor_correlation.png", bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 4))
sns.countplot(x=pump_labels)
plt.title("Label Distribution")
plt.savefig(REPORTS_DIR / "label_distribution.png", bbox_inches='tight')
plt.close()

healthy = data_3d[pump_labels == 0]
faulty = data_3d[pump_labels != 0]
plt.figure(figsize=(10, 3))
plt.plot(healthy[0, :, 0], label="healthy")
plt.plot(faulty[0, :, 0], label="faulty")
plt.legend()
plt.title("Signal Comparison (PS1)")
plt.savefig(REPORTS_DIR / "healthy_vs_faulty.png", bbox_inches='tight')
plt.close()


# =============================================================
# Normalize (statistics fit on healthy cycles only)
# =============================================================
healthy_flat = healthy.reshape(-1, data_3d.shape[-1])
mean = healthy_flat.mean(axis=0)
std = healthy_flat.std(axis=0)
data_norm = (data_3d - mean) / (std + 1e-8)
np.save(OUT_DIR / "norm_mean.npy", mean)
np.save(OUT_DIR / "norm_std.npy", std)
print("Normalization complete")


# =============================================================
# Sliding-window segmentation
# =============================================================
WINDOW = 100
HOP = 50
X, y, cycle_ids = [], [], []
for c in range(n_cycles):
    for s in range(0, CYCLE_LEN - WINDOW + 1, HOP):
        X.append(data_norm[c, s:s + WINDOW])
        y.append(pump_labels[c])
        cycle_ids.append(c)
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
cycle_ids = np.array(cycle_ids)
print("Windowed shape:", X.shape)


# =============================================================
# Train / val / calibration / test split
# (cal set is held out for downstream RAPS conformal calibration)
# =============================================================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)
X_cal, X_test, y_cal, y_test = train_test_split(
    X_test, y_test, test_size=0.50, stratify=y_test, random_state=SEED
)

splits = {
    "train": (X_train, y_train),
    "val": (X_val, y_val),
    "cal": (X_cal, y_cal),
    "test": (X_test, y_test),
}
for name, (X_split, y_split) in splits.items():
    torch.save(
        {"X": torch.FloatTensor(X_split), "y": torch.LongTensor(y_split)},
        OUT_DIR / f"{name}.pt"
    )
    pct = 100 * len(y_split) / len(y)
    print(f"{name}: {len(y_split)} samples ({pct:.1f}%)")

# ---- Sanity check: class balance per split ----
for split in splits:
    split_data = torch.load(OUT_DIR / f"{split}.pt")
    split_labels = split_data["y"].numpy()
    print(f"\n{split.upper()} distribution:")
    unique, counts = np.unique(split_labels, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"Class {u}: {c}")


# =============================================================
# Export normalized time series for causal discovery (VAR)
# =============================================================
faulty_mask = pump_labels > 0
np.save(OUT_DIR / "rhino" / "full_series.npy", data_norm)
np.save(OUT_DIR / "rhino" / "faulty_series.npy", data_norm[faulty_mask])
np.save(OUT_DIR / "rhino" / "labels.npy", pump_labels)
print("Causal-discovery time series saved")


# =============================================================
# Metadata + packaging
# =============================================================
meta = {
    "window": WINDOW,
    "hop": HOP,
    "num_sensors": int(data_3d.shape[-1]),
    "cycle_length": CYCLE_LEN,
    "sensor_order": SENSOR_ORDER,
}
with open(OUT_DIR / "meta.json", "w") as f:
    json.dump(meta, f, indent=4)
print("Metadata saved")

shutil.make_archive(str(OUT_DIR.parent / "processed_dataset"), 'zip', OUT_DIR)
print("Zipped as processed_dataset.zip")
