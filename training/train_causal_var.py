"""
Hydraulic Pump Predictive Maintenance — Causal Discovery
===========================================================
VAR-based temporal causal discovery over sensor readings.

Dataset: PHM 2006 Hydraulic System Benchmark
"""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.vector_ar.var_model import VAR

# =============================================================
# Global config
# =============================================================
SEED = 42
np.random.seed(SEED)

DATA = Path('/kaggle/input/datasets/akhiladogga/hydraulic1/')
OUT = Path('/kaggle/working/causal_output')
OUT.mkdir(exist_ok=True, parents=True)

SENSOR_NAMES = ['PS1', 'PS2', 'PS3', 'PS4', 'PS5', 'PS6', 'FS1', 'VS1']
N_SENSORS = len(SENSOR_NAMES)
MAX_LAG = 4
THRESHOLD = 0.10

# ---- Prior skeleton (allowed causal edges) ----
SKELETON_EDGES = [
    (0, 1), (0, 2), (0, 6), (0, 3),
    (1, 3), (1, 6), (1, 7),
    (2, 7), (2, 6),
    (6, 7), (6, 0),
    (3, 7), (4, 7), (5, 7),
    (5, 6),
    (7, 4), (7, 5),
]
skeleton_mask = np.zeros((N_SENSORS, N_SENSORS, MAX_LAG + 1), dtype=bool)
for i, j in SKELETON_EDGES:
    skeleton_mask[i, j, :] = True
print("Skeleton created")

# ---- Load faulty series ----
faulty_data = np.load(DATA / 'rhino' / 'faulty_series.npy')
labels_all = np.load(DATA / 'rhino' / 'labels.npy')
print("Faulty data:", faulty_data.shape)
print("All labels :", labels_all.shape)

# Keep only faulty labels to match faulty_series.npy
labels_faulty = labels_all[labels_all > 0]
n_samples = min(len(faulty_data), len(labels_faulty))
faulty_data = faulty_data[:n_samples]
labels_faulty = labels_faulty[:n_samples]
print("Aligned shapes -> data:", faulty_data.shape, "labels:", labels_faulty.shape)

# Memory-safe subset
rng = np.random.default_rng(SEED)
n_use = min(300, len(faulty_data))
idx = rng.choice(len(faulty_data), n_use, replace=False)
causal_data = faulty_data[idx, :500, :]
causal_labels = labels_faulty[idx]
print("Training shape:", causal_data.shape)

# ---- Fit VAR model ----
print("Fitting VAR model...")
long_series = causal_data.reshape(-1, N_SENSORS)
var_model = VAR(long_series)
var_result = var_model.fit(maxlags=MAX_LAG, ic='aic')
print("Selected lag:", var_result.k_ar)

coefs = var_result.coefs
graph_weights = np.zeros((N_SENSORS, N_SENSORS, MAX_LAG + 1))
for lag in range(min(coefs.shape[0], MAX_LAG + 1)):
    graph_weights[:, :, lag] = np.abs(coefs[lag])
graph_weights *= skeleton_mask.astype(float)
method_used = "VAR"

# ---- Normalize + extract active edges ----
max_w = graph_weights.max()
if max_w > 0:
    graph_weights = graph_weights / max_w

active_edges = []
for i in range(N_SENSORS):
    for j in range(N_SENSORS):
        if i == j:
            continue
        for lag in range(MAX_LAG + 1):
            w = float(graph_weights[i, j, lag])
            if w > THRESHOLD and skeleton_mask[i, j, lag]:
                active_edges.append({
                    'cause': SENSOR_NAMES[i],
                    'effect': SENSOR_NAMES[j],
                    'lag': lag,
                    'weight': round(w, 4),
                })

edges_df = pd.DataFrame(active_edges)
print(edges_df.head())
edges_df.to_csv(OUT / 'causal_edges.csv', index=False)
print("Edges:", len(edges_df))

# ---- Metrics ----
causal_metrics = {
    "method": method_used,
    "n_edges": int(len(edges_df)),
    "avg_weight": float(edges_df['weight'].mean()) if len(edges_df) else 0.0,
    "max_weight": float(edges_df['weight'].max()) if len(edges_df) else 0.0,
    "min_weight": float(edges_df['weight'].min()) if len(edges_df) else 0.0,
    "avg_lag": float(edges_df['lag'].mean()) if len(edges_df) else 0.0,
    "sparsity": float(len(edges_df) / (N_SENSORS * N_SENSORS * (MAX_LAG + 1))),
}
json.dump(causal_metrics, open(OUT / 'causal_metrics.json', 'w'), indent=4)
print(causal_metrics)

# ---- Plots ----
agg_graph = graph_weights.sum(axis=2)
plt.figure(figsize=(8, 6))
sns.heatmap(agg_graph, xticklabels=SENSOR_NAMES, yticklabels=SENSOR_NAMES,
            cmap='Reds', annot=True)
plt.title("Temporal Causal Graph (VAR)")
plt.savefig(OUT / 'causal_heatmap.png', bbox_inches='tight')
plt.close()

if len(edges_df):
    plt.figure(figsize=(6, 4))
    plt.hist(edges_df['weight'], bins=20)
    plt.title("Edge Weight Distribution")
    plt.xlabel("Weight")
    plt.ylabel("Count")
    plt.savefig(OUT / 'edge_histogram.png', bbox_inches='tight')
    plt.close()

    top_edges = edges_df.sort_values('weight', ascending=False).head(15)
    labels_plot = [f"{r['cause']}→{r['effect']} (L{r['lag']})" for _, r in top_edges.iterrows()]
    plt.figure(figsize=(10, 6))
    plt.barh(labels_plot, top_edges['weight'])
    plt.title("Top Temporal Causal Edges")
    plt.gca().invert_yaxis()
    plt.savefig(OUT / 'top_edges.png', bbox_inches='tight')
    plt.close()

# ---- Save artifact + package ----
causal_artifact = {
    'graph_weights': graph_weights,
    'active_edges': active_edges,
    'skeleton_mask': skeleton_mask,
    'sensors': SENSOR_NAMES,
    'method': method_used,
    'threshold': THRESHOLD,
    'n_training_cycles': n_use,
}
joblib.dump(causal_artifact, '/kaggle/working/var_causal_graph.pkl')
print("Saved var_causal_graph.pkl")

causal_package_dir = OUT / 'causal_research_package'
causal_package_dir.mkdir(exist_ok=True)
shutil.copy('/kaggle/working/var_causal_graph.pkl', causal_package_dir / 'var_causal_graph.pkl')
for f in OUT.glob("*"):
    if f.is_file():
        shutil.copy(f, causal_package_dir / f.name)
shutil.make_archive('/kaggle/working/causal_discovery_package', 'zip', causal_package_dir)
print("\n✅ CAUSAL DISCOVERY PACKAGE CREATED")
print('/kaggle/working/causal_discovery_package.zip')
