"""
Hydraulic Pump Predictive Maintenance — Training Pipeline
===========================================================
Part 1: VAR-based temporal causal discovery over sensor readings
Part 2: Offline Reinforcement Learning (Implicit Q-Learning) maintenance policy

Dataset: PHM 2006 Hydraulic System Benchmark
"""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from statsmodels.tsa.vector_ar.var_model import VAR
from torch.utils.data import TensorDataset, DataLoader

# =============================================================
# Global config
# =============================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA = Path('/kaggle/input/datasets/akhiladogga/hydraulic1/')
OUT_CAUSAL = Path('/kaggle/working/causal_output')
OUT_RL = Path('/kaggle/working/iql_output')
OUT_CAUSAL.mkdir(exist_ok=True, parents=True)
OUT_RL.mkdir(exist_ok=True, parents=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device:", device)


# =============================================================
# PART 1 — VAR Temporal Causal Discovery
# =============================================================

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
edges_df.to_csv(OUT_CAUSAL / 'causal_edges.csv', index=False)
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
json.dump(causal_metrics, open(OUT_CAUSAL / 'causal_metrics.json', 'w'), indent=4)
print(causal_metrics)

# ---- Plots ----
agg_graph = graph_weights.sum(axis=2)
plt.figure(figsize=(8, 6))
sns.heatmap(agg_graph, xticklabels=SENSOR_NAMES, yticklabels=SENSOR_NAMES,
            cmap='Reds', annot=True)
plt.title("Temporal Causal Graph (VAR)")
plt.savefig(OUT_CAUSAL / 'causal_heatmap.png', bbox_inches='tight')
plt.close()

if len(edges_df):
    plt.figure(figsize=(6, 4))
    plt.hist(edges_df['weight'], bins=20)
    plt.title("Edge Weight Distribution")
    plt.xlabel("Weight")
    plt.ylabel("Count")
    plt.savefig(OUT_CAUSAL / 'edge_histogram.png', bbox_inches='tight')
    plt.close()

    top_edges = edges_df.sort_values('weight', ascending=False).head(15)
    labels_plot = [f"{r['cause']}→{r['effect']} (L{r['lag']})" for _, r in top_edges.iterrows()]
    plt.figure(figsize=(10, 6))
    plt.barh(labels_plot, top_edges['weight'])
    plt.title("Top Temporal Causal Edges")
    plt.gca().invert_yaxis()
    plt.savefig(OUT_CAUSAL / 'top_edges.png', bbox_inches='tight')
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

causal_package_dir = OUT_CAUSAL / 'causal_research_package'
causal_package_dir.mkdir(exist_ok=True)
shutil.copy('/kaggle/working/var_causal_graph.pkl', causal_package_dir / 'var_causal_graph.pkl')
for f in OUT_CAUSAL.glob("*"):
    if f.is_file():
        shutil.copy(f, causal_package_dir / f.name)
shutil.make_archive('/kaggle/working/causal_discovery_package', 'zip', causal_package_dir)
print("\n✅ CAUSAL DISCOVERY PACKAGE CREATED")
print('/kaggle/working/causal_discovery_package.zip')


# =============================================================
# PART 2 — Offline RL Maintenance Policy (Implicit Q-Learning)
# =============================================================

# ---- Environment definition ----
# Transition tensor T[action, state] -> next-state probability distribution
T = np.array([
    [[.990, .008, .001, .001, .000], [.150, .700, .130, .010, .010],
     [.000, .000, .820, .010, .170], [.200, .050, .020, .700, .030], [.000, .000, .100, .000, .900]],
    [[.980, .015, .003, .001, .001], [.850, .100, .030, .010, .010],
     [.800, .120, .050, .020, .010], [.400, .150, .050, .350, .050], [.700, .150, .100, .030, .020]],
    [[1, 0, 0, 0, 0]] * 5,
    [[.990, .008, .001, .001, .000], [.150, .700, .130, .010, .010],
     [.000, .000, .820, .010, .170], [.700, .100, .050, .100, .050], [.000, .000, .100, .000, .900]],
    [[.990, .008, .001, .001, .000], [.150, .700, .130, .010, .010],
     [.000, .000, .820, .010, .170], [.200, .050, .020, .700, .030], [.000, .000, .100, .000, .900]],
], dtype=np.float32)

# COSTS[action, state]
COSTS = np.array([
    [0, 50, 200, 0, 18000],
    [1200] * 5,
    [400] * 5,
    [80] * 5,
    [100] * 5,
], dtype=np.float32)

ACTION_NAMES = ["Do Nothing", "Inspect", "Replace Pump", "Reduce Load", "Emergency Stop"]
STATE_NAMES = ["Healthy", "Slight", "Moderate", "Severe", "Failure"]
print("Environment loaded")


def state_vec(s):
    """One-hot / hand-crafted 30-dim encoding of a discrete degradation state."""
    v = np.zeros(30, np.float32)
    v[s] = 0.9
    v[3 + s] = 0.8
    b = np.zeros(5, np.float32)
    b[s] = 1.0
    v[4:9] = b
    v[8] = s / 4.0
    return v


# ---- Generate offline RL dataset via a behavior policy ----
rng = np.random.default_rng(SEED)
data = {'s': [], 'a': [], 'r': [], 'ns': [], 'd': []}
EPISODES = 600
MAX_STEPS = 250
episode_rewards = []

print("Generating offline trajectories...")
for ep in tqdm(range(EPISODES)):
    si = 0
    total_reward = 0
    for step in range(MAX_STEPS):
        sv = state_vec(si)
        if si == 4:
            a = rng.choice([1, 2], p=[.5, .5])
        elif si == 2:
            a = rng.choice([0, 1, 4], p=[.2, .6, .2])
        elif si == 3:
            a = rng.choice([0, 3, 4], p=[.3, .5, .2])
        elif si == 1:
            a = rng.choice([0, 1], p=[.7, .3])
        else:
            a = rng.choice(5, p=[.8, .1, .02, .05, .03])
        r = -COSTS[a, si] / 18000
        ni = int(rng.choice(5, p=T[a, si]))
        nsv = state_vec(ni)
        done = float(ni == 4)
        for k, v in zip(['s', 'a', 'r', 'ns', 'd'], [sv, a, r, nsv, done]):
            data[k].append(v)
        total_reward += r
        si = ni
        if done:
            break
    episode_rewards.append(total_reward)
print("Dataset generation complete — transitions:", len(data['s']))

# ---- Build DataLoader ----
S = torch.FloatTensor(np.array(data['s']))
A = torch.LongTensor(np.array(data['a']))
R = torch.FloatTensor(np.array(data['r']))
S2 = torch.FloatTensor(np.array(data['ns']))
D = torch.FloatTensor(np.array(data['d']))
dataset = TensorDataset(S, A, R, S2, D)
dl = DataLoader(dataset, batch_size=256, shuffle=True)
print("State shape:", S.shape)


# ---- Networks ----
class MLP(nn.Module):
    def __init__(self, i, o, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(i, h), nn.LayerNorm(h), nn.GELU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(),
            nn.Linear(h, o),
        )

    def forward(self, x):
        return self.net(x)


Q1 = MLP(30, 5).to(device)
Q2 = MLP(30, 5).to(device)
V = MLP(30, 1).to(device)
QT = MLP(30, 5).to(device)
QT.load_state_dict(Q1.state_dict())
print("Networks initialized")

# ---- Optimizers + hyperparameters ----
optQ = torch.optim.AdamW(list(Q1.parameters()) + list(Q2.parameters()), lr=3e-4)
optV = torch.optim.AdamW(V.parameters(), lr=3e-4)
GAMMA = 0.99
TAU = 0.005
EXPECTILE = 0.7
EPOCHS = 150


def exp_loss(diff, tau):
    """Expectile regression loss used to fit the state-value network V."""
    w = torch.where(diff > 0, tau, 1 - tau)
    return (w * diff ** 2).mean()


# ---- IQL training loop ----
history = {"q_loss": [], "v_loss": []}
best_q = float('inf')
print("🚀 Starting IQL Training")
for ep in range(EPOCHS):
    Q1.train(); Q2.train(); V.train()
    q_losses, v_losses = [], []
    loop = tqdm(dl, leave=False)
    for s, a, r, s2, d in loop:
        s, a, r, s2, d = s.to(device), a.to(device), r.to(device), s2.to(device), d.to(device)

        with torch.no_grad():
            v_next = V(s2).squeeze()
            td = r + GAMMA * (1 - d) * v_next

        q1a = Q1(s).gather(1, a.unsqueeze(1)).squeeze()
        q2a = Q2(s).gather(1, a.unsqueeze(1)).squeeze()
        ql = ((q1a - td) ** 2 + (q2a - td) ** 2).mean()
        optQ.zero_grad(); ql.backward(); optQ.step()

        with torch.no_grad():
            qm = torch.min(Q1(s), Q2(s)).gather(1, a.unsqueeze(1)).squeeze()
        vl = exp_loss(qm - V(s).squeeze(), EXPECTILE)
        optV.zero_grad(); vl.backward(); optV.step()

        for p, pt in zip(Q1.parameters(), QT.parameters()):
            pt.data.mul_(1 - TAU).add_(TAU * p.data)

        q_losses.append(ql.item())
        v_losses.append(vl.item())
        loop.set_postfix({"Q": f"{ql.item():.4f}", "V": f"{vl.item():.4f}"})

    avg_q, avg_v = np.mean(q_losses), np.mean(v_losses)
    history["q_loss"].append(avg_q)
    history["v_loss"].append(avg_v)

    if avg_q < best_q:
        best_q = avg_q
        torch.save({'Q1': Q1.state_dict(), 'Q2': Q2.state_dict(), 'V': V.state_dict()},
                   OUT_RL / 'iql_policy.pt')

    print(f"\nEpoch {ep} Summary")
    print(f"Q Loss      : {avg_q:.6f}")
    print(f"V Loss      : {avg_v:.6f}")
    print(f"Best Q Loss : {best_q:.6f}")
    print("-" * 50)
print("\n✅ IQL Training Complete")

# ---- Policy evaluation ----
ckpt = torch.load(OUT_RL / 'iql_policy.pt', map_location=device)
Q1.load_state_dict(ckpt['Q1'])
Q1.eval()

policy_actions, true_states, total_rewards = [], [], []
print("Running policy evaluation...")
for ep in tqdm(range(100)):
    si = 0
    ep_reward = 0
    for step in range(MAX_STEPS):
        sv = torch.FloatTensor(state_vec(si)).unsqueeze(0).to(device)
        with torch.no_grad():
            qvals = Q1(sv)
        act = int(qvals.argmax())
        policy_actions.append(act)
        true_states.append(si)
        r = -COSTS[act, si] / 18000
        ni = int(np.random.choice(5, p=T[act, si]))
        ep_reward += r
        si = ni
        if si == 4:
            break
    total_rewards.append(ep_reward)
print("Evaluation complete")

# ---- Metrics ----
avg_reward = np.mean(total_rewards)
action_counts = np.bincount(policy_actions, minlength=5)
rl_metrics = {
    "avg_reward": float(avg_reward),
    "best_q_loss": float(best_q),
    "episodes": 100,
    "transitions": len(data['s']),
}
print(json.dumps(rl_metrics, indent=2))
pd.DataFrame([rl_metrics]).to_csv(OUT_RL / "iql_metrics.csv", index=False)
print("Metrics saved")

# ---- Plots ----
plt.figure(figsize=(8, 5))
plt.plot(history["q_loss"])
plt.title("Q Loss Curve"); plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.savefig(OUT_RL / "q_loss_curve.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history["v_loss"])
plt.title("V Loss Curve"); plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.savefig(OUT_RL / "v_loss_curve.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.bar(ACTION_NAMES, action_counts)
plt.xticks(rotation=15)
plt.title("Policy Action Distribution")
plt.savefig(OUT_RL / "action_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.hist(total_rewards, bins=20)
plt.title("Episode Reward Distribution")
plt.savefig(OUT_RL / "reward_distribution.png")
plt.close()
print("Graphs saved")

# ---- Save policy decisions ----
policy_df = pd.DataFrame({"state": true_states, "action": policy_actions})
policy_df.to_csv(OUT_RL / "policy_decisions.csv", index=False)
print("Policy CSV exported")

# ---- Save research report ----
research_report = {
    "algorithm": "Implicit Q Learning (IQL)",
    "gamma": GAMMA,
    "tau": TAU,
    "expectile": EXPECTILE,
    "epochs": EPOCHS,
    "avg_reward": float(avg_reward),
    "best_q_loss": float(best_q),
}
json.dump(research_report, open(OUT_RL / "research_report.json", "w"), indent=4)
print("Research report saved")

# ---- Deployment package (policy weights only) ----
deploy_dir = OUT_RL / "deployment"
deploy_dir.mkdir(exist_ok=True)
shutil.copy(OUT_RL / 'iql_policy.pt', deploy_dir / 'iql_policy.pt')
shutil.make_archive('/kaggle/working/iql_deployment', 'zip', deploy_dir)
print("iql_deployment.zip created")

# ---- Research results package (plots, csv, json) ----
research_dir = OUT_RL / "research_results"
research_dir.mkdir(exist_ok=True)
for f in OUT_RL.glob("*"):
    if f.suffix in [".png", ".csv", ".json"]:
        shutil.copy(f, research_dir / f.name)
shutil.make_archive('/kaggle/working/iql_research_results', 'zip', research_dir)
print("✅ iql_research_results.zip created")
