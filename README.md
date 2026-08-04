# ⚙ HydraulicPDM — Industrial Hydraulic Pump Predictive Maintenance

An end-to-end predictive maintenance system for industrial hydraulic pumps.
Detects faults early, explains root causes causally, quantifies uncertainty,
and recommends maintenance actions — with SMS alerts to your phone.

---

## 🗂 Project Structure

```
hydraulic_pdm/
├── app.py                          ← Streamlit UI (main entry point)
├── config.yaml                     ← All model + system configuration
├── requirements.txt
├── run.sh                          ← One-command startup script
├── Dockerfile
├── docker-compose.yml
│
├── core/                           ← All ML/AI logic
│   ├── models.py                   ← Mamba-SSM fault detector
│   ├── preprocessing.py            ← Filterbank, CWT, windowing, PHM loader
│   ├── raps.py                     ← Conformal prediction (RAPS)
│   ├── pomdp.py                    ← 5-state POMDP decision engine
│   └── pipeline.py                 ← End-to-end inference pipeline
│
├── api/
│   └── main.py                     ← FastAPI REST backend
│
├── utils/
│   ├── data_sim.py                 ← Realistic sensor simulator (demo mode)
│   ├── plots.py                    ← All Plotly visualisations
│   └── alerts.py                   ← Twilio SMS alert system
│
├── training/
│   ├── preprocessing.py            ← STEP 0: run locally first
│   ├── train_mamba_ssm.py          ← Notebook 1 (GPU) — fault detector
│   ├── train_raps.py               ← Notebook 1 (GPU) — conformal calibration
│   ├── train_causal_var.py         ← Notebook 2 (CPU) — VAR causal graph
│   └── train_iql_policy.py         ← Notebook 3 (GPU optional) — decision policy
│
├── tests/
│   └── test_pipeline.py            ← Full pytest test suite
│
├── models/                         ← Drop trained .pt/.pkl files here
│   ├── hydraulic_model.pt          ← From train_mamba_ssm.py (Notebook 1)
│   ├── raps_calibration.pkl        ← From train_raps.py (Notebook 1)
│   ├── var_causal_graph.pkl        ← From train_causal_var.py (Notebook 2)
│   └── iql_policy.pt               ← From train_iql_policy.py (Notebook 3)
│
├── data/
│   ├── raw/                        ← PHM 2006 .txt files go here
│   └── processed/                  ← Output of training/preprocessing.py
│
└── .streamlit/
    ├── config.toml                 ← UI theme (dark industrial)
    └── secrets.toml                ← Twilio SMS credentials (private, gitignored)

.env                                 ← Same Twilio credentials, for the FastAPI backend (private, gitignored)
.gitignore
```

> **Two different `preprocessing.py` files, by design:** `training/preprocessing.py` runs once,
> offline, to turn raw PHM `.txt` files into the tensors every training script consumes.
> `core/preprocessing.py` runs on every live request, transforming an incoming sensor window
> (filterbank + CWT) for the deployed model. They don't share code paths.

**Pages in the UI:** Dashboard · **Instant Diagnosis** (manual sensor input → full detailed report) ·
Live Monitor · Causal Analysis · Decision Engine · Maintenance Log · Alert Settings · Model Manager.

---

## 🚀 Quick Start (3 steps)

### Step 1 — Install and run (demo mode, no models needed)
```bash
git clone <your-repo>
cd hydraulic_pdm
./run.sh ui
# Opens at http://localhost:8501
```
The app runs in demo mode with a realistic simulator if no model files are present.

### Step 2 — Train models on Kaggle (see Training section below)

### Step 3 — Add model files and reload
```bash
# Copy downloaded files to models/
cp ~/Downloads/hydraulic_model.pt      models/
cp ~/Downloads/raps_calibration.pkl    models/
cp ~/Downloads/var_causal_graph.pkl    models/
cp ~/Downloads/iql_policy.pt           models/
# Restart the app — it auto-detects and loads them
./run.sh ui
```

---

## 🏋 Training on Kaggle

| Script (`training/`) | Produces | Consumed by |
|---|---|---|
| `preprocessing.py` | `data/processed/` (train/val/cal/test splits + causal time series) | every script below |
| `train_mamba_ssm.py` | `hydraulic_model.pt` | `core/models.py` |
| `train_raps.py` | `raps_calibration.pkl` | `core/raps.py` |
| `train_causal_var.py` | `var_causal_graph.pkl` | Causal Analysis page |
| `train_iql_policy.py` | `iql_policy.pt` | trained, not yet wired in — see note below |

### Prerequisites
1. Download the PHM 2006 dataset (Helwig, Pignanelli & Schütze, 2015) from the
   [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)
   — this is the original, canonical source.
   ([Kaggle mirror](https://kaggle.com/datasets/jjacobsson/condition-monitoring-of-hydraulic-systems)
   also available if you'd rather use a Kaggle Dataset input directly.)
2. Create a free Kaggle account at kaggle.com (needed to run the training notebooks, regardless of
   which source you download the raw data from)

### Step 0 — Preprocess locally
```bash
# Put PHM 2006 .txt files in data/raw/
# Then run:
python training/preprocessing.py
# Produces data/processed/ — upload this folder as a Kaggle Dataset
```

### Notebook 1 — Train Mamba fault detector + calibrate RAPS (~30 min, GPU T4)
```
1. Create new Kaggle Notebook, enable GPU T4
2. Add your phm2006-processed dataset as input
3. Copy training/train_mamba_ssm.py into a cell → run it
4. Copy training/train_raps.py into the next cell → run it
   (it loads the model just trained and calibrates on the held-out cal split)
5. Download hydraulic_model.pt + raps_calibration.pkl
```

### Notebook 2 — Train VAR causal graph (CPU only — no GPU needed)
```
1. Create new Kaggle Notebook (GPU not required — VAR is a classical statistical fit,
   runs in a couple of minutes even on CPU)
2. Add your phm2006-processed dataset as input
3. Copy training/train_causal_var.py into a cell → run it
4. Download var_causal_graph.pkl
```

### Notebook 3 — Train IQL decision policy (~15–20 min, GPU optional)
```
1. Same setup (no PHM data needed for this one — trains against a simulated
   degradation environment, so it's light enough to run on CPU if you'd rather)
2. Copy training/train_iql_policy.py into a cell → run it
3. Download iql_policy.pt
```

---

## 📡 API Usage

Start the API alongside the UI:
```bash
./run.sh both
# Streamlit: http://localhost:8501
# FastAPI:   http://localhost:8000
# API docs:  http://localhost:8000/docs
```

### Example: Predict from CSV
```bash
curl -X POST http://localhost:8000/predict/csv \
  -F "file=@my_sensor_data.csv"
```

### Example: Single window prediction
```python
import requests, numpy as np

# Generate 100 readings per sensor
window = {
    "PS1": np.random.normal(158, 8, 100).tolist(),
    "PS2": np.random.normal(104, 7, 100).tolist(),
    "PS3": np.random.normal(30.5, 3, 100).tolist(),
    "PS4": np.random.normal(8.0, 0.6, 100).tolist(),
    "PS5": np.random.normal(8.5, 0.4, 100).tolist(),
    "PS6": np.random.normal(8.5, 0.4, 100).tolist(),
    "FS1": np.random.normal(2.15, 0.12, 100).tolist(),
    "VS1": np.random.normal(0.52, 0.08, 100).tolist(),
}
r = requests.post("http://localhost:8000/predict", json=window)
print(r.json())
```

---

## 📱 SMS Alerts Setup

Twilio is **already configured** in `.streamlit/secrets.toml` and `.env` (both gitignored —
never commit them). To change the number or rotate the auth token later:

1. Get your new Account SID / Auth Token / number at [twilio.com/console](https://console.twilio.com)
2. Edit **either** file (both are read; Streamlit secrets take priority, `.env` is the
   fallback used by the standalone FastAPI backend):
```toml
# .streamlit/secrets.toml
TWILIO_ACCOUNT_SID = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
TWILIO_AUTH_TOKEN  = "your_auth_token_here"
TWILIO_FROM_NUMBER = "+1415xxxxxxx"       # your Twilio number
ALERT_PHONE_NUMBER = "+919876543210"      # your mobile number
```
3. Restart the app
4. Test from the **Alert Settings** page, or from **Instant Diagnosis** → "Check Alert Conditions"

Alert thresholds:
- 🔴 **CRITICAL** — P(failure) > 35% or Severity = 3 → SMS immediately
- 🟡 **WARNING** — P(progressive) > 45% or Severity = 2 → SMS (10 min cooldown)

---

## 🧪 Run Tests
```bash
./run.sh test
# OR
pytest tests/ -v --tb=short
```

---

## 🐳 Docker
```bash
./run.sh docker
# Starts both UI (8501) and API (8000) in containers
```

---

## 📊 Input CSV Format

Upload sensor data from the Live Monitor page. Required columns:

| Column | Sensor | Unit | Rate |
|--------|--------|------|------|
| PS1 | Pressure point 1 | bar | 100Hz |
| PS2 | Pressure point 2 | bar | 100Hz |
| PS3 | Pressure point 3 | bar | 100Hz |
| PS4 | Pressure point 4 | bar | 100Hz |
| PS5 | Pressure point 5 | bar | 100Hz |
| PS6 | Pressure point 6 | bar | 100Hz |
| FS1 | Flow rate | L/min | 100Hz |
| VS1 | Vibration | mm/s | 100Hz |

Minimum 100 rows per file (= 1 inference window).

---

## 🤖 System Output per Window

```json
{
  "Prediction":   "Moderate Fault — Severity 2",
  "Pred set":     "[1, 2]  — UNCERTAIN",
  "Coverage":     "≥ 90% guarantee (RAPS conformal)",
  "Causal chain": "PS1 drop → FS1 anomaly (lag 3) → VS1 rise (lag 2)",
  "Top sensor":   "PS1 (attribution: 0.82)",
  "Health belief":"Progressive Degradation: 68%",
  "Decision":     "SCHEDULE MAINTENANCE",
  "Cost if ignored (30 days)": "£9,400",
  "Cost if scheduled":         "£1,200"
}
```

---

## 📚 Model Architecture

| Layer | Model | Role |
|-------|-------|------|
| Preprocessing | Learnable Filterbank + CWT | Fault-frequency extraction |
| Temporal encoder | Bidirectional Selective SSM (Mamba-inspired) | Degradation pattern detection |
| Uncertainty | RAPS Conformal Prediction | ≥90% coverage guarantee |
| Causal discovery | VAR (Vector Autoregression) | Root cause attribution with time lags |
| Decision | 5-state POMDP (PBVI, CVaR₀.₁ objective) | Optimal maintenance action |
| Alerts | Twilio SMS | Phone notifications |

> **Note on Notebook 3 (IQL):** it trains a working offline Q-learning policy
> (`iql_policy.pt`), but that policy isn't wired into the live decision engine yet —
> `core/pomdp.py`'s PBVI solver is what actually drives recommendations today,
> and it self-solves in a few seconds on first run (then caches to
> `models/pomdp_policy.pkl`). Connecting the trained IQL network requires a
> design decision on how to map the pipeline's continuous belief onto the
> discrete state features it was trained on — happy to build that out as a
> follow-up if useful.

---

## 📄 License

MIT — use freely for research and industrial applications.