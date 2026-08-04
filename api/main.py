"""
FastAPI REST API for Hydraulic PDM System.
Allows external systems, dashboards, or mobile apps to query the pipeline.

Run: uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd
import io
import time
import datetime
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.pipeline import InferencePipeline
from core.pomdp    import STATE_NAMES, ACTION_NAMES
from utils.alerts  import AlertSystem
from utils.data_sim import SensorSimulator

# ─────────────────────────── APP INIT ────────────────────────────────────────
app = FastAPI(
    title       = "HydraulicPDM API",
    description = "REST API for Hydraulic Pump Predictive Maintenance System",
    version     = "2.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ─────────────────────────── GLOBAL STATE ────────────────────────────────────
_pipeline  = None
_alert_sys = None
_simulator = None
_log: List[Dict] = []


def get_pipeline() -> InferencePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = InferencePipeline()
        _pipeline.load()
    return _pipeline


def get_alert_sys() -> AlertSystem:
    global _alert_sys
    if _alert_sys is None:
        _alert_sys = AlertSystem()
    return _alert_sys


def get_simulator() -> SensorSimulator:
    global _simulator
    if _simulator is None:
        _simulator = SensorSimulator(seed=42)
    return _simulator


# ─────────────────────────── SCHEMAS ─────────────────────────────────────────
class SensorWindow(BaseModel):
    """Raw sensor window: 100 timesteps × 8 sensors."""
    PS1: List[float] = Field(..., min_length=10, max_length=6000)
    PS2: List[float] = Field(..., min_length=10, max_length=6000)
    PS3: List[float] = Field(..., min_length=10, max_length=6000)
    PS4: List[float] = Field(..., min_length=10, max_length=6000)
    PS5: List[float] = Field(..., min_length=10, max_length=6000)
    PS6: List[float] = Field(..., min_length=10, max_length=6000)
    FS1: List[float] = Field(..., min_length=10, max_length=6000)
    VS1: List[float] = Field(..., min_length=10, max_length=6000)


class DiagnosticResult(BaseModel):
    timestamp:         str
    severity_idx:      int
    severity_label:    str
    severity_probs:    List[float]
    prediction_set:    List[int]
    uncertainty:       str
    belief:            List[float]
    dominant_state:    int
    dominant_state_name: str
    action_idx:        int
    action_name:       str
    attribution:       Dict[str, float]
    exp_cost_30d:      float
    all_action_costs:  List[float]
    model_loaded:      bool


class SimulateRequest(BaseModel):
    fault_state: int = Field(0, ge=0, le=4,
        description="0=Healthy, 1=EarlyDeg, 2=Progressive, 3=SensorAnom, 4=Critical")
    n_windows: int  = Field(1, ge=1, le=50)


class AlertRequest(BaseModel):
    phone_number: str  = Field(..., description="E.164 format e.g. +919876543210")
    level: str         = Field("CRITICAL", description="CRITICAL | WARNING | INFO")
    message: str       = Field("Test alert from HydraulicPDM")


class OverrideRequest(BaseModel):
    action_idx: int    = Field(..., ge=0, le=4)
    reason: str        = Field(..., min_length=3)


# ─────────────────────────── HELPERS ─────────────────────────────────────────
SEVERITY_LABELS = ["HEALTHY", "SLIGHT FAULT", "MODERATE FAULT", "SEVERE FAULT"]


def _window_from_body(body: SensorWindow) -> np.ndarray:
    """Convert request body to (T, 8) numpy array."""
    cols = [body.PS1, body.PS2, body.PS3, body.PS4,
            body.PS5, body.PS6, body.FS1, body.VS1]
    n = min(len(c) for c in cols)
    n = min(n, 100)    # cap at 100
    arr = np.array([c[:n] for c in cols], dtype=np.float32).T   # (n, 8)
    # Pad to 100 if shorter
    if arr.shape[0] < 100:
        pad = np.tile(arr[-1:], (100 - arr.shape[0], 1))
        arr = np.concatenate([arr, pad], axis=0)
    return arr[:100]


def _format_result(res: dict, loaded: bool) -> dict:
    """Build the JSON-safe response dict. Every numeric value is explicitly
    cast to a native Python type — numpy scalars (e.g. float32) are not
    JSON-serialisable and will crash FastAPI's response encoder if they leak
    through un-cast."""
    return {
        "timestamp":           datetime.datetime.now().isoformat(),
        "severity_idx":        int(res["severity_idx"]),
        "severity_label":      SEVERITY_LABELS[res["severity_idx"]],
        "severity_probs":      [round(float(p), 4) for p in res["severity_probs"]],
        "prediction_set":      [int(s) for s in res["pred_set"]],
        "uncertainty":         res["uncertainty_label"],
        "belief":              [round(float(b), 4) for b in res["belief"]],
        "dominant_state":      int(res["dominant_state"]),
        "dominant_state_name": res["dominant_state_name"],
        "action_idx":          int(res["action_idx"]),
        "action_name":         res["action_name"],
        "attribution":         {k: round(float(v), 4) for k, v in res["attribution"].items()},
        "exp_cost_30d":        round(float(res["exp_cost_30d"]), 2),
        "all_action_costs":    [round(float(c), 2) for c in res["all_action_costs"]],
        "model_loaded":        loaded,
    }


# ─────────────────────────── ROUTES ──────────────────────────────────────────

@app.get("/", tags=["System"])
def root():
    """API health check."""
    return {
        "name":    "HydraulicPDM API",
        "version": "2.0.0",
        "status":  "running",
        "time":    datetime.datetime.now().isoformat(),
        "docs":    "/docs",
    }


@app.get("/health", tags=["System"])
def health():
    """Detailed system health."""
    p = get_pipeline()
    return {
        "api":         "ok",
        "model":       "loaded" if p._loaded else "demo",
        "raps":        "loaded" if p.raps else "fallback",
        "pomdp":       "loaded" if p.pomdp is not None and p.pomdp.alpha_vectors is not None else "heuristic",
        "alerts":      "configured" if get_alert_sys().is_configured else "unconfigured",
        "device":      p.device,
        "belief":      p.belief.tolist(),
        "step":        len(p.history),
        "timestamp":   datetime.datetime.now().isoformat(),
    }


@app.post("/predict", response_model=DiagnosticResult, tags=["Inference"])
def predict(body: SensorWindow):
    """
    Run full inference on a sensor window.
    Send 100 readings per sensor (1 second at 100Hz).
    Returns fault prediction, uncertainty set, causal attribution, and recommended action.
    """
    try:
        window = _window_from_body(body)
        p      = get_pipeline()
        result = p.run(window)
        _log.insert(0, _format_result(result, p._loaded))
        if len(_log) > 500:
            _log.clear()
            _log.extend(_log[:500])
        return _format_result(result, p._loaded)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/csv", tags=["Inference"])
async def predict_csv(file: UploadFile = File(...)):
    """
    Upload a CSV file with columns PS1..PS6, FS1, VS1.
    Returns predictions for every 100-row window in the file.
    """
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        required = ["PS1","PS2","PS3","PS4","PS5","PS6","FS1","VS1"]
        missing  = [c for c in required if c not in df.columns]
        if missing:
            raise HTTPException(400, detail=f"Missing columns: {missing}")

        p       = get_pipeline()
        results = []
        n_wins  = len(df) // 100

        for i in range(max(1, n_wins)):
            start  = i * 100
            end    = start + 100
            chunk  = df[required].iloc[start:end].values.astype(np.float32)
            if len(chunk) < 100:
                break
            result = p.run(chunk)
            results.append(_format_result(result, p._loaded))

        return {
            "filename":    file.filename,
            "rows":        len(df),
            "windows":     len(results),
            "predictions": results,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/simulate", tags=["Simulation"])
def simulate(body: SimulateRequest):
    """
    Generate simulated sensor windows and run inference.
    Useful for demos without real sensor hardware.
    """
    sim = get_simulator()
    p   = get_pipeline()
    sim.set_state(body.fault_state)

    results = []
    for _ in range(body.n_windows):
        window = sim.generate_window(100)
        result = p.run(window)
        results.append(_format_result(result, p._loaded))

    return {
        "fault_state": body.fault_state,
        "fault_state_name": STATE_NAMES[body.fault_state],
        "n_windows":  body.n_windows,
        "results":    results,
        "summary": {
            "dominant_action": ACTION_NAMES[results[-1]["action_idx"]] if results else None,
            "final_belief":    results[-1]["belief"] if results else None,
            "max_severity":    max(r["severity_idx"] for r in results) if results else 0,
        }
    }


@app.get("/belief", tags=["State"])
def get_belief():
    """Return the current POMDP belief state."""
    p = get_pipeline()
    return {
        "belief":              p.belief.tolist(),
        "dominant_state":      int(np.argmax(p.belief)),
        "dominant_state_name": STATE_NAMES[int(np.argmax(p.belief))],
        "last_action":         ACTION_NAMES[p.last_action],
        "history_length":      len(p.history),
    }


@app.post("/belief/reset", tags=["State"])
def reset_belief():
    """Reset POMDP belief to healthy prior."""
    p = get_pipeline()
    p.reset_belief()
    return {"status": "reset", "belief": p.belief.tolist()}


@app.get("/history", tags=["State"])
def get_history(limit: int = 50):
    """Return recent inference history."""
    p = get_pipeline()
    hist = p.history[-limit:]
    return {
        "count": len(hist),
        "items": [_format_result(h, p._loaded) for h in hist],
    }


@app.get("/attribution", tags=["Causal"])
def get_attribution():
    """Return the most recent causal attribution scores."""
    p = get_pipeline()
    if not p.history:
        return {"attribution": {}, "message": "No inference run yet"}
    last = p.history[-1]
    return {
        "attribution":  last["attribution"],
        "top_sensor":   max(last["attribution"], key=last["attribution"].get,
                            default="N/A"),
        "dominant_state": last["dominant_state_name"],
        "timestamp":    datetime.datetime.now().isoformat(),
    }


@app.post("/alert/test", tags=["Alerts"])
def test_alert(body: AlertRequest):
    """Send a test SMS alert to the given phone number."""
    alert_sys = get_alert_sys()
    result = alert_sys.send(
        level          = body.level,
        fault_type     = "TEST ALERT",
        action         = body.message,
        belief_critical= 0.01,
        sensor_info    = "N/A",
        phone_override = body.phone_number,
    )
    return {
        "sent":   result["sent"],
        "reason": result["reason"],
        "preview":result["body"],
    }


@app.get("/alerts/log", tags=["Alerts"])
def alert_log():
    """Return the recent alert log."""
    alert_sys = get_alert_sys()
    return {
        "configured": alert_sys.is_configured,
        "status":     alert_sys.get_status(),
        "log":        alert_sys.log[:30],
    }


@app.post("/override", tags=["Decision"])
def submit_override(body: OverrideRequest, background_tasks: BackgroundTasks):
    """Submit an operator override for the current recommended action."""
    p = get_pipeline()
    old_action = p.last_action
    p.last_action = body.action_idx
    entry = {
        "timestamp":    datetime.datetime.now().isoformat(),
        "original":     ACTION_NAMES[old_action],
        "override":     ACTION_NAMES[body.action_idx],
        "reason":       body.reason,
    }
    _log.insert(0, {"type": "override", **entry})
    return {
        "status":   "override_logged",
        "original": ACTION_NAMES[old_action],
        "override": ACTION_NAMES[body.action_idx],
        "reason":   body.reason,
    }


@app.get("/log", tags=["System"])
def get_log(limit: int = 20):
    """Return recent inference + override log."""
    return {"count": len(_log), "items": _log[:limit]}


@app.get("/sensors/nominal", tags=["System"])
def nominal_values():
    """Return nominal sensor ranges for reference."""
    names = ["PS1","PS2","PS3","PS4","PS5","PS6","FS1","VS1"]
    units = ["bar","bar","bar","bar","bar","bar","L/min","mm/s"]
    means = [158.0,104.0,30.5,8.0,8.5,8.5,2.15,0.52]
    stds  = [8.0,7.0,3.0,0.6,0.4,0.4,0.12,0.08]
    return {
        "sensors": [
            {"name":n,"unit":u,"nominal_mean":m,"nominal_std":s,
             "warning_low":round(m-2*s,2),"warning_high":round(m+2*s,2)}
            for n,u,m,s in zip(names,units,means,stds)
        ]
    }
