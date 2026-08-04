"""
End-to-end inference pipeline.
Connects Preprocessing → Model → RAPS → POMDP → Explanation.
"""
import numpy as np
import torch
import joblib
from typing import Dict, List, Optional, Tuple
import yaml
from pathlib import Path

from core.models       import HydraulicFaultDetector, load_model
from core.raps         import RAPSCalibrator, RAPSPredictor
from core.pomdp        import HydraulicPOMDP, STATE_NAMES, ACTION_NAMES, STATE_COLORS
from core.preprocessing import AdaptiveZScore


class InferencePipeline:
    """
    Full inference pipeline for one sensor window.
    Call .run(window) to get a complete diagnostic result.
    """
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model:      Optional[HydraulicFaultDetector] = None
        self.raps:       Optional[RAPSPredictor]          = None
        self.pomdp:      Optional[HydraulicPOMDP]         = None
        self.normaliser: Optional[AdaptiveZScore]         = None
        self.rhino:      Optional[Dict]                   = None   # learned causal graph, if trained
        self.belief      = np.array([0.80, 0.12, 0.05, 0.02, 0.01], dtype=np.float32)
        self.last_action = 0
        self.history: List[Dict] = []
        self._loaded = False

    def load(self) -> bool:
        """Load model, RAPS calibration, and POMDP policy. Returns True on success."""
        cfg  = self.config
        ok   = True

        # Model
        mpath = Path(cfg["app"]["model_path"])
        if mpath.exists():
            try:
                self.model = load_model(str(mpath), cfg, self.device)
            except Exception as e:
                print(f"[Pipeline] Model load error: {e}")
                ok = False
        else:
            ok = False

        # RAPS
        rpath = Path(cfg["app"]["raps_path"])
        if rpath.exists():
            try:
                cal        = RAPSCalibrator.load(str(rpath))
                self.raps  = RAPSPredictor(cal)
            except Exception as e:
                print(f"[Pipeline] RAPS load error: {e}")
                ok = False

        # RHINO — learned causal graph (from kaggle/train_notebook2_rhino.py)
        rhpath = Path(cfg["app"].get("rhino_path", "models/rhino_graph.pkl"))
        if rhpath.exists():
            try:
                self.rhino = joblib.load(str(rhpath))
            except Exception as e:
                print(f"[Pipeline] RHINO load error: {e}")
                self.rhino = None

        # POMDP — PBVI solves in under a second, so we cache the solved
        # alpha-vectors to disk and reuse them on the next startup instead
        # of re-solving every time.
        self.pomdp = HydraulicPOMDP(cfg)
        ppath = Path("models/pomdp_policy.pkl")
        if ppath.exists():
            try:
                self.pomdp.load_policy(str(ppath))
            except Exception:
                pass
        if self.pomdp.alpha_vectors is None:
            self.pomdp.solve(n_iter=200, verbose=False)
            try:
                ppath.parent.mkdir(parents=True, exist_ok=True)
                self.pomdp.save(str(ppath))
            except Exception as e:
                print(f"[Pipeline] Could not cache POMDP policy: {e}")

        # Normaliser
        sc = cfg["sensors"]
        self.normaliser = AdaptiveZScore(sc["nominal_mean"], sc["nominal_std"])

        self._loaded = ok
        return ok

    # ── INFERENCE ─────────────────────────────────────────────────────────
    def run(self, window: np.ndarray) -> Dict:
        """
        Full inference on one window.
        window: (window_size, n_sensors) numpy array

        Returns dict with all diagnostic fields.
        """
        normaliser = self.normaliser
        pomdp = self.pomdp
        if normaliser is None or pomdp is None:
            raise RuntimeError("Pipeline is not initialised; call load() before run().")

        # Normalise
        norm_w = normaliser.normalise(window)        # (T, C)

        # Model forward pass
        softmax_probs, severity_idx = self._model_forward(norm_w)

        # RAPS prediction set
        pred_set, uncertainty_label = self._raps_forward(softmax_probs)

        # Belief update
        new_belief = pomdp.belief_update_from_set(
            self.belief, self.last_action, pred_set or [severity_idx])
        self.belief = new_belief

        # POMDP action
        action_idx, exp_cost, all_costs = pomdp.get_action(self.belief)
        self.last_action = action_idx

        # Update normaliser baseline
        normaliser.update_baseline(window, float(self.belief[0]))

        # Causal attribution (simplified — uses sensor variance contribution)
        attribution = self._causal_attribution(window, severity_idx)

        # Build result
        result = {
            "severity_idx":      severity_idx,
            "severity_probs":    softmax_probs.tolist(),
            "pred_set":          pred_set,
            "uncertainty_label": uncertainty_label,
            "belief":            self.belief.tolist(),
            "action_idx":        action_idx,
            "action_name":       ACTION_NAMES[action_idx],
            "exp_cost_30d":      pomdp.get_30day_expected_cost(
                                     self.belief, action_idx),
            "all_action_costs":  all_costs.tolist(),
            "attribution":       attribution,
            "dominant_state":    int(np.argmax(self.belief)),
            "dominant_state_name": STATE_NAMES[int(np.argmax(self.belief))],
        }
        self.history.append(result)
        if len(self.history) > 500:
            self.history = self.history[-500:]
        return result

    def _model_forward(self, norm_w: np.ndarray) -> Tuple[np.ndarray, int]:
        """Run model or fallback heuristic."""
        if self.model is not None:
            t = torch.from_numpy(norm_w).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                logits = self.model(t)[0].cpu().numpy()
            probs = self._softmax(logits)
            return probs, int(np.argmax(probs))
        else:
            # Demo mode: derive severity from sensor anomaly score
            anomaly = float(np.abs(norm_w).max())
            if anomaly < 1.5: sev = 0
            elif anomaly < 2.5: sev = 1
            elif anomaly < 3.5: sev = 2
            else: sev = 3
            probs = np.zeros(4, dtype=np.float32)
            probs[sev] = 0.80
            for i in range(4):
                if i != sev:
                    probs[i] = 0.20 / 3
            return probs, sev

    def _raps_forward(self, probs: np.ndarray) -> Tuple[List[int], str]:
        """Run RAPS or fallback."""
        if self.raps is not None:
            pred_set = self.raps.predict_set(probs)
            label    = self.raps.uncertainty_level(probs)
        else:
            # Fallback: use highest-prob class only if confident
            max_p = float(probs.max())
            best  = int(np.argmax(probs))
            if max_p > 0.70:
                pred_set, label = [best], "CONFIDENT"
            elif max_p > 0.50:
                # Include top 2
                top2 = sorted(np.argsort(probs)[-2:].tolist())
                pred_set, label = top2, "UNCERTAIN"
            else:
                pred_set, label = list(range(4)), "HIGH UNCERTAINTY"
        return pred_set, label

    def _causal_attribution(self, window: np.ndarray,
                            severity: int) -> Dict[str, float]:
        """
        Causal attribution per sensor.

        If a trained RHINO/VAR causal graph (models/rhino_graph.pkl) is
        loaded, attribution combines each sensor's current anomaly (z-score)
        with its learned *outgoing* causal influence on the rest of the
        system — a sensor that is both anomalous and a strong upstream
        cause scores highest. This mirrors causal_shap_fn() in
        kaggle/train_notebook2_rhino.py so training and inference agree.

        Falls back to plain anomaly z-scores when no causal graph is
        available (demo mode / model not yet trained).
        """
        sensor_names = self.config["sensors"]["names"]
        means        = np.array(self.config["sensors"]["nominal_mean"])
        stds         = np.array(self.config["sensors"]["nominal_std"])
        z_scores = {
            name: float(np.abs((window[:, i] - means[i]) / (stds[i] + 1e-8)).mean())
            for i, name in enumerate(sensor_names)
        }

        if self.rhino is not None:
            try:
                graph_names = self.rhino["sensors"]
                weights     = np.asarray(self.rhino["graph_weights"])  # (N,N,L)
                scores = {}
                for i, name in enumerate(graph_names):
                    outgoing = float(weights[i, :, :].sum())
                    anomaly  = z_scores.get(name, 0.0)
                    scores[name] = outgoing * anomaly
                max_s = max(scores.values()) if scores else 0.0
                if max_s > 1e-8:
                    return {k: round(v / max_s, 3) for k, v in scores.items()}
            except Exception as e:
                print(f"[Pipeline] RHINO attribution error, falling back: {e}")

        return {name: round(min(z / 4.0, 1.0), 3) for name, z in z_scores.items()}

    def causal_edges(self) -> Tuple[List[dict], str]:
        """
        Return (active_edges, method) for the causal graph visualisation.
        active_edges: list of {cause, effect, lag, weight} using real sensor
        names — always the true 8 sensors (PS1-PS6, FS1, VS1), never
        placeholder nodes. Falls back to a physically-plausible default
        graph (same skeleton used to train RHINO) when no trained graph is
        loaded yet, so the UI is correct even in demo mode.
        """
        if self.rhino is not None and self.rhino.get("active_edges"):
            return self.rhino["active_edges"], self.rhino.get("method", "RHINO")

        names = self.config["sensors"]["names"]  # PS1..PS6, FS1, VS1
        default_edges = [
            ("PS1", "PS2", 1, 0.55), ("PS1", "FS1", 3, 0.82), ("PS1", "PS4", 2, 0.30),
            ("PS2", "FS1", 2, 0.48), ("PS2", "PS4", 1, 0.25),
            ("PS3", "VS1", 1, 0.40), ("PS3", "FS1", 2, 0.22),
            ("FS1", "VS1", 2, 0.70), ("FS1", "PS1", 4, 0.15),
            ("PS4", "VS1", 2, 0.35), ("PS5", "VS1", 1, 0.28), ("PS6", "FS1", 1, 0.20),
            ("VS1", "PS5", 3, 0.18), ("VS1", "PS6", 3, 0.16),
        ]
        edges = [{"cause": c, "effect": e, "lag": lag, "weight": w}
                  for c, e, lag, w in default_edges if c in names and e in names]
        return edges, "Default (untrained skeleton)"

    def run_once(self, window: np.ndarray, prior_belief: Optional[np.ndarray] = None) -> Dict:
        """
        Run a single, self-contained diagnosis on one window WITHOUT mutating
        the pipeline's live belief/history/normaliser state.

        This is what the "Instant Diagnosis" manual-input page uses: testing
        a hypothetical or manually-entered reading should never contaminate
        the continuous belief trajectory that the Dashboard / Live Monitor
        pages are tracking for the real (simulated or uploaded) stream.
        `run()` remains the stateful, continuous-monitoring entry point.
        """
        normaliser = self.normaliser
        pomdp = self.pomdp
        if normaliser is None or pomdp is None:
            raise RuntimeError("Pipeline is not initialised; call load() before run_once().")

        norm_w = normaliser.normalise(window)
        softmax_probs, severity_idx = self._model_forward(norm_w)
        pred_set, uncertainty_label = self._raps_forward(softmax_probs)

        belief = (np.array(prior_belief, dtype=np.float32)
                  if prior_belief is not None
                  else np.array([0.80, 0.12, 0.05, 0.02, 0.01], dtype=np.float32))
        belief = pomdp.belief_update_from_set(belief, 0, pred_set or [severity_idx])

        action_idx, exp_cost, all_costs = pomdp.get_action(belief)
        attribution = self._causal_attribution(window, severity_idx)

        return {
            "severity_idx":      severity_idx,
            "severity_probs":    softmax_probs.tolist(),
            "pred_set":          pred_set,
            "uncertainty_label": uncertainty_label,
            "belief":            belief.tolist(),
            "action_idx":        action_idx,
            "action_name":       ACTION_NAMES[action_idx],
            "exp_cost_30d":      pomdp.get_30day_expected_cost(belief, action_idx),
            "all_action_costs":  all_costs.tolist(),
            "attribution":       attribution,
            "dominant_state":    int(np.argmax(belief)),
            "dominant_state_name": STATE_NAMES[int(np.argmax(belief))],
        }

    def reset_belief(self):
        self.belief      = np.array([0.80, 0.12, 0.05, 0.02, 0.01], dtype=np.float32)
        self.last_action = 0
        self.history.clear()

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()
