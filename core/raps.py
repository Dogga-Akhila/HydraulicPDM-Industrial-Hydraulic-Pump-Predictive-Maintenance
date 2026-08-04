"""
RAPS (Regularised Adaptive Prediction Sets) Conformal Prediction.
Provides distribution-free severity-level prediction sets with >=90% coverage.
"""
import numpy as np
import joblib
from typing import List, Optional


class RAPSCalibrator:
    """
    Calibrates RAPS thresholds from a held-out calibration set.
    Call calibrate() once after model training.
    """
    def __init__(self, alpha: float = 0.10, lambda_reg: float = 0.01):
        self.alpha      = alpha
        self.lambda_reg = lambda_reg
        self.q_hat: Optional[float] = None
        self.cal_scores: Optional[np.ndarray] = None

    def _nonconformity_score(self, softmax_probs: np.ndarray,
                             true_label: int) -> float:
        """
        RAPS nonconformity score for one example.
        High score = model was surprised = hard example.
        """
        sorted_idx  = np.argsort(softmax_probs)[::-1]
        rank        = int(np.where(sorted_idx == true_label)[0][0])
        score       = 1.0 - softmax_probs[true_label] + self.lambda_reg * rank
        return float(score)

    def calibrate(self, softmax_probs_cal: np.ndarray,
                  labels_cal: np.ndarray) -> float:
        """
        Compute and store q_hat from calibration set.
        softmax_probs_cal: (N, n_severity)
        labels_cal:        (N,)
        Returns: q_hat
        """
        softmax_probs_cal = np.asarray(softmax_probs_cal, dtype=np.float64)
        labels_cal = np.asarray(labels_cal)
        if softmax_probs_cal.ndim != 2:
            raise ValueError("softmax_probs_cal must have shape (N, n_severity)")
        if labels_cal.ndim != 1 or len(labels_cal) != len(softmax_probs_cal):
            raise ValueError("labels_cal must be a one-dimensional array matching probabilities")
        if len(labels_cal) == 0:
            raise ValueError("Calibration requires at least one labelled example")
        if np.any(labels_cal < 0) or np.any(labels_cal >= softmax_probs_cal.shape[1]):
            raise ValueError("labels_cal contains a class outside the probability columns")

        n = len(labels_cal)
        scores = np.array([
            self._nonconformity_score(softmax_probs_cal[i], int(labels_cal[i]))
            for i in range(n)
        ])
        self.cal_scores = scores
        # Finite-sample corrected quantile
        q_level   = min(np.ceil((n + 1) * (1 - self.alpha)) / n, 1.0)
        # Conformal calibration needs the upper order statistic. NumPy's
        # default linear interpolation can choose a smaller threshold.
        self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        return self.q_hat

    def save(self, path: str):
        joblib.dump({
            "q_hat":      self.q_hat,
            "cal_scores": self.cal_scores,
            "alpha":      self.alpha,
            "lambda_reg": self.lambda_reg,
        }, path)

    @classmethod
    def load(cls, path: str) -> "RAPSCalibrator":
        d = joblib.load(path)
        # Accept both the current key names and the older names produced by
        # earlier versions of kaggle/train_notebook1_mamba_raps.py
        # ('lambda' -> 'lambda_reg', 'scores' -> 'cal_scores'), so a
        # calibration file trained before that fix still loads correctly.
        lambda_reg = d.get("lambda_reg", d.get("lambda"))
        cal_scores = d.get("cal_scores", d.get("scores"))
        obj  = cls(alpha=d["alpha"], lambda_reg=lambda_reg)
        obj.q_hat      = d["q_hat"]
        obj.cal_scores = cal_scores
        return obj


class RAPSPredictor:
    """
    At inference time: returns prediction set C(x) for each input.
    C(x) contains all severity levels not ruled out at coverage 1-alpha.
    """
    def __init__(self, calibrator: RAPSCalibrator):
        assert calibrator.q_hat is not None, "Calibrate first."
        self.calibrator = calibrator

    def predict_set(self, softmax_probs: np.ndarray) -> List[int]:
        """
        softmax_probs: (n_severity,) for ONE window.
        Returns: list of severity levels in prediction set.
        """
        softmax_probs = np.asarray(softmax_probs, dtype=np.float64)
        if softmax_probs.ndim != 1:
            raise ValueError("softmax_probs must be a one-dimensional probability vector")
        q_hat = self.calibrator.q_hat
        if q_hat is None:
            raise RuntimeError("RAPS calibrator has no threshold; call calibrate() first")
        lam   = self.calibrator.lambda_reg
        pred_set = []
        sorted_idx = np.argsort(softmax_probs)[::-1]
        for rank, lbl in enumerate(sorted_idx):
            score = 1.0 - softmax_probs[lbl] + lam * rank
            if score <= q_hat:
                pred_set.append(int(lbl))
        return sorted(pred_set)

    def batch_predict(self, softmax_probs_batch: np.ndarray) -> List[List[int]]:
        """softmax_probs_batch: (N, n_severity) → list of N prediction sets."""
        return [self.predict_set(softmax_probs_batch[i])
                for i in range(len(softmax_probs_batch))]

    def set_size(self, softmax_probs: np.ndarray) -> int:
        return len(self.predict_set(softmax_probs))

    def uncertainty_level(self, softmax_probs: np.ndarray) -> str:
        """Human-readable uncertainty label based on prediction set size."""
        s = self.set_size(softmax_probs)
        if s == 1: return "CONFIDENT"
        if s == 2: return "UNCERTAIN"
        return "HIGH UNCERTAINTY"

    def empirical_coverage(self, softmax_probs: np.ndarray,
                           labels: np.ndarray) -> float:
        """Compute empirical coverage on a test set. Should be >= 1-alpha."""
        covered = sum(
            int(labels[i]) in self.predict_set(softmax_probs[i])
            for i in range(len(labels))
        )
        return covered / len(labels)

    def to_pomdp_observation(self, softmax_probs: np.ndarray,
                             n_severity: int = 4) -> np.ndarray:
        """
        Convert prediction set to POMDP observation likelihood vector.
        Uniform over set members, zero elsewhere.
        """
        pred_set = self.predict_set(softmax_probs)
        obs = np.zeros(n_severity, dtype=np.float32)
        if pred_set:
            obs[pred_set] = 1.0 / len(pred_set)
        return obs
