"""
Preprocessing: Z-score normalisation, CWT scalogram, windowing, PHM2006 loader.
"""
import numpy as np
import pywt
from pathlib import Path
from typing import Tuple, List, Optional, cast
import pandas as pd


SENSOR_FILES = {
    "PS1": ("PS1.txt", 100), "PS2": ("PS2.txt", 100), "PS3": ("PS3.txt", 100),
    "PS4": ("PS4.txt", 100), "PS5": ("PS5.txt", 100), "PS6": ("PS6.txt", 100),
    "FS1": ("FS1.txt", 10),  "VS1": ("VS1.txt", 100),
}
LABEL_FILE  = "profile.txt"
TARGET_HZ   = 100
CYCLE_LEN   = 6000   # samples per cycle at 100Hz (60s)


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE Z-SCORE NORMALISER
# ─────────────────────────────────────────────────────────────────────────────
class AdaptiveZScore:
    """
    Rolling healthy-baseline Z-score normaliser.
    Baseline is only updated when POMDP reports healthy belief > threshold.
    """
    def __init__(self, nominal_mean: np.ndarray, nominal_std: np.ndarray,
                 update_threshold: float = 0.70, window_samples: int = 18000):
        self.mean      = np.array(nominal_mean, dtype=np.float32)
        self.std       = np.array(nominal_std,  dtype=np.float32)
        self.threshold = update_threshold
        self.buffer_sz = window_samples
        self._buffer: Optional[np.ndarray] = None

    def normalise(self, x: np.ndarray) -> np.ndarray:
        # x: (T, C) — one window
        return (x - self.mean) / (self.std + 1e-8)

    def update_baseline(self, window: np.ndarray, healthy_belief: float):
        if healthy_belief > self.threshold:
            if self._buffer is None:
                self._buffer = window
            else:
                self._buffer = np.concatenate([self._buffer, window], axis=0)
                self._buffer = self._buffer[-self.buffer_sz:]
            if len(self._buffer) >= 300:
                self.mean = self._buffer.mean(axis=0)
                self.std  = self._buffer.std(axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# CWT SCALOGRAM
# ─────────────────────────────────────────────────────────────────────────────
def compute_cwt_scalogram(signal: np.ndarray,
                          n_scales: int = 32,
                          wavelet: str = "morl") -> np.ndarray:
    """
    CWT of a 1D signal.
    Returns magnitude scalogram: (n_scales, T).
    Uses 32 scales for speed; original design uses 64.
    """
    scales = np.geomspace(1, 64, num=n_scales)
    try:
        coef, _ = pywt.cwt(signal.astype(np.float64), scales, wavelet)
        return np.abs(coef).astype(np.float32)     # (n_scales, T)
    except Exception:
        return np.zeros((n_scales, len(signal)), dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# TIME-DOMAIN FEATURES (supplementary)
# ─────────────────────────────────────────────────────────────────────────────
def extract_time_features(window: np.ndarray) -> np.ndarray:
    """window: (T, C) → (8*C,) feature vector"""
    feats = []
    for c in range(window.shape[1]):
        s = window[:, c]
        feats.extend([
            float(np.sqrt(np.mean(s**2))),          # RMS
            float(np.max(np.abs(s))),               # Peak
            float(np.max(np.abs(s)) / (np.sqrt(np.mean(s**2)) + 1e-8)),  # Crest
            cast(float, pd.Series(s, dtype="float64").kurtosis()),  # Kurtosis
            cast(float, pd.Series(s, dtype="float64").skew()),      # Skewness
            float(np.mean(s)),                      # Mean
            float(np.std(s)),                       # Std
            float(np.std(s) / (np.abs(np.mean(s)) + 1e-8)),  # CoV
        ])
    return np.array(feats, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# WINDOWING
# ─────────────────────────────────────────────────────────────────────────────
def create_windows(data: np.ndarray,
                   window_size: int = 100,
                   hop: int = 50) -> np.ndarray:
    """data: (T, C) → (n_windows, window_size, C)"""
    T = data.shape[0]
    starts  = range(0, T - window_size + 1, hop)
    windows = [data[s: s + window_size] for s in starts]
    return np.stack(windows, axis=0).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# PHM 2006 DATASET LOADER
# ─────────────────────────────────────────────────────────────────────────────
class PHM2006Loader:
    """
    Loads the PHM 2006 Hydraulic Condition Monitoring dataset.

    Expected folder structure (after Kaggle download):
      data/
        PS1.txt, PS2.txt, ..., VS1.txt, FS1.txt  (sensor files)
        profile.txt                               (fault labels)

    Each sensor file: rows=cycles, cols=samples.
    profile.txt: cols=[cooler, valve, pump, accumulator] severity 0-3.
    """
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)

    def load_all(self, target_sensor: str = "pump",
                 window_size: int = 100, hop: int = 50
                 ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Returns:
            X: (N_windows, window_size, n_sensors)
            y: (N_windows,) severity labels 0-3
            sensor_names: list of sensor names
        """
        sensor_col = {"cooler": 0, "valve": 1, "pump": 2, "accumulator": 3}[target_sensor]

        # Load labels
        labels_df = pd.read_csv(self.data_dir / LABEL_FILE, sep=r"\s+", header=None)
        cycle_labels = labels_df.iloc[:, sensor_col].values.astype(np.int64)

        # Load and align sensors
        all_sensors = []
        sensor_names = []
        for name, (fname, hz) in SENSOR_FILES.items():
            fpath = self.data_dir / fname
            if not fpath.exists():
                continue
            df = pd.read_csv(fpath, sep=r"\s+", header=None)
            arr = df.values  # (n_cycles, n_samples_at_hz)

            if hz < TARGET_HZ:
                # Upsample by forward-fill
                factor = TARGET_HZ // hz
                arr = np.repeat(arr, factor, axis=1)[:, :CYCLE_LEN]

            all_sensors.append(arr[:, :CYCLE_LEN])
            sensor_names.append(name)

        # Stack: (n_cycles, CYCLE_LEN, n_sensors)
        data_3d  = np.stack(all_sensors, axis=2).astype(np.float32)
        n_cycles = min(data_3d.shape[0], len(cycle_labels))
        data_3d  = data_3d[:n_cycles]
        cycle_labels = cycle_labels[:n_cycles]

        # Window each cycle
        all_X, all_y = [], []
        for c in range(n_cycles):
            cycle_data = data_3d[c]                            # (CYCLE_LEN, S)
            wins = create_windows(cycle_data, window_size, hop)
            all_X.append(wins)
            all_y.extend([cycle_labels[c]] * len(wins))

        X = np.concatenate(all_X, axis=0)
        y = np.array(all_y, dtype=np.int64)
        return X, y, sensor_names

    def split_by_cycle(self, X: np.ndarray, y: np.ndarray,
                       train_frac: float = 0.70,
                       val_frac:   float = 0.15
                       ) -> Tuple:
        """
        Split windows by original cycle order (no data leakage).
        Returns: X_train, X_val, X_test, y_train, y_val, y_test
        """
        n = len(X)
        t = int(n * train_frac)
        v = int(n * (train_frac + val_frac))
        return X[:t], X[t:v], X[v:], y[:t], y[t:v], y[v:]
