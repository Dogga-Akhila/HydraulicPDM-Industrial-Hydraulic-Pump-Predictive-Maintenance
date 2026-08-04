"""
Realistic sensor data simulator for demo mode.
Generates plausible hydraulic pump signals without real hardware.
"""
import numpy as np
from typing import Dict, Optional


SENSOR_NAMES  = ["PS1","PS2","PS3","PS4","PS5","PS6","FS1","VS1"]
NOMINAL_MEAN  = [158.0, 104.0, 30.5, 8.0, 8.5, 8.5, 2.15, 0.52]
NOMINAL_STD   = [8.0,   7.0,   3.0,  0.6, 0.4, 0.4, 0.12, 0.08]
SENSOR_UNITS  = ["bar","bar","bar","bar","bar","bar","L/min","mm/s"]


class SensorSimulator:
    """
    Generates realistic multi-sensor hydraulic pump signals.
    Supports: healthy, early degradation, progressive, sensor anomaly, critical.
    """
    def __init__(self, seed: Optional[int] = None):
        self.rng      = np.random.default_rng(seed)
        self._t       = 0          # global time counter
        self._state   = 0          # current health state
        self._drift   = np.zeros(8, dtype=np.float32)

    def set_state(self, state_idx: int):
        """0=Healthy, 1=EarlyDeg, 2=Progressive, 3=SensorAnomaly, 4=Critical"""
        self._state = state_idx
        self._drift = self._compute_drift(state_idx)

    def _compute_drift(self, state: int) -> np.ndarray:
        d = np.zeros(8, dtype=np.float32)
        if state == 0:   # Healthy
            pass
        elif state == 1: # Early degradation — slight pressure drop + vibration
            d[0] = -6.0   # PS1 drops
            d[6] = -0.15  # FS1 drops
            d[7] =  0.18  # VS1 rises
        elif state == 2: # Progressive — significant leakage
            d[0] = -18.0  # PS1
            d[1] = -12.0  # PS2
            d[2] =  -8.0  # PS3
            d[6] =  -0.40 # FS1
            d[7] =   0.45 # VS1
        elif state == 3: # Sensor anomaly — VS1 drifts, others normal
            d[7] =  1.20  # VS1 anomalous
        elif state == 4: # Critical — severe
            d[0] = -35.0
            d[1] = -28.0
            d[6] =  -0.80
            d[7] =   0.90
        return d

    def generate_window(self, window_size: int = 100,
                        sample_rate: int = 100) -> np.ndarray:
        """Generate one window: (window_size, n_sensors)"""
        t      = np.linspace(self._t, self._t + window_size / sample_rate, window_size)
        self._t += window_size / sample_rate

        window = np.zeros((window_size, 8), dtype=np.float32)
        for i in range(8):
            mean = NOMINAL_MEAN[i] + self._drift[i]
            std  = NOMINAL_STD[i]
            # Base signal: mean + noise
            sig  = self.rng.normal(mean, std, window_size).astype(np.float32)
            # Add pump cycle pattern (fundamental frequency ~1Hz)
            sig += 0.3 * std * np.sin(2 * np.pi * 1.0 * t).astype(np.float32)
            # Add bearing frequency (state-dependent amplitude)
            bearing_amp = 0.05 + 0.15 * (self._state / 4.0)
            sig += bearing_amp * std * np.sin(2 * np.pi * 8.5 * t).astype(np.float32)
            # Occasional spike for sensor anomaly state
            if self._state == 3 and i == 7:
                spike_pos = self.rng.integers(0, window_size)
                sig[spike_pos] += 3.0 * std
            window[:, i] = sig

        return window

    def get_current_readings(self) -> Dict[str, float]:
        """Get scalar current readings (mean of last window)."""
        w = self.generate_window(50)
        return {
            name: float(w[:, i].mean())
            for i, name in enumerate(SENSOR_NAMES)
        }

    def simulate_degradation_trajectory(
            self, n_steps: int = 200,
            fault_onset: int = 80,
            fault_type: str = "pump_leakage"
    ) -> np.ndarray:
        """
        Simulate a full degradation trajectory for evaluation / demo.
        Returns array (n_steps, 8) of mean sensor values over time.
        """
        trajectory = []
        self._t = 0.0
        fault_map = {
            "pump_leakage":   [0, 0, 0, 0, 1, 1, 2, 2, 4],
            "valve_failure":  [0, 0, 1, 1, 2, 2, 4],
            "bearing_wear":   [0, 0, 0, 1, 1, 2, 2, 3, 4],
        }
        states = fault_map.get(fault_type, [0]*fault_onset + [1, 1, 2, 2, 4])

        for step in range(n_steps):
            # Progress through fault states
            progress = max(0, step - fault_onset) / max(1, n_steps - fault_onset)
            s_idx    = min(int(progress * len(states)), len(states) - 1)
            if step >= fault_onset:
                self.set_state(states[s_idx])
            else:
                self.set_state(0)

            w = self.generate_window(100)
            trajectory.append(w.mean(axis=0))

        return np.array(trajectory)   # (n_steps, 8)
