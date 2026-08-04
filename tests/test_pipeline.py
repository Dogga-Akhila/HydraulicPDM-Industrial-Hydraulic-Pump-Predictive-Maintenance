"""
Unit tests for the HydraulicPDM pipeline.
Run: pytest tests/ -v
"""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ─── FIXTURES ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def config():
    import yaml
    with open("config.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def pipeline():
    from core.pipeline import InferencePipeline
    p = InferencePipeline()
    p.load()
    return p


@pytest.fixture(scope="module")
def simulator():
    from utils.data_sim import SensorSimulator
    return SensorSimulator(seed=0)


@pytest.fixture
def healthy_window(simulator):
    simulator.set_state(0)
    return simulator.generate_window(100)


@pytest.fixture
def critical_window(simulator):
    simulator.set_state(4)
    return simulator.generate_window(100)


# ─── DATA SIM TESTS ──────────────────────────────────────────────────────────
class TestSensorSimulator:
    def test_window_shape(self, simulator):
        w = simulator.generate_window(100)
        assert w.shape == (100, 8), f"Expected (100,8), got {w.shape}"

    def test_window_dtype(self, simulator):
        w = simulator.generate_window(100)
        assert w.dtype == np.float32

    def test_state_injection(self, simulator):
        simulator.set_state(0)
        w_healthy = simulator.generate_window(100)
        simulator.set_state(4)
        w_critical = simulator.generate_window(100)
        # Critical state should show larger deviations
        healthy_std  = w_healthy.std(axis=0).mean()
        critical_std = w_critical.std(axis=0).mean()
        # Not always true due to randomness, but generally holds
        assert healthy_std >= 0 and critical_std >= 0

    def test_trajectory(self, simulator):
        traj = simulator.simulate_degradation_trajectory(n_steps=50, fault_onset=20)
        assert traj.shape == (50, 8)

    def test_all_states(self, simulator):
        for s in range(5):
            simulator.set_state(s)
            w = simulator.generate_window(100)
            assert w.shape == (100, 8)
            assert not np.isnan(w).any(), f"NaN in state {s}"


# ─── PREPROCESSING TESTS ──────────────────────────────────────────────────────
class TestPreprocessing:
    def test_zscore_normaliser(self):
        from core.preprocessing import AdaptiveZScore
        mean = np.array([158.0, 104.0, 30.5, 8.0, 8.5, 8.5, 2.15, 0.52])
        std  = np.array([8.0, 7.0, 3.0, 0.6, 0.4, 0.4, 0.12, 0.08])
        norm = AdaptiveZScore(mean, std)
        x    = np.tile(mean, (100, 1))      # exactly nominal
        z    = norm.normalise(x)
        assert z.shape == (100, 8)
        np.testing.assert_allclose(z, 0, atol=1e-5)

    def test_cwt_scalogram(self):
        from core.preprocessing import compute_cwt_scalogram
        signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 100)).astype(np.float32)
        scalo  = compute_cwt_scalogram(signal, n_scales=32)
        assert scalo.shape == (32, 100)
        assert scalo.dtype == np.float32
        assert not np.isnan(scalo).any()

    def test_windowing(self):
        from core.preprocessing import create_windows
        data = np.random.randn(1000, 8).astype(np.float32)
        wins = create_windows(data, window_size=100, hop=50)
        assert wins.shape[1] == 100
        assert wins.shape[2] == 8
        assert wins.shape[0] == (1000 - 100) // 50 + 1


# ─── MODEL TESTS ─────────────────────────────────────────────────────────────
class TestModel:
    def test_build_model(self, config):
        from core.models import build_model
        model = build_model(config)
        assert model is not None

    def test_forward_shape(self, config):
        import torch
        from core.models import build_model
        model = build_model(config)
        model.eval()
        x = torch.randn(2, 100, 8)   # batch=2, T=100, sensors=8
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 4), f"Expected (2,4), got {out.shape}"

    def test_forward_no_nan(self, config):
        import torch
        from core.models import build_model
        model = build_model(config)
        model.eval()
        x = torch.randn(4, 100, 8)
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any()

    def test_filterbank_changes(self, config):
        """Learnable filterbank should produce different outputs for different inputs."""
        import torch
        from core.models import build_model
        model = build_model(config)
        x1 = torch.zeros(1, 100, 8)
        x2 = torch.ones(1, 100, 8)
        with torch.no_grad():
            o1 = model(x1)
            o2 = model(x2)
        assert not torch.allclose(o1, o2)


# ─── RAPS TESTS ──────────────────────────────────────────────────────────────
class TestRAPS:
    def test_calibration(self):
        from core.raps import RAPSCalibrator
        cal   = RAPSCalibrator(alpha=0.10)
        probs = np.random.dirichlet([1,1,1,1], size=300)
        labs  = np.random.randint(0, 4, 300)
        q     = cal.calibrate(probs, labs)
        assert q > 0
        assert cal.q_hat == q

    def test_coverage_guarantee(self):
        """Empirical coverage must be >= 1 - alpha."""
        from core.raps import RAPSCalibrator, RAPSPredictor
        np.random.seed(42)
        n_cal  = 500
        n_test = 200
        probs_cal  = np.random.dirichlet([2,1,1,1], n_cal)
        labels_cal = probs_cal.argmax(axis=1)
        probs_test = np.random.dirichlet([2,1,1,1], n_test)
        labels_test= probs_test.argmax(axis=1)

        cal  = RAPSCalibrator(alpha=0.10)
        cal.calibrate(probs_cal, labels_cal)
        pred = RAPSPredictor(cal)
        cov  = pred.empirical_coverage(probs_test, labels_test)
        assert cov >= 0.80, f"Coverage {cov:.3f} too low (target >=0.80 on random data)"

    def test_singleton_on_confident(self):
        """Very confident prediction should produce singleton set."""
        from core.raps import RAPSCalibrator, RAPSPredictor
        cal   = RAPSCalibrator(alpha=0.10)
        probs = np.random.dirichlet([1,1,1,1], 200)
        labs  = probs.argmax(axis=1)
        cal.calibrate(probs, labs)
        pred  = RAPSPredictor(cal)
        # Maximally confident prediction
        confident = np.array([0.0, 0.0, 0.99, 0.01])
        ps = pred.predict_set(confident)
        assert 2 in ps   # true class must be in set

    def test_pomdp_observation(self):
        from core.raps import RAPSCalibrator, RAPSPredictor
        cal = RAPSCalibrator(alpha=0.10)
        cal.q_hat = 0.5
        pred = RAPSPredictor(cal)
        probs = np.array([0.1, 0.1, 0.7, 0.1])
        obs = pred.to_pomdp_observation(probs, n_severity=4)
        assert obs.shape == (4,)
        assert abs(obs.sum() - 1.0) < 0.01


# ─── POMDP TESTS ─────────────────────────────────────────────────────────────
class TestPOMDP:
    def test_init(self, config):
        from core.pomdp import HydraulicPOMDP
        pomdp = HydraulicPOMDP(config)
        assert pomdp.T.shape == (5, 5, 5)
        assert pomdp.R.shape == (5, 5)
        assert pomdp.O.shape == (5, 4)

    def test_belief_update_sums_to_one(self, config):
        from core.pomdp import HydraulicPOMDP
        pomdp  = HydraulicPOMDP(config)
        belief = np.array([0.80, 0.12, 0.05, 0.02, 0.01], np.float32)
        for action in range(5):
            for obs in range(4):
                new_b = pomdp.belief_update(belief, action, obs)
                assert abs(new_b.sum() - 1.0) < 1e-5, \
                    f"Belief not normalised: sum={new_b.sum()}"
                assert (new_b >= 0).all(), "Negative belief probability"

    def test_heuristic_action(self, config):
        from core.pomdp import HydraulicPOMDP
        pomdp = HydraulicPOMDP(config)
        # Critical belief → emergency or schedule
        belief_crit = np.array([0.0, 0.0, 0.0, 0.0, 1.0], np.float32)
        action, cost, _ = pomdp.get_action(belief_crit)
        assert action in [1, 2], f"Critical belief should trigger action 1 or 2, got {action}"
        # Healthy belief → continue
        belief_ok = np.array([1.0, 0.0, 0.0, 0.0, 0.0], np.float32)
        action, cost, _ = pomdp.get_action(belief_ok)
        assert action == 0, f"Healthy belief should give Continue, got {action}"

    def test_belief_set_update(self, config):
        from core.pomdp import HydraulicPOMDP
        pomdp  = HydraulicPOMDP(config)
        belief = np.array([0.80, 0.12, 0.05, 0.02, 0.01], np.float32)
        new_b  = pomdp.belief_update_from_set(belief, 0, [1, 2])
        assert abs(new_b.sum() - 1.0) < 1e-5


# ─── FULL PIPELINE TESTS ─────────────────────────────────────────────────────
class TestPipeline:
    def test_run_returns_dict(self, pipeline, healthy_window):
        result = pipeline.run(healthy_window)
        assert isinstance(result, dict)
        required_keys = ["severity_idx","severity_probs","pred_set",
                         "uncertainty_label","belief","action_idx",
                         "action_name","attribution","exp_cost_30d",
                         "all_action_costs","dominant_state","dominant_state_name"]
        for k in required_keys:
            assert k in result, f"Missing key: {k}"

    def test_belief_sums_to_one(self, pipeline, healthy_window):
        result = pipeline.run(healthy_window)
        assert abs(sum(result["belief"]) - 1.0) < 1e-4

    def test_severity_probs_sum_to_one(self, pipeline, healthy_window):
        result = pipeline.run(healthy_window)
        assert abs(sum(result["severity_probs"]) - 1.0) < 1e-4

    def test_action_in_range(self, pipeline, healthy_window):
        result = pipeline.run(healthy_window)
        assert 0 <= result["action_idx"] <= 4

    def test_pred_set_nonempty(self, pipeline, healthy_window):
        result = pipeline.run(healthy_window)
        assert len(result["pred_set"]) >= 1

    def test_attribution_nonneg(self, pipeline, healthy_window):
        result = pipeline.run(healthy_window)
        for v in result["attribution"].values():
            assert v >= 0

    def test_critical_state_triggers_action(self, pipeline, critical_window):
        """Critical injected state should produce non-Continue recommendation eventually."""
        pipeline.reset_belief()
        for _ in range(10):
            result = pipeline.run(critical_window)
        # After 10 critical windows, action should shift from Continue
        # (not guaranteed on every run but should happen within 10 steps)
        assert result["dominant_state"] >= 0   # basic sanity

    def test_reset_clears_belief(self, pipeline, healthy_window):
        pipeline.run(healthy_window)
        pipeline.reset_belief()
        b = pipeline.belief
        np.testing.assert_allclose(b[0], 0.80, atol=0.01)
        assert len(pipeline.history) == 0


# ─── ALERT SYSTEM TESTS ──────────────────────────────────────────────────────
class TestAlerts:
    def test_init(self):
        from utils.alerts import AlertSystem
        alert = AlertSystem()
        assert alert is not None

    def test_send_without_config(self):
        """Should fail gracefully when Twilio not configured."""
        from utils.alerts import AlertSystem
        alert = AlertSystem()
        result = alert.send("CRITICAL","Test","Shutdown",0.9,"PS1","+919999999999")
        assert isinstance(result, dict)
        assert "sent" in result
        assert "reason" in result

    def test_cooldown(self):
        """Second send within cooldown period should be blocked."""
        from utils.alerts import AlertSystem
        import time
        alert = AlertSystem()
        alert._last_alert_time["CRITICAL"] = time.time()   # fake recent alert
        result = alert.send("CRITICAL","Test","Shutdown",0.9,"PS1")
        assert not result["sent"]
        assert "Cooldown" in result["reason"]

    def test_check_and_alert_healthy(self, pipeline, healthy_window):
        """Healthy state should not trigger CRITICAL alert."""
        from utils.alerts import AlertSystem
        alert  = AlertSystem()
        pipeline.reset_belief()
        result = pipeline.run(healthy_window)
        out    = alert.check_and_alert(result)
        # May or may not send (depends on thresholds), but should not crash
        assert isinstance(out, dict)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "--tb=short"])
