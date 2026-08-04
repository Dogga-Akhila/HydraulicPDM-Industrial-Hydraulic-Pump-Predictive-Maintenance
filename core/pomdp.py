"""
5-State Risk-Sensitive POMDP for Hydraulic Pump Maintenance.
Implements PBVI-style solver with CVaR-sensitive policy selection.
States:  S0=Healthy, S1=EarlyDeg, S2=ProgressiveDeg, S3=SensorAnomaly, S4=Critical
Actions: 0=Continue, 1=ScheduleMaint, 2=Emergency, 3=InspectSensor, 4=HumanReview
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
import joblib


STATE_NAMES  = ["Healthy", "Early Degradation", "Progressive Degradation",
                "Sensor Anomaly", "Critical"]
ACTION_NAMES = ["Continue", "Schedule Maintenance", "Emergency Shutdown",
                "Inspect Sensor", "Human Review"]
STATE_COLORS = ["#00e676", "#38bdf8", "#f0a500", "#a78bfa", "#ff4f6d"]


class HydraulicPOMDP:
    """
    5-State POMDP for hydraulic pump maintenance decision-making.
    Transition dynamics specified from Weibull reliability parameters.
    Reward function explicitly parameterised from industrial cost literature.
    """
    def __init__(self, config: dict):
        self.n_states  = 5
        self.n_actions = 5
        self.discount  = config["pomdp"]["discount"]
        self.cvar_beta = config["pomdp"]["cvar_beta"]

        # Transition matrix T[a, s, s'] = P(s'|s,a)
        self._build_transitions(config)

        # Cost matrix R[s, a]
        self._build_costs(config)

        # Observation model O[s, o] = P(obs_severity|true_state)
        self._build_observation_model()

        # Policy (alpha vectors from PBVI)
        self.alpha_vectors: Optional[np.ndarray] = None
        self.policy_actions: Optional[np.ndarray] = None

    def _build_transitions(self, config):
        base_T = np.array(config["pomdp"]["transition"], dtype=np.float32)
        # Row normalise
        base_T = base_T / base_T.sum(axis=1, keepdims=True)
        self.T = np.zeros((self.n_actions, self.n_states, self.n_states), np.float32)

        # Action 0: Continue — use base transition
        self.T[0] = base_T

        # Action 1: Schedule maintenance — restore to S0 from S1/S2
        T1 = base_T.copy()
        T1[1] = [0.85, 0.10, 0.03, 0.01, 0.01]  # S1 → mostly restored
        T1[2] = [0.80, 0.12, 0.05, 0.02, 0.01]  # S2 → mostly restored
        T1[4] = [0.70, 0.15, 0.10, 0.03, 0.02]  # S4 → partially restored
        self.T[1] = T1 / T1.sum(axis=1, keepdims=True)

        # Action 2: Emergency shutdown — safe reset
        T2 = np.zeros((self.n_states, self.n_states), np.float32)
        T2[:, 0] = 1.0  # always restores to Healthy
        self.T[2] = T2

        # Action 3: Inspect sensor — sensor anomaly cleared
        T3 = base_T.copy()
        T3[3] = [0.70, 0.10, 0.05, 0.10, 0.05]  # S3 likely resolved
        self.T[3] = T3 / T3.sum(axis=1, keepdims=True)

        # Action 4: Human review — same as continue (no physical action)
        self.T[4] = base_T.copy()

    def _build_costs(self, config):
        c = config["pomdp"]["costs"]
        self.R = np.array([
            c["continue"],
            c["schedule"],
            c["emergency"],
            c["inspect_sensor"],
            c["human_review"],
        ], dtype=np.float32).T  # R[s, a]

    def _build_observation_model(self):
        """
        O[s, sev] = P(RAPS severity observation | true state s)
        RAPS outputs severity 0-3; we map these to state likelihoods.
        """
        # Columns: severity 0, 1, 2, 3
        self.O = np.array([
            [0.90, 0.08, 0.01, 0.01],   # S0 Healthy: mostly severity 0
            [0.20, 0.60, 0.18, 0.02],   # S1 EarlyDeg: mostly severity 1
            [0.03, 0.17, 0.65, 0.15],   # S2 ProgressiveDeg: mostly severity 2
            [0.50, 0.30, 0.15, 0.05],   # S3 SensorAnomaly: mixed (sensor issue)
            [0.01, 0.05, 0.24, 0.70],   # S4 Critical: mostly severity 3
        ], dtype=np.float32)

    def belief_update(self, belief: np.ndarray, action: int,
                      observation_severity: int) -> np.ndarray:
        """
        Bayes belief update:
        b'(s') proportional to P(o|s') * sum_s P(s'|s,a) * b(s)
        """
        # Predict
        b_pred = self.T[action].T @ belief      # (n_states,)
        # Update with observation
        b_new  = self.O[:, observation_severity] * b_pred
        total  = b_new.sum()
        if total < 1e-10:
            return belief.copy()               # degenerate — keep prior
        return (b_new / total).astype(np.float32)

    def belief_update_from_set(self, belief: np.ndarray, action: int,
                               pred_set: List[int]) -> np.ndarray:
        """
        Update belief from a RAPS prediction SET (multiple possible severities).
        Observation likelihood = average over set members.
        """
        if not pred_set:
            return belief.copy()
        obs_lk = np.mean(self.O[:, pred_set], axis=1)   # (n_states,)
        b_pred = self.T[action].T @ belief
        b_new  = obs_lk * b_pred
        total  = b_new.sum()
        if total < 1e-10:
            return belief.copy()
        return (b_new / total).astype(np.float32)

    # ── PBVI SOLVER ─────────────────────────────────────────────────────────
    def solve(self, n_iter: int = 300, n_belief_points: int = 200,
              verbose: bool = False) -> None:
        """
        Point-Based Value Iteration (PBVI) to compute optimal policy.
        Produces alpha-vector set that covers the reachable belief space.
        """
        S = self.n_states
        A = self.n_actions

        # Initialise alpha vectors (one per action, floor values)
        alphas = []
        for a in range(A):
            min_cost = self.R[:, a].min()
            alphas.append(np.full(S, min_cost / (1 - self.discount), dtype=np.float32))
        alphas = np.array(alphas)   # (A, S)
        alpha_actions = np.arange(A, dtype=np.int32)

        # Sample belief points
        beliefs = self._sample_beliefs(n_belief_points)

        for it in range(n_iter):
            new_alphas = []
            new_actions = []
            for b in beliefs:
                # For each action, compute alpha-vector backup
                action_values = []
                for a in range(A):
                    # Immediate cost
                    imm = self.R[:, a]
                    # Discounted future: sum over next states
                    future = np.zeros(S, dtype=np.float32)
                    for o in range(4):  # severity observations 0-3
                        # Probability of each next state given (s,a,o)
                        b_next = self.belief_update(b, a, o)
                        # Best alpha for this next belief
                        vals   = alphas @ b_next                 # (A,)
                        # This is a cost-minimising POMDP: select the lowest
                        # downstream alpha value, not the highest one.
                        best_a = np.argmin(vals)
                        future += self.O[:, o] * self.T[a] @ alphas[best_a]
                    alpha_a = imm + self.discount * future
                    action_values.append(alpha_a)
                # Pick best action for this belief point
                vals    = np.array([av @ b for av in action_values])
                best    = np.argmin(vals)  # minimise cost
                new_alphas.append(action_values[best])
                new_actions.append(best)

            if new_alphas:
                # Preserve the selected vector for every sampled belief.
                # The former [:A] slice discarded almost the entire belief
                # space on every iteration.
                alphas = np.asarray(new_alphas, dtype=np.float32)
                alpha_actions = np.asarray(new_actions, dtype=np.int32)

            if verbose and it % 50 == 0:
                print(f"  PBVI iter {it}/{n_iter}")

        self.alpha_vectors = alphas
        self.policy_actions = alpha_actions

    def _sample_beliefs(self, n: int) -> np.ndarray:
        """Sample n belief points covering the simplex."""
        beliefs = []
        # Corner points
        for s in range(self.n_states):
            b = np.zeros(self.n_states, dtype=np.float32)
            b[s] = 1.0
            beliefs.append(b)
        # Random interior points
        rng = np.random.default_rng(42)
        while len(beliefs) < n:
            b = rng.exponential(1.0, self.n_states).astype(np.float32)
            b /= b.sum()
            beliefs.append(b)
        return np.array(beliefs[:n])

    def _precompute_policy(self):
        """Compatibility helper for policies that lack action metadata."""
        if self.alpha_vectors is None:
            raise RuntimeError("Cannot create a policy before solving the POMDP")
        self.policy_actions = np.zeros(len(self.alpha_vectors), dtype=np.int32)

    def get_action(self, belief: np.ndarray) -> Tuple[int, float, np.ndarray]:
        """
        Get optimal action for a belief state.
        Returns: (action_idx, expected_cost, all_action_costs)
        """
        alpha_vectors = self.alpha_vectors
        policy_actions = self.policy_actions
        if alpha_vectors is None or policy_actions is None:
            return self._heuristic_action(belief)

        # CVaR-aware: if high uncertainty (flat belief), prefer conservative action
        entropy = -float(np.asarray(belief * np.log(belief + 1e-8), dtype=np.float64).sum())
        max_entropy = float(np.log(self.n_states))
        uncertainty = entropy / (max_entropy + 1e-8)

        # If very uncertain → Human Review
        if uncertainty > 0.85:
            action_costs = self.R.T @ belief
            return 4, float(action_costs[4]), action_costs

        # PBVI policy
        vals  = alpha_vectors @ belief     # (n_alphas,)
        best  = int(np.argmin(vals))
        action = int(policy_actions[best])

        # Expected cost per action
        action_costs = self.R.T @ belief        # (n_actions,)
        return action, float(action_costs[action]), action_costs

    def _heuristic_action(self, belief: np.ndarray) -> Tuple[int, float, np.ndarray]:
        """Fallback heuristic when PBVI not run."""
        action_costs = self.R.T @ belief
        p_critical  = belief[4]
        p_prog      = belief[2]
        p_sensor    = belief[3]
        if p_critical > 0.4:
            action = 2  # Emergency
        elif p_prog > 0.5:
            action = 1  # Schedule
        elif p_sensor > 0.5:
            action = 3  # Inspect sensor
        elif belief.max() < 0.4:
            action = 4  # Human review
        else:
            action = 0  # Continue
        return action, float(action_costs[action]), action_costs

    def get_30day_expected_cost(self, belief: np.ndarray, action: int,
                                hours_per_day: int = 24) -> float:
        """Estimate expected cost over 30 days given current belief and action."""
        cost = 0.0
        b    = belief.copy()
        for _ in range(30 * hours_per_day):
            cost += float(self.R[:, action] @ b)
            b     = self.T[action].T @ b
        return cost

    def save(self, path: str):
        joblib.dump({
            "alpha_vectors":  self.alpha_vectors,
            "policy_actions": self.policy_actions,
        }, path)

    def load_policy(self, path: str):
        d = joblib.load(path)
        self.alpha_vectors  = d["alpha_vectors"]
        self.policy_actions = d["policy_actions"]
