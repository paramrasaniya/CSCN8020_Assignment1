#!/usr/bin/env python3
"""
agents.py – RL agents for CSCN8020 Assignment 1.

Classes
-------
ValueIterationAgent2x2          : Value iteration for the 2x2 gridworld.
ValueIterationAgent5x5          : Synchronous (copy-based) VI for 5x5 gridworld.
InPlaceValueIterationAgent5x5   : In-place VI for 5x5 gridworld (Problem 3, Task 2).
MonteCarloAgent                 : Off-policy MC with importance sampling (Problem 4).

All agents map directly to algorithms in:
    Sutton, R. S., & Barto, A. G. (2018).
    Reinforcement Learning: An Introduction, 2nd ed. MIT Press.
"""
import numpy as np
import time

from src.environments import GridWorld2x2, GridWorld5x5, GridWorldGymEnv


# ──────────────────────────────────────────────────────────────────────────────
# Problem 2 – Value Iteration Agent (2×2)
# ──────────────────────────────────────────────────────────────────────────────
class ValueIterationAgent2x2:
    """
    Value Iteration agent for the 2×2 Gridworld.

    Pseudocode (Sutton & Barto §4.4, p. 83):
        Initialise V(s) = 0 ∀ s
        Loop:
            Δ ← 0
            For each s ∈ S:
                v ← V(s)
                V(s) ← max_a Σ p(s'|s,a) [r + γ V(s')]
                Δ ← max(Δ, |v − V(s)|)
        Until Δ < θ
    """

    def __init__(self, env: GridWorld2x2):
        self.env = env
        self.V   = np.zeros(env.num_states)
        self.pi  = np.zeros(env.num_states, dtype=int)

    def one_sweep(self) -> np.ndarray:
        """One synchronous (copy-based) Bellman sweep; returns new V."""
        new_V = np.zeros(self.env.num_states)
        for s in range(self.env.num_states):
            values = []
            for a in range(self.env.NUM_ACTIONS):
                sp, r = self.env.step(s, a)
                values.append(r + self.env.gamma * self.V[sp])
            new_V[s] = max(values)
        return new_V

    def greedy_policy(self) -> np.ndarray:
        """Extract greedy policy from current V."""
        for s in range(self.env.num_states):
            values = [self.env.step(s, a)[1] + self.env.gamma * self.V[self.env.step(s, a)[0]]
                      for a in range(self.env.NUM_ACTIONS)]
            self.pi[s] = int(np.argmax(values))
        return self.pi

    def run(self, num_iterations: int = 2):
        """Run exactly num_iterations sweeps; returns value-function history."""
        history = [self.V.copy()]
        for _ in range(num_iterations):
            self.V = self.one_sweep()
            history.append(self.V.copy())
        self.greedy_policy()
        return history


# ──────────────────────────────────────────────────────────────────────────────
# Problem 3 – Value Iteration Agent (5×5)
# ──────────────────────────────────────────────────────────────────────────────
class ValueIterationAgent5x5:
    """
    Synchronous Value Iteration for the 5×5 GridWorld.

    A full copy of V is made at the start of each sweep, and the
    Bellman optimality update V(s) ← max_a [r + γ V(s')] is applied
    to all non-terminal states before the copy is committed.

    Pseudocode: Sutton & Barto §4.4, p. 83.
    """

    def __init__(self, env: GridWorld5x5, gamma: float = 1.0, theta: float = 0.01):
        self.env     = env
        self.gamma   = gamma
        self.theta   = theta
        n            = env.ENV_SIZE
        self.V       = np.zeros((n, n))
        self.pi      = np.zeros((n, n), dtype=int)
        self.pi_str  = []
        self.elapsed = 0.0

    def _bellman_max(self, i: int, j: int):
        """max_a [r + γ V(s')] — returns (best_value, best_action, arrow_str)."""
        best_val    = float("-inf")
        best_action = 0
        best_arrow  = ""
        for a in range(self.env.NUM_ACTIONS):
            ni, nj, r, _ = self.env.step(a, i, j)
            val = r + self.gamma * self.V[ni, nj]
            if val > best_val:
                best_val    = val
                best_action = a
                best_arrow  = self.env.ACTION_ARROW[a]
            elif np.isclose(val, best_val):
                best_arrow += "|" + self.env.ACTION_ARROW[a]
        return best_val, best_action, best_arrow

    def run(self, max_iters: int = 1000) -> int:
        """Run until convergence or max_iters; returns iteration count."""
        n     = self.env.ENV_SIZE
        start = time.perf_counter()
        for it in range(1, max_iters + 1):
            new_V = self.V.copy()           # ← synchronous: copy first
            delta = 0.0
            for i in range(n):
                for j in range(n):
                    if self.env.is_terminal(i, j):
                        continue
                    v, _, _  = self._bellman_max(i, j)
                    delta    = max(delta, abs(v - self.V[i, j]))
                    new_V[i, j] = v
            self.V = new_V
            if delta < self.theta:
                self.elapsed = time.perf_counter() - start
                return it
        self.elapsed = time.perf_counter() - start
        return max_iters

    def update_greedy_policy(self):
        """Extract π* from V*."""
        n = self.env.ENV_SIZE
        self.pi_str = []
        for i in range(n):
            row = []
            for j in range(n):
                if self.env.is_terminal(i, j):
                    row.append("★")
                    continue
                _, a, arrow      = self._bellman_max(i, j)
                self.pi[i, j]    = a
                row.append(arrow)
            self.pi_str.append(row)


# ──────────────────────────────────────────────────────────────────────────────
# Problem 3 (Task 2) – In-Place Value Iteration
# ──────────────────────────────────────────────────────────────────────────────
class InPlaceValueIterationAgent5x5(ValueIterationAgent5x5):
    """
    In-Place Value Iteration for the 5×5 GridWorld.

    Identical to ValueIterationAgent5x5 except that state values are
    updated *in place* — later states in the same sweep see the freshly
    updated values of earlier states.  This typically converges in fewer
    iterations because information propagates within a single sweep.

    Pseudocode change (Sutton & Barto remark after §4.4):
        Remove the new_V copy; write V(s) ← max_a[...] directly.
    """

    def run(self, max_iters: int = 1000) -> int:
        n     = self.env.ENV_SIZE
        start = time.perf_counter()
        for it in range(1, max_iters + 1):
            delta = 0.0
            for i in range(n):
                for j in range(n):
                    if self.env.is_terminal(i, j):
                        continue
                    v_old         = self.V[i, j]
                    v_new, _, _   = self._bellman_max(i, j)
                    self.V[i, j]  = v_new       # ← in-place update
                    delta         = max(delta, abs(v_new - v_old))
            if delta < self.theta:
                self.elapsed = time.perf_counter() - start
                return it
        self.elapsed = time.perf_counter() - start
        return max_iters


# ──────────────────────────────────────────────────────────────────────────────
# Problem 4 – Off-Policy Monte Carlo Agent
# ──────────────────────────────────────────────────────────────────────────────
class MonteCarloAgent:
    """
    Incremental Off-Policy Monte Carlo Control with Weighted Importance Sampling.

    Adapted from mc_maze_agent.py (course Lecture 4) and mc_frozen_lake.py.
    Maps directly to Sutton & Barto §5.6 Algorithm (p. 111).

    Key data structures:
        Q[s, a]  — action-value function  (num_states × num_actions)
        C[s, a]  — cumulative weight sum   (num_states × num_actions)
        pi[s]    — greedy target policy    (num_states,)
        b[s, :]  — behaviour policy        (num_states × num_actions), uniform random
    """

    def __init__(self, env: GridWorldGymEnv, gamma: float = 0.9):
        ns = env.observation_space.n
        na = env.action_space.n

        self.env   = env
        self.gamma = gamma
        self.Q     = np.zeros((ns, na))
        self.C     = np.zeros((ns, na))

        # Behaviour policy b: uniform random   b(a|s) = 1/|A|  ∀ s
        self.b = np.ones((ns, na)) / na

        # Target policy π: greedy w.r.t. Q (updated incrementally)
        self.target = np.zeros((ns, na))
        self.pi     = np.zeros(ns, dtype=int)
        self._update_all_states()

        self.elapsed = 0.0

    # ── Episode generation ────────────────────────────────────────────────────
    def generate_episode(self):
        """
        Generate one episode following the behaviour policy b.
        Sutton & Barto §5.6, Algorithm step 1.
        """
        states, actions, rewards = [], [], []
        state, _ = self.env.reset()
        done = False
        while not done:
            action = np.random.choice(self.env.action_space.n, p=self.b[state])
            next_state, reward, done, _, _ = self.env.step(action)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            state = next_state
        return states, actions, rewards

    # ── Q and C update ────────────────────────────────────────────────────────
    def update(self, states: list, actions: list, rewards: list):
        """
        Backward update of Q and C using importance sampling.
        Sutton & Barto §5.6, Algorithm steps 2–7.
        """
        G = 0.0   # discounted return
        W = 1.0   # importance sampling ratio

        for t in range(len(states) - 1, -1, -1):
            s, a, r = states[t], actions[t], rewards[t]

            # S&B eq (5.6): G ← γG + R_{t+1}
            G = self.gamma * G + r

            # C(s,a) ← C(s,a) + W
            self.C[s, a] += W

            # Q(s,a) ← Q(s,a) + (W/C(s,a)) [G − Q(s,a)]
            self.Q[s, a] += (W / self.C[s, a]) * (G - self.Q[s, a])

            # π(s) ← argmax_a Q(s,a)
            self._update_state(s)

            # If a ≠ π(s): importance ratio for earlier steps would be 0 → stop
            if a != self.pi[s]:
                break

            # W ← W / b(a|s)
            W /= self.b[s, a]

    # ── Policy helpers ────────────────────────────────────────────────────────
    def _update_state(self, s: int):
        best = int(np.argmax(self.Q[s]))
        self.target[s]       = 0.0
        self.target[s, best] = 1.0
        self.pi[s]           = best

    def _update_all_states(self):
        for s in range(self.env.observation_space.n):
            self._update_state(s)

    # ── Main training loop ────────────────────────────────────────────────────
    def run(self, num_episodes: int = 80_000, log_every: int = 10_000):
        """Run off-policy MC for num_episodes episodes."""
        from src.utils import Logger
        _log = Logger.__new__(Logger)
        _log._log = __import__("logging").getLogger("CSCN8020")

        start = time.perf_counter()
        for ep in range(num_episodes):
            if ep % log_every == 0:
                _log.info(f"  MC episode {ep:6d} / {num_episodes}")
            states, actions, rewards = self.generate_episode()
            self.update(states, actions, rewards)
        self.elapsed = time.perf_counter() - start
        _log.info(f"MC training done in {self.elapsed:.2f}s")
        return self.Q, self.pi

    # ── Result accessors ──────────────────────────────────────────────────────
    def get_value_function(self, env_size: int = 5) -> np.ndarray:
        """Return V(s) = max_a Q(s,a) reshaped to (env_size, env_size)."""
        return np.max(self.Q, axis=1).reshape(env_size, env_size)

    def get_policy_str(self, env, env_size: int = 5) -> list:
        """Return human-readable policy grid."""
        arrows = env.ACTION_ARROW
        rows = []
        for i in range(env_size):
            row = []
            for j in range(env_size):
                sid = i * env_size + j
                row.append("★" if env.is_terminal(i, j) else arrows[self.pi[sid]])
            rows.append(row)
        return rows
