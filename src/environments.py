#!/usr/bin/env python3
"""
environments.py – GridWorld environments for CSCN8020 Assignment 1.

Classes
-------
GridWorld2x2       : 2x2 gridworld for Problem 2.
GridWorld5x5       : 5x5 gridworld with updated reward function for Problems 3 & 4.
GridWorldGymEnv    : Gym-compatible wrapper around GridWorld5x5.
"""
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Problem 2 – 2×2 Gridworld
# ──────────────────────────────────────────────────────────────────────────────
class GridWorld2x2:
    """
    2×2 Gridworld environment (Problem 2).

    Layout (row, col):
        s1 = (0,0)   s2 = (0,1)
        s3 = (1,0)   s4 = (1,1)

    Reward convention: R(s') received when entering state s'.
    Actions: 0=up, 1=down, 2=left, 3=right.
    Transitions: deterministic; if action hits a wall, s' = s.
    """
    ACTIONS     = {0: "up", 1: "down", 2: "left", 3: "right"}
    NUM_ACTIONS = 4

    # Deterministic transition table  {state: {action: next_state}}
    # States: s1=0, s2=1, s3=2, s4=3
    _TRANSITIONS = {
        0: {0: 0, 1: 2, 2: 0, 3: 1},   # s1
        1: {0: 1, 1: 3, 2: 0, 3: 1},   # s2
        2: {0: 0, 1: 2, 2: 2, 3: 3},   # s3
        3: {0: 1, 1: 3, 2: 2, 3: 3},   # s4
    }
    # Reward received when entering each state
    REWARDS = {0: 5, 1: 10, 2: 1, 3: 2}

    def __init__(self, gamma: float = 1.0):
        self.gamma      = gamma
        self.num_states = 4
        self.state_names = {0: "s1", 1: "s2", 2: "s3", 3: "s4"}

    def step(self, state: int, action: int):
        """Returns (next_state, reward)."""
        next_state = self._TRANSITIONS[state][action]
        reward     = self.REWARDS[next_state]
        return next_state, reward


# ──────────────────────────────────────────────────────────────────────────────
# Problems 3 & 4 – 5×5 Gridworld
# ──────────────────────────────────────────────────────────────────────────────
class GridWorld5x5:
    """
    5×5 GridWorld environment (Problems 3 & 4).

    Updated reward function (Assignment 1, Task 1):
      +10  terminal goal state  s_4,4
      -5   grey states          {s_2,2 , s_3,0 , s_0,4}
      -1   all other non-terminal states

    Actions: 0=right, 1=left, 2=down, 3=up.
    Transitions: deterministic; invalid action → stay in place.

    Reference
    ---------
    Sutton & Barto (2018), Chapter 4 – Dynamic Programming.
    """
    ENV_SIZE    = 5
    TERMINAL    = (4, 4)
    GREY_STATES = {(2, 2), (3, 0), (0, 4)}

    # (Δrow, Δcol) for each action index
    ACTIONS      = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    ACTION_DESC  = ["Right", "Left", "Down", "Up"]
    ACTION_ARROW = ["→", "←", "↓", "↑"]
    NUM_ACTIONS  = 4

    def __init__(self):
        # ── Updated reward matrix (Task 1) ───────────────────────────────────
        self.reward = np.full((self.ENV_SIZE, self.ENV_SIZE), -1.0)
        for gs in self.GREY_STATES:
            self.reward[gs] = -5.0
        self.reward[self.TERMINAL] = 10.0

    # ── Core interaction methods ──────────────────────────────────────────────
    def step(self, action_idx: int, i: int, j: int):
        """
        Returns (next_i, next_j, reward, done).
        If the action leads out of bounds, the agent stays in place.
        """
        di, dj = self.ACTIONS[action_idx]
        ni, nj = i + di, j + dj
        if not self.is_valid(ni, nj):
            ni, nj = i, j          # bounce back
        done   = self.is_terminal(ni, nj)
        reward = self.reward[ni, nj]
        return ni, nj, reward, done

    def is_valid(self, i: int, j: int) -> bool:
        return 0 <= i < self.ENV_SIZE and 0 <= j < self.ENV_SIZE

    def is_terminal(self, i: int, j: int) -> bool:
        return (i, j) == self.TERMINAL

    def is_grey(self, i: int, j: int) -> bool:
        return (i, j) in self.GREY_STATES

    # ── State encoding helpers ────────────────────────────────────────────────
    def state_id(self, i: int, j: int) -> int:
        """Encode (i, j) as flat integer id ∈ {0, …, 24}."""
        return i * self.ENV_SIZE + j

    def id_to_ij(self, sid: int):
        """Decode flat id back to (i, j)."""
        return divmod(sid, self.ENV_SIZE)


# ──────────────────────────────────────────────────────────────────────────────
# Gym-Compatible Wrapper
# ──────────────────────────────────────────────────────────────────────────────
class GridWorldGymEnv:
    """
    Gym-compatible wrapper around GridWorld5x5.

    Exposes the interface expected by mc_maze_agent.py (course Lecture 4):
        env.observation_space.n
        env.action_space.n
        env.reset()  → (state_id, {})
        env.step(a)  → (next_state_id, reward, done, {}, {})

    State ids: s_{i,j} = i*5 + j  ∈ {0, …, 24}.
    """

    class _Space:
        def __init__(self, n: int):
            self.n = n

    def __init__(self, grid: GridWorld5x5, start=(0, 0), max_steps: int = 500):
        self.grid       = grid
        self.start      = start
        self.max_steps  = max_steps

        n_states = grid.ENV_SIZE ** 2
        self.observation_space = self._Space(n_states)
        self.action_space      = self._Space(grid.NUM_ACTIONS)

        self._i = self._j = 0
        self._steps = 0

    def reset(self):
        self._i, self._j = self.start
        self._steps = 0
        return self.grid.state_id(self._i, self._j), {}

    def step(self, action: int):
        ni, nj, reward, done = self.grid.step(action, self._i, self._j)
        self._i, self._j = ni, nj
        self._steps += 1
        if self._steps >= self.max_steps:
            done = True
        state_id = self.grid.state_id(ni, nj)
        return state_id, reward, done, {}, {}
