#!/usr/bin/env python3
"""
policies.py – Policy helpers and MDP design for CSCN8020 Assignment 1.

Classes
-------
PickAndPlaceMDP   : Formal MDP description for Problem 1.
"""
import json


class PickAndPlaceMDP:
    """
    Formal MDP definition for a pick-and-place robot arm (Problem 1).

    Stores the structured description of states, actions, and reward function.
    This class does not simulate the environment; it serves as a design
    document that captures the RL problem formulation.

    Reference
    ---------
    Sutton & Barto (2018), Chapter 3 – Finite Markov Decision Processes.
    """

    NUM_JOINTS = 6   # 6-DOF robot arm

    def __init__(self):
        self.description = "Pick-and-Place Robot Arm"
        self.gamma       = 0.99   # near-1 for long-horizon manipulation tasks

        # ── State space (continuous → discretised or function-approximated) ──
        self.state_components = [
            "joint_angles     : θᵢ ∈ ℝ  for i = 1…n  (rad)",
            "joint_velocities : θ̇ᵢ ∈ ℝ  for i = 1…n  (rad/s)",
            "end_effector_xyz : (x, y, z) ∈ ℝ³  (m)",
            "gripper_state    : {0 = open, 1 = closed}",
            "object_held      : {0, 1}",
            "target_xyz       : fixed goal position  (x, y, z)  (m)",
        ]

        # ── Action space ──────────────────────────────────────────────────────
        self.action_components = (
            [f"torque_joint_{i}" for i in range(1, self.NUM_JOINTS + 1)]
            + ["gripper_cmd : {0=open, 1=close}"]
        )

        # ── Reward function ───────────────────────────────────────────────────
        self.reward_rules = {
            "task_complete   (object at goal)":  +100,
            "object_grasped  (sub-goal)":         +10,
            "time_step_penalty":                  -0.1,
            "velocity_smoothness (per step)":     "−5 × ‖θ̇‖",
            "joint_limit_violation":              -20,
            "object_dropped":                     -50,
        }

    def describe(self) -> str:
        lines = [
            "=" * 55,
            f"MDP: {self.description}",
            "=" * 55,
            "\nSTATES (components):",
        ]
        for s in self.state_components:
            lines.append(f"  • {s}")
        lines.append("\nACTIONS (components):")
        for a in self.action_components:
            lines.append(f"  • {a}")
        lines.append("\nREWARDS:")
        for cond, r in self.reward_rules.items():
            lines.append(f"  • {cond}: {r}")
        lines.append(f"\nDiscount Factor γ = {self.gamma}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "description":       self.description,
            "gamma":             self.gamma,
            "state_components":  self.state_components,
            "action_components": self.action_components,
            "reward_rules":      self.reward_rules,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return json.dumps(self.to_dict(), indent=2, default=str)
