# CSCN8020 Assignment 1 – Reinforcement Learning Programming
 
**Name:** Param Avinashkumar Rasaniya
**Student ID:** 9086095

---

## Summary

This assignment implements four Reinforcement Learning problems in a single Jupyter Notebook:

1. **Problem 1 (10 pts) – Pick-and-Place Robot MDP Design**  
   Formal MDP design (states, actions, rewards) for a robot arm performing a repetitive
   pick-and-place task, including reward shaping to learn fast and smooth movements.

2. **Problem 2 (20 pts) – 2×2 Gridworld Value Iteration**  
   Manual step-by-step calculation of two iterations of Value Iteration, with code
   verification using a clean OOP implementation of the Bellman optimality equation.

3. **Problem 3 (35 pts) – 5×5 Gridworld Value Iteration & In-Place Variation**  
   Implementation of the updated 5×5 GridWorld (with grey state penalties), synchronous
   Value Iteration, and In-Place Value Iteration. Performance comparison with iteration
   counts and wall-clock timing.

4. **Problem 4 (35 pts) – Off-Policy Monte Carlo with Importance Sampling**  
   Off-policy MC control using a uniform random behaviour policy and a greedy target
   policy on the same 5×5 gridworld. Full comparison against Value Iteration results.

All four problems follow the algorithms in:  
> Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.

---

## Repository Structure

```
CSCN8020_Assignment1/
├── README.md
├── requirements.txt
├── .gitignore
├── CSCN8020_Assignment1.ipynb      ← Main notebook (all four problems)
├── src/
│   ├── environments.py             ← GridWorld2x2, GridWorld5x5, GridWorldGymEnv
│   ├── agents.py                   ← ValueIterationAgent, InPlaceVI, MonteCarloAgent
│   ├── policies.py                 ← PickAndPlaceMDP, policy helpers
│   └── utils.py                    ← Logger class
├── images/
│   ├── p2_value_functions.png
│   ├── p3_vi_results.png
│   ├── p4_mc_results.png
│   └── policy_comparison.png
└── logs/
    └── execution.log               ← Generated when notebook is run
```

> **Note:** All classes are embedded directly in the notebook for self-contained execution.
> The `src/` directory mirrors the key classes for reference.

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/paramrasaniya/CSCN8020_Assignment1.git
cd CSCN8020_Assignment1
```

### 2. Create a Virtual Environment (Recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch and Run the Notebook

```bash
jupyter notebook CSCN8020_Assignment1.ipynb
```

Then run all cells from top to bottom: **Kernel → Restart & Run All**.

> **Expected run time:** approximately 2–3 minutes (dominated by 80,000 MC episodes in Problem 4).

---

## Dependencies

See `requirements.txt` for the full list. Key packages:

| Package | Purpose |
|---------|---------|
| `numpy` | Array operations, value functions |
| `gymnasium` | Gym-compatible environment interface |
| `matplotlib` | Visualisations of V* and π* |
| `jupyter` / `notebook` | Notebook execution environment |
| `nbformat` | Notebook format (for reproducibility scripts) |

---

## Assumptions and Known Limitations

- **Problem 2:** No terminal state is defined; with γ = 1 the values grow without bound.
  Only two iterations are computed as required. In a real application, γ < 1 or a
  terminal state should be added for convergence.

- **Problem 3:** γ = 1.0 with the absorbing terminal state at s₄,₄ ensures convergence.
  The convergence threshold is θ = 0.01.

- **Problem 4:** γ = 0.9 as specified. Episodes are capped at 500 steps to prevent
  infinite wandering under the random behaviour policy. With 80,000 episodes the MC
  estimates are stable; fewer episodes may show higher variance.

- **HelloGymMaze:** The assignment references `https://github.com/ProfEspinosaAIML/HelloGymMaze.git`
  as a required library. The MC algorithm structure (`mc_maze_agent.py`) is adapted from
  the course Lecture 4 code. For Problems 3 and 4 we use a custom Gym-compatible wrapper
  around `GridWorld5x5` rather than the maze environment, since the assignment specifies
  the same 5×5 gridworld for both problems.

---

## Log File

A log file is generated automatically at `logs/execution.log` when the notebook is run.
It records:
- Execution start and end timestamps
- Algorithm parameters (γ, θ, number of episodes)
- Convergence progress (iteration counts, δ values)
- Final value functions and policies
- Performance comparison metrics

---

## References

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.  
- Course repository: `https://github.com/CSCN8020/playground`  
- HelloGymMaze: `https://github.com/ProfEspinosaAIML/HelloGymMaze.git`
