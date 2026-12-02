"""Ideal test: does knowing how obstacles move reduce crashes?  python predict.py
Both versions are given TRUE obstacle information from the simulator (not realistic)."""
import numpy as np
from scipy.stats import binomtest
from nav import V_MAX, W_MAX, RADIUS
from sim import episode, OBS_R

def ideal_window(positions, velocities, goal_dist, goal_angle, predict,
                 horizon=1.5, clear_weight=2.0):
    goal = goal_dist * np.array([np.cos(goal_angle), np.sin(goal_angle)])
    t = np.linspace(0.1, horizon, 15)
    if not predict:
        velocities = 0 * velocities                      # treat obstacles as standing still
    # where each obstacle will be at each future time: shape (15 times, obstacles, x/y)
    future = positions[None] + velocities[None] * t[:, None, None]
    best, best_score = (0.0, W_MAX if goal_angle >= 0 else -W_MAX), -np.inf
    for v in np.linspace(0.1, V_MAX, 6):
        for w in np.linspace(-W_MAX, W_MAX, 21):
            th = w * t
            if abs(w) < 1e-6:
                path = np.c_[v * t, 0 * t]
            else:
                path = np.c_[v / w * np.sin(th), v / w * (1 - np.cos(th))]
            clear = 1.0
            if len(positions):
                # compare robot and obstacles AT THE SAME MOMENT
                gaps = np.linalg.norm(path[:, None] - future, axis=2)
                clear = gaps.min() - OBS_R - RADIUS
            if clear < 0.1:
                continue
            progress = goal_dist - np.linalg.norm(goal - path[-1])
            score = 2.0 * progress + clear_weight * min(clear, 1.0) + 0.2 * v
            if score > best_score:
                best, best_score = (float(v), float(w)), score
    return best

def still(positions, velocities, goal_dist, goal_angle):
    return ideal_window(positions, velocities, goal_dist, goal_angle, predict=False)

def moving(positions, velocities, goal_dist, goal_angle):
    return ideal_window(positions, velocities, goal_dist, goal_angle, predict=True)

still.needs_truth = moving.needs_truth = True

if __name__ == "__main__":
    seeds = range(1000, 1200)                            # development seeds (already used)
    a_runs = [episode(still, s)[:2] for s in seeds]
    b_runs = [episode(moving, s)[:2] for s in seeds]
    a = [r for r, _ in a_runs]
    b = [r for r, _ in b_runs]
    for outcome in ["success", "collision", "timeout"]:
        only_a = sum(x == outcome and y != outcome for x, y in zip(a, b))
        only_b = sum(y == outcome and x != outcome for x, y in zip(a, b))
        p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
        print(f"{outcome}: still {a.count(outcome)}, predicting {b.count(outcome)}, "
              f"only still {only_a}, only predicting {only_b}, p={p:.4g}")
    both = [(x[1], y[1]) for x, y in zip(a_runs, b_runs) if x[0] == y[0] == "success"]
    if both:
        m = np.mean(both, axis=0)
        print(f"both succeeded on {len(both)} seeds: mean time still {m[0]:.2f} s, predicting {m[1]:.2f} s")
