"""Step B4: predict obstacle movement using lidar:  python lidar_predict.py"""
import numpy as np
from scipy.stats import binomtest
from nav import V_MAX, W_MAX, RADIUS, dynamic_window
from sim import episode
from velocity import Tracker

def moving_window(groups, goal_dist, goal_angle, horizon=1.5, clear_weight=2.0):
    """Same scoring as dynamic_window, but each group's points move with its estimated velocity."""
    goal = goal_dist * np.array([np.cos(goal_angle), np.sin(goal_angle)])
    t = np.linspace(0.1, horizon, 15)
    if groups:
        points = np.vstack([g for g, _ in groups])
        # a group with no estimate yet is treated as still
        velocities = np.vstack([np.tile(vel if vel is not None else np.zeros(2), (len(g), 1))
                                for g, vel in groups])
        future = points[None] + velocities[None] * t[:, None, None]
    best, best_score = (0.0, W_MAX if goal_angle >= 0 else -W_MAX), -np.inf
    for v in np.linspace(0.1, V_MAX, 6):
        for w in np.linspace(-W_MAX, W_MAX, 21):
            th = w * t
            if abs(w) < 1e-6:
                path = np.c_[v * t, 0 * t]
            else:
                path = np.c_[v / w * np.sin(th), v / w * (1 - np.cos(th))]
            clear = 1.0
            if groups:
                # robot and predicted points compared AT THE SAME MOMENT
                clear = np.linalg.norm(path[:, None] - future, axis=2).min() - RADIUS
            if clear < 0.1:
                continue
            progress = goal_dist - np.linalg.norm(goal - path[-1])
            score = 2.0 * progress + clear_weight * min(clear, 1.0) + 0.2 * v
            if score > best_score:
                best, best_score = (float(v), float(w)), score
    return best

def make_predictor(window):
    """A fresh controller with an empty memory. Make a new one for every episode."""
    tracker, last = Tracker(window), [(0.0, 0.0)]
    def controller(scan, goal_dist, goal_angle):
        groups = tracker.update(scan, last[0])
        last[0] = moving_window(groups, goal_dist, goal_angle)
        return last[0]
    return controller

def careful(scan, goal_dist, goal_angle):                # the old version: no prediction
    return dynamic_window(scan, goal_dist, goal_angle, clear_weight=2.0)

def report(seeds):
    base = [episode(careful, s)[:2] for s in seeds]
    versions = {"no prediction": base}
    for n in (5, 10):
        versions[f"predict, average {n}"] = [episode(make_predictor(n), s)[:2] for s in seeds]
    for name, runs in versions.items():
        results = [r for r, _ in runs]
        line = f"{name:20s}: success {results.count('success')}, collision {results.count('collision')}, timeout {results.count('timeout')}"
        if name != "no prediction":
            old_only = sum(a[0] == "collision" and b[0] != "collision" for a, b in zip(base, runs))
            new_only = sum(b[0] == "collision" and a[0] != "collision" for a, b in zip(base, runs))
            p = binomtest(old_only, old_only + new_only).pvalue if old_only + new_only else 1.0
            both = [(a[1], b[1]) for a, b in zip(base, runs) if a[0] == b[0] == "success"]
            line += f" | crashes only without {old_only}, only with {new_only}, p={p:.4g}"
            if both:
                m = np.mean(both, axis=0)
                line += f" | time on {len(both)} shared successes: {m[0]:.2f} s -> {m[1]:.2f} s"
        print(line, flush=True)

if __name__ == "__main__":
    report(range(1000, 1200))                            # development seeds
