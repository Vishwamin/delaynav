"""Delay and noise test:  python stress_test.py
Method fixed beforehand: no prediction vs prediction (average 5), weight 2.0.
New seeds 3000-3199. Cutoff 0.05 / 4 settings = 0.0125. Report results as they come."""
import numpy as np
from scipy.stats import binomtest
from sim import episode
from lidar_predict import careful, moving_window
from velocity import Tracker

def make_delayed_predictor(window, delay):
    """Like make_predictor, but the motion correction uses the action that happened
    between the two OLD scans the robot is looking at (delay steps ago)."""
    tracker, actions = Tracker(window), []
    def controller(scan, goal_dist, goal_angle):
        k = len(actions)                                  # current step number
        i = k - delay - 1                                 # action between the two scans received
        groups = tracker.update(scan, actions[i] if i >= 0 else (0.0, 0.0))
        actions.append(moving_window(groups, goal_dist, goal_angle))
        return actions[-1]
    return controller

def run(label, seeds, **setting):
    delay = setting.get("delay", 0)
    base = [episode(careful, s, **setting)[:2] for s in seeds]
    pred = [episode(make_delayed_predictor(5, delay), s, **setting)[:2] for s in seeds]
    b, p_ = [r for r, _ in base], [r for r, _ in pred]
    o = sum(x[0] == "collision" and y[0] != "collision" for x, y in zip(base, pred))
    n = sum(y[0] == "collision" and x[0] != "collision" for x, y in zip(base, pred))
    p = binomtest(o, o + n).pvalue if o + n else 1.0
    print(f"{label}: no prediction {b.count('success')} success / {b.count('collision')} crash / {b.count('timeout')} timeout"
          f" | prediction {p_.count('success')} / {p_.count('collision')} / {p_.count('timeout')}"
          f" | crashes only without {o}, only with {n}, p={p:.4g}", flush=True)

if __name__ == "__main__":
    seeds = range(3000, 3200)
    run("delay 0.4 s ", seeds, delay=4)
    run("delay 0.8 s ", seeds, delay=8)
    run("noise 0.10 m", seeds, noise=0.10)
    run("noise 0.20 m", seeds, noise=0.20)
