"""Delay fix:  python delay_fix.py dev     (seeds 3000-3199, already used)
              python delay_fix.py final   (seeds 4000-4199, unused; run ONCE after the method is fixed)
Three versions are compared at 0.4 s and 0.8 s lidar delay:
  A  no prediction            (old weight-2.0 controller)
  B  prediction, no fix       (what we tested before)
  C  prediction + delay fix   (new)"""
import sys
import numpy as np
from scipy.stats import binomtest
from sim import episode, DT
from lidar_predict import careful, moving_window
from velocity import Tracker
from stress_test import make_delayed_predictor

def robot_motion_since(actions):
    """Where is the robot now, in the frame of where it was when the old scan was taken?
    Uses the same motion rule as the simulator: turn first, then move."""
    pos, heading = np.zeros(2), 0.0
    for v, w in actions:
        heading += w * DT
        pos = pos + v * DT * np.array([np.cos(heading), np.sin(heading)])
    return pos, heading

def make_fixed_predictor(window, delay):
    tracker, actions = Tracker(window), []
    def controller(scan, goal_dist, goal_angle):
        k = len(actions)                                  # current step
        age = min(delay, k)                               # the scan is this many steps old
        i = k - delay - 1
        groups = tracker.update(scan, actions[i] if i >= 0 else (0.0, 0.0))
        pos, heading = robot_motion_since(actions[k - age:k])
        c, s = np.cos(heading), np.sin(heading)
        to_now = np.array([[c, -s], [s, c]])              # same convention as sim.py
        shifted = []
        for points, vel in groups:
            vel = np.zeros(2) if vel is None else vel
            moved = points + vel * age * DT               # 1) obstacles move on during the delay
            shifted.append(((moved - pos) @ to_now, vel @ to_now))   # 2) see them from where the robot is NOW
        actions.append(moving_window(shifted, goal_dist, goal_angle))
        return actions[-1]
    return controller

def run(seeds, delay):
    runs = {"A no prediction": [episode(careful, s, delay=delay)[:2] for s in seeds],
            "B prediction": [episode(make_delayed_predictor(5, delay), s, delay=delay)[:2] for s in seeds],
            "C prediction + fix": [episode(make_fixed_predictor(5, delay), s, delay=delay)[:2] for s in seeds]}
    for name, r in runs.items():
        res = [x for x, _ in r]
        print(f"delay {delay * DT:.1f} s  {name:20s}: success {res.count('success')}, "
              f"collision {res.count('collision')}, timeout {res.count('timeout')}")
    for other in ("A no prediction", "B prediction"):
        o = sum(a[0] == "collision" and b[0] != "collision" for a, b in zip(runs[other], runs["C prediction + fix"]))
        n = sum(b[0] == "collision" and a[0] != "collision" for a, b in zip(runs[other], runs["C prediction + fix"]))
        p = binomtest(o, o + n).pvalue if o + n else 1.0
        print(f"   C vs {other}: crashes only without fix {o}, only with fix {n}, p={p:.4g}", flush=True)

if __name__ == "__main__":
    seeds = range(4000, 4200) if sys.argv[1:] == ["final"] else range(3000, 3200)
    for d in (4, 8):
        run(seeds, d)
