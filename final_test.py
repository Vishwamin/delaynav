"""FINAL test on unused seeds. Method is fixed: do not change it after seeing results.
python final_test.py"""
from scipy.stats import binomtest
import numpy as np
from sim import episode
from lidar_predict import careful, make_predictor

def run(seeds):
    base = [episode(careful, s)[:2] for s in seeds]
    pred = [episode(make_predictor(5), s)[:2] for s in seeds]
    for name, runs in [("no prediction", base), ("predict, average 5", pred)]:
        r = [x for x, _ in runs]
        print(f"{name:20s}: success {r.count('success')}, collision {r.count('collision')}, timeout {r.count('timeout')}")
    old_only = sum(a[0] == "collision" and b[0] != "collision" for a, b in zip(base, pred))
    new_only = sum(b[0] == "collision" and a[0] != "collision" for a, b in zip(base, pred))
    p = binomtest(old_only, old_only + new_only).pvalue if old_only + new_only else 1.0
    print(f"collisions: only without prediction {old_only}, only with prediction {new_only}, p={p:.4g}")
    both = [(a[1], b[1]) for a, b in zip(base, pred) if a[0] == b[0] == "success"]
    if both:
        m = np.mean(both, axis=0)
        print(f"time on {len(both)} shared successes: {m[0]:.2f} s without, {m[1]:.2f} s with")

if __name__ == "__main__":
    run(range(2000, 2200))
