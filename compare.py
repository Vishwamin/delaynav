import numpy as np
from scipy.stats import binomtest
from nav import dynamic_window
from sim import episode

def careful(scan, goal_dist, goal_angle):
    return dynamic_window(scan, goal_dist, goal_angle, clear_weight=2.0)

seeds = range(1000, 1200)
old_runs = [episode(dynamic_window, s)[:2] for s in seeds]
new_runs = [episode(careful, s)[:2] for s in seeds]
old = [result for result, time in old_runs]
new = [result for result, time in new_runs]

for outcome in ["success", "collision", "timeout"]:
    old_count = old.count(outcome)
    new_count = new.count(outcome)
    only_old = sum(a == outcome and b != outcome for a, b in zip(old, new))
    only_new = sum(b == outcome and a != outcome for a, b in zip(old, new))
    changed = only_old + only_new
    p = binomtest(only_old, changed).pvalue if changed else 1.0
    print(f"{outcome}: old {old_count}, new {new_count}, only old {only_old}, only new {only_new}, p={p:.4g}")

# travel time: only seeds where BOTH versions reached the goal
both = [(a[1], b[1]) for a, b in zip(old_runs, new_runs)
        if a[0] == "success" and b[0] == "success"]
old_time = np.mean([a for a, b in both])
new_time = np.mean([b for a, b in both])
print(f"both succeeded on {len(both)} seeds: mean time old {old_time:.2f} s, new {new_time:.2f} s")

# seeds to replay later
new_crashes = [s for s, result in zip(seeds, new) if result == "collision"]
print("first 10 seeds where the new version crashed:", new_crashes[:10])