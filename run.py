"""Run all experiments: python run.py"""
import csv
import numpy as np
from nav import CONTROLLERS
from sim import episode

N = 200
settings = [("delay", d, 0.0) for d in (0, 2, 4, 6, 8)] + [("noise", 0, s) for s in (0.05, 0.10, 0.20)]
with open("results.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["test", "controller", "delay_s", "noise_std_m", "episodes", "success_pct",
                  "collision_pct", "timeout_pct", "mean_success_time_s"])
    for test, delay, noise in settings:
        for name, c in CONTROLLERS.items():
            res = [episode(c, s, delay, noise)[:2] for s in range(N)]
            pct = [100 * sum(r[0] == k for r in res) / N for k in ("success", "collision", "timeout")]
            times = [t for k, t in res if k == "success"]
            row = [test, name, delay * 0.1, noise, N, *pct, round(float(np.mean(times)), 2) if times else ""]
            row[2] = round(row[2], 1)
            out.writerow(row)
            print(row, flush=True)
