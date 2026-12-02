"""Step B1: group lidar points into objects:  python clusters.py"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nav import ANGLES, dynamic_window
from sim import episode

def group_points(scan, max_gap=0.35):
    """Return a list of groups; each group is an array of (ahead, left) points."""
    points = np.c_[scan * np.cos(ANGLES), scan * np.sin(ANGLES)]
    groups, current = [], []
    for i in range(len(scan)):                 # walk around the beams in order
        if scan[i] >= 3.9:                     # this beam hit nothing
            continue
        if current and np.linalg.norm(points[i] - current[-1]) > max_gap:
            groups.append(current)             # big jump: start a new group
            current = []
        current.append(points[i])
    if current:
        groups.append(current)
    # the first and last beams are neighbours (both point behind the robot)
    if len(groups) > 1 and np.linalg.norm(groups[0][0] - groups[-1][-1]) <= max_gap:
        groups[0] = groups.pop() + groups[0]
    return [np.array(g) for g in groups]

if __name__ == "__main__":
    scans = []
    def careful(scan, goal_dist, goal_angle):
        scans.append(scan.copy())              # keep a copy of what the robot saw
        return dynamic_window(scan, goal_dist, goal_angle, clear_weight=2.0)
    episode(careful, 1000)
    groups = group_points(scans[40])           # the scan 4.0 s into the run

    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    for k, g in enumerate(groups):
        # plot with "ahead" pointing up and "left" pointing left
        ax.plot(-g[:, 1], g[:, 0], "o", ms=5, label=f"group {k + 1}: {len(g)} points")
        print(f"group {k + 1}: {len(g)} points, centre of points: "
              f"{g[:, 0].mean():.2f} m ahead, {g[:, 1].mean():.2f} m left")
    ax.plot(0, 0, "ks", ms=10, label="robot (facing up)")
    ax.set(xlim=(-4, 4), ylim=(-4, 4), aspect="equal", title="Seed 1000, lidar scan at 4.0 s")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.savefig("groups.png")
