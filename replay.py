"""Replay one run of the weight-2.0 controller: python replay.py 1000"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from nav import dynamic_window, RADIUS
from sim import episode, OBS_R

def careful(scan, goal_dist, goal_angle):
    return dynamic_window(scan, goal_dist, goal_angle, clear_weight=2.0)

seed = int(sys.argv[1])
result, t, frames = episode(careful, seed, record=True)
fig, ax = plt.subplots(figsize=(7, 4.4), dpi=90)

def draw(i):
    ax.clear()
    ax.set(xlim=(0, 10), ylim=(0, 6), aspect="equal",
           title=f"Seed {seed}, weight 2.0, time {(i + 1) * 0.1:.1f} s (ends: {result})")
    pos, obs = frames[i]
    past = frames[max(0, i - 10):i + 1]                    # the last 1 second
    nearest = np.linalg.norm(obs - pos, axis=1).argmin()
    for k, o in enumerate(obs):
        color = "tab:red" if k == nearest else "tab:orange"
        ax.add_patch(plt.Circle(o, OBS_R, color=color))
        ax.plot(*zip(*[f[1][k] for f in past]), color="black", lw=1)
    ax.add_patch(plt.Circle(pos, RADIUS, color="tab:blue"))
    ax.plot(*zip(*[f[0] for f in frames[:i + 1]]), color="tab:blue", lw=1)
    ax.plot(9.5, 3, "g*", ms=14)

steps = list(range(len(frames))) + [len(frames) - 1] * 10   # pause on the last frame
FuncAnimation(fig, draw, frames=steps).save(f"replay_{seed}.gif", writer=PillowWriter(fps=5))
print(seed, result, round(t, 1))
