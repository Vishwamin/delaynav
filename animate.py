"""Save one episode as a GIF: python animate.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from nav import dynamic_window
from sim import episode, OBS_R
from nav import RADIUS

seed = next(s for s in range(200) if episode(dynamic_window, s)[0] == "success")  # a successful demo run
result, t, frames = episode(dynamic_window, seed, record=True)
fig, ax = plt.subplots(figsize=(7, 4.4), dpi=90)
def draw(i):
    ax.clear(); ax.set(xlim=(0, 10), ylim=(0, 6), aspect="equal", title=f"Dynamic window, seed {seed} (successful example)")
    p, obs = frames[i]
    for o in obs: ax.add_patch(plt.Circle(o, OBS_R, color="tab:orange"))
    ax.add_patch(plt.Circle(p, RADIUS, color="tab:blue"))
    path = [f[0] for f in frames[:i+1]]
    ax.plot(*zip(*path), color="tab:blue", lw=1); ax.plot(9.5, 3, "g*", ms=14)
FuncAnimation(fig, draw, frames=range(0, len(frames), 2)).save("demo.gif", writer=PillowWriter(fps=5))
print(seed, result, t)
