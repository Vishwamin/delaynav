"""Controllers. They see only a lidar scan and the goal direction, so they can move to another simulator."""
import numpy as np

ANGLES = np.linspace(-np.pi, np.pi, 90, endpoint=False)  # beam angles, 0 = straight ahead
V_MAX, W_MAX, RADIUS = 0.8, 2.0, 0.2                     # m/s, rad/s, m

def stop_and_turn(scan, goal_dist, goal_angle):
    """Baseline: drive to the goal; if something is close ahead, stop and turn to the freer side."""
    if scan[np.abs(ANGLES) < 0.6].min() < 0.7:
        left = scan[(ANGLES > 0) & (ANGLES < 1.6)].mean()
        right = scan[(ANGLES < 0) & (ANGLES > -1.6)].mean()
        return 0.0, W_MAX if left >= right else -W_MAX
    w = float(np.clip(2 * goal_angle, -W_MAX, W_MAX))
    return V_MAX * max(0.0, np.cos(goal_angle)), w

def dynamic_window(scan, goal_dist, goal_angle, horizon=1.5, clear_weight=0.8):
    """Simplified dynamic-window method: try (v, w) pairs, reject unsafe arcs, score the rest.
    It treats obstacles as static and ignores acceleration limits."""
    hit = scan < 3.9
    pts = np.c_[scan[hit] * np.cos(ANGLES[hit]), scan[hit] * np.sin(ANGLES[hit])]
    goal = goal_dist * np.array([np.cos(goal_angle), np.sin(goal_angle)])
    t = np.linspace(0.1, horizon, 15)
    best, best_score = (0.0, W_MAX if goal_angle >= 0 else -W_MAX), -np.inf
    for v in np.linspace(0.1, V_MAX, 6):
        for w in np.linspace(-W_MAX, W_MAX, 21):
            th = w * t
            if abs(w) < 1e-6:
                path = np.c_[v * t, 0 * t]
            else:
                path = np.c_[v / w * np.sin(th), v / w * (1 - np.cos(th))]
            clear = 1.0
            if len(pts):
                clear = np.linalg.norm(path[:, None] - pts[None], axis=2).min() - RADIUS
            if clear < 0.1:
                continue
            progress = goal_dist - np.linalg.norm(goal - path[-1])
            score = 2.0 * progress + clear_weight * min(clear, 1.0) + 0.2 * v
            if score > best_score:
                best, best_score = (float(v), float(w)), score
    return best

CONTROLLERS = {"stop_and_turn": stop_and_turn, "dynamic_window": dynamic_window}
