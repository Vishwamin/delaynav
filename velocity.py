"""Step B3: estimate how fast each group is moving:  python velocity.py"""
import numpy as np
from nav import dynamic_window
from sim import episode, DT
from clusters import group_points
from match import shift_to_current, match_groups

class Tracker:
    """Follows groups from scan to scan and averages each one's last few velocity estimates."""
    def __init__(self, window):
        self.window = window            # how many recent estimates to average
        self.centres, self.histories = [], []

    def update(self, scan, last_action):
        """Return a list of (group, velocity). velocity is None for a group not matched yet."""
        v, w = last_action
        groups = group_points(scan)
        centres = [g.mean(0) for g in groups]
        shifted = [shift_to_current(c, v, w) for c in self.centres]
        turn = w * DT
        rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        histories = [[] for _ in groups]
        for i, j in match_groups(shifted, centres):
            raw = (centres[j] - shifted[i]) / DT                  # speed = distance / time
            older = [h @ rot for h in self.histories[i]]          # turn old arrows with the robot
            histories[j] = (older + [raw])[-self.window:]
        self.centres, self.histories = centres, histories
        return [(g, np.mean(h, axis=0) if h else None) for g, h in zip(groups, histories)]

def errors_for_run(seed, windows=(1, 3, 5, 10)):
    """Velocity error (m/s) for each window size. Truth is used only for scoring."""
    scans, actions, headings = [], [], [0.0]
    def careful(scan, goal_dist, goal_angle):
        v, w = dynamic_window(scan, goal_dist, goal_angle, clear_weight=2.0)
        scans.append(scan.copy())
        actions.append((v, w))
        headings.append(headings[-1] + w * DT)
        return v, w
    _, _, frames = episode(careful, seed, record=True)

    trackers = {n: Tracker(n) for n in windows}
    errors = {n: [] for n in windows}
    errors["assume still"] = []
    last = (0.0, 0.0)
    for k, scan in enumerate(scans):
        outputs = {n: t.update(scan, last) for n, t in trackers.items()}
        last = actions[k]
        if k < 2:
            continue
        pos, obs = frames[k - 1]
        c, s = np.cos(headings[k]), np.sin(headings[k])
        to_robot = np.array([[c, -s], [s, c]])
        rel = (obs - pos) @ to_robot
        true_vel = (obs - frames[k - 2][1]) / DT @ to_robot
        for m, (group, estimate) in enumerate(outputs[windows[0]]):
            if estimate is None:
                continue
            real = int(np.abs(np.linalg.norm(group[:, None] - rel[None], axis=2) - 0.25).mean(0).argmin())
            for n in windows:                     # all window sizes are scored on the same groups
                errors[n].append(np.linalg.norm(outputs[n][m][1] - true_vel[real]))
            errors["assume still"].append(np.linalg.norm(true_vel[real]))
    return errors

if __name__ == "__main__":
    runs = [errors_for_run(s) for s in range(1000, 1020)]
    for key in runs[0]:
        e = np.concatenate([r[key] for r in runs])
        label = key if key == "assume still" else f"average of up to {key}"
        print(f"{label:18s}: typical (median) error {np.median(e):.3f} m/s, "
              f"90% are below {np.percentile(e, 90):.3f} m/s  ({len(e)} estimates)")
