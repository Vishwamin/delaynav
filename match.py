"""Step B2: which group now is the one we saw a moment ago?  python match.py"""
import numpy as np
from nav import dynamic_window
from sim import episode, DT
from clusters import group_points

def shift_to_current(points, v, w):
    """Where would a STILL point from the last scan appear after the robot turned and moved?"""
    turn = w * DT
    c, s = np.cos(turn), np.sin(turn)
    rotated = points @ np.array([[c, -s], [s, c]])        # undo the robot's turn
    return rotated - np.array([v * DT, 0.0])              # undo its forward movement

def match_groups(old_centres, new_centres, max_distance=0.3):
    """Pair closest centres first; each group is used once. Returns (old, new) index pairs."""
    options = sorted((np.linalg.norm(o - n), i, j)
                     for i, o in enumerate(old_centres) for j, n in enumerate(new_centres))
    pairs, used_old, used_new = [], set(), set()
    for distance, i, j in options:
        if distance <= max_distance and i not in used_old and j not in used_new:
            pairs.append((i, j))
            used_old.add(i)
            used_new.add(j)
    return pairs

def score_run(seed, compensate):
    """Return (correct matches, wrong matches, chances to match). Truth is used only for scoring."""
    scans, actions, headings = [], [], [0.0]
    def careful(scan, goal_dist, goal_angle):
        v, w = dynamic_window(scan, goal_dist, goal_angle, clear_weight=2.0)
        scans.append(scan.copy())
        actions.append((v, w))
        headings.append(headings[-1] + w * DT)
        return v, w
    _, _, frames = episode(careful, seed, record=True)

    def true_ids(groups, k):                # which real obstacle is each group on?  (k >= 1)
        pos, obs = frames[k - 1]
        c, s = np.cos(headings[k]), np.sin(headings[k])
        rel = (obs - pos) @ np.array([[c, -s], [s, c]])
        return [int(np.abs(np.linalg.norm(g[:, None] - rel[None], axis=2) - 0.25).mean(0).argmin())
                for g in groups]

    right = wrong = possible = 0
    for k in range(2, len(scans)):
        old, new = group_points(scans[k - 1]), group_points(scans[k])
        old_ids, new_ids = true_ids(old, k - 1), true_ids(new, k)
        old_c = [g.mean(0) for g in old]
        if compensate:
            old_c = [shift_to_current(c, *actions[k - 1]) for c in old_c]
        pairs = match_groups(old_c, [g.mean(0) for g in new])
        correct = sum(old_ids[i] == new_ids[j] for i, j in pairs)
        right += correct
        wrong += len(pairs) - correct
        possible += len(set(old_ids) & set(new_ids))
    return right, wrong, possible

if __name__ == "__main__":
    for compensate in (False, True):
        totals = np.sum([score_run(s, compensate) for s in range(1000, 1020)], axis=0)
        right, wrong, possible = totals
        label = "WITH robot-motion correction   " if compensate else "WITHOUT robot-motion correction"
        print(f"{label}: found {right} of {possible} ({100 * right / possible:.1f}%), wrong matches {wrong}")
