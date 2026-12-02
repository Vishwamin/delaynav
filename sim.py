"""Small 2D world: one robot crosses a 10 x 6 m area among moving circular obstacles."""
from collections import deque
import numpy as np
from nav import ANGLES, RADIUS

DT, OBS_R, MAX_RANGE = 0.1, 0.25, 4.0

def lidar(pos, heading, obs, noise, rng):
    d = np.c_[np.cos(ANGLES + heading), np.sin(ANGLES + heading)]
    rel = obs - pos
    along = d @ rel.T
    disc = along**2 - (rel**2).sum(1) + OBS_R**2
    dist = np.where(disc >= 0, along - np.sqrt(np.maximum(disc, 0)), np.inf)
    dist = np.where(dist > 0, dist, np.inf).min(1)
    scan = np.minimum(dist, MAX_RANGE)
    hit = scan < MAX_RANGE
    scan[hit] += rng.normal(0, noise, hit.sum())
    return np.clip(scan, 0.01, MAX_RANGE)

def episode(controller, seed, delay=0, noise=0.0, n_obs=8, record=False):
    world = np.random.default_rng(seed)              # same obstacles for every setting
    sensor = np.random.default_rng(seed + 100000)    # separate stream for noise
    pos, heading, goal = np.array([0.5, 3.0]), 0.0, np.array([9.5, 3.0])
    obs = world.uniform([2.0, 0.5], [8.5, 5.5], (n_obs, 2))
    a = world.uniform(0, 2 * np.pi, n_obs)
    vel = np.c_[np.cos(a), np.sin(a)] * world.uniform(0.1, 0.5, (n_obs, 1))
    buf, frames = deque(maxlen=delay + 1), []
    for step in range(400):                          # 40 s time limit
        buf.append(lidar(pos, heading, obs, noise, sensor))
        rel = goal - pos
        ga = (np.arctan2(rel[1], rel[0]) - heading + np.pi) % (2 * np.pi) - np.pi
        # only the lidar is delayed (delay x 0.1 s); the goal direction is current
        if getattr(controller, "needs_truth", False):     # ideal test only (no delay or noise)
            # true obstacle positions and velocities, as seen from the robot (x = ahead, y = left)
            c, s = np.cos(heading), np.sin(heading)
            to_robot = np.array([[c, -s], [s, c]])
            near = np.linalg.norm(obs - pos, axis=1) - OBS_R < MAX_RANGE
            v, w = controller((obs[near] - pos) @ to_robot, vel[near] @ to_robot,
                              np.linalg.norm(rel), ga)
        else:
            v, w = controller(buf[0], np.linalg.norm(rel), ga)
        heading += w * DT
        pos = pos + v * DT * np.array([np.cos(heading), np.sin(heading)])
        obs = obs + vel * DT
        for k, (lo, hi) in enumerate([(0.0, 10.0), (0.0, 6.0)]):
            out = (obs[:, k] < lo) | (obs[:, k] > hi)
            vel[out, k] *= -1
        if record:
            frames.append((pos.copy(), obs.copy()))
        if np.linalg.norm(obs - pos, axis=1).min() < RADIUS + OBS_R:
            return "collision", (step + 1) * DT, frames
        if np.linalg.norm(goal - pos) < 0.3:
            return "success", (step + 1) * DT, frames
    return "timeout", 40.0, frames
