# DelayNav: how do stale and noisy lidar readings affect obstacle avoidance?

A small 2D Python simulation (not a physics simulator, not yet run in Webots or on hardware).

## Run
    pip install numpy scipy matplotlib pillow
    python run.py       # results.csv (about 10 minutes on a 2-core machine)
    python stats.py     # paired significance tests
    python animate.py   # demo.gif (one successful episode, chosen on purpose)

## Setup
10 x 6 m area, 8 moving circular obstacles (0.1-0.5 m/s) that bounce off walls, pass through each
other and do not avoid the robot. 90-beam, 360 degree lidar with 4 m range. Robot walls are not modelled.
200 seeds per setting; each seed gives the same obstacles to every setting.
Delay applies to lidar only. Noise is Gaussian, on beams that hit something.

## Controllers
- stop_and_turn: reactive baseline.
- dynamic_window: simplified version; assumes static obstacles, no acceleration limits.

## Results
See results.csv and stats.txt. p-values are not corrected for multiple comparisons.

## Limitations
No tuning on separate seeds, no robot dynamics, and some collisions may be unavoidable because
obstacles ignore the robot.
