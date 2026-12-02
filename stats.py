"""Paired exact McNemar tests on the same obstacle seeds: python stats.py"""
from scipy.stats import binomtest
from nav import CONTROLLERS
from sim import episode

def wins(c, **kw): return [episode(c, s, **kw)[0] == "success" for s in range(200)]
def compare(label, a, b):
    x = sum(i and not j for i, j in zip(a, b)); y = sum(j and not i for i, j in zip(a, b))
    print(f"{label}: {sum(a)/2}% vs {sum(b)/2}%, p={binomtest(x, x+y).pvalue:.4g}")

base = {n: wins(c) for n, c in CONTROLLERS.items()}
compare("no delay: stop_and_turn vs dynamic_window", base["stop_and_turn"], base["dynamic_window"])
for n, c in CONTROLLERS.items():
    compare(f"{n}: 0 s vs 0.8 s delay", base[n], wins(c, delay=8))
compare("dynamic_window: noise 0 vs 0.2 m", base["dynamic_window"], wins(CONTROLLERS["dynamic_window"], noise=0.2))
