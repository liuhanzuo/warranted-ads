"""Route value of the alternative routers when every agent is truthful (claims 1 with the key, 0.25 without).

python truthful_ceiling.py
0 = uniformly random route, 100 = best route in every episode (coverage of the chosen route, no training involved).
Not an upper bound for the trimmed mean and the median: trained agents can beat it with a non-truthful convention.
Separates the two reasons a router can score low: the rule itself loses information, or trained agents misreport.
Reputation router: agents bid and act competently (holders bid 0.4 and use the key, others pass and guess), so
credibilities differ only through lucky or unlucky checks; those differences can reorder the routes, which is why the
value may fall below 100. +- = standard error over independent batches.
"""
import numpy as np

import route_relay as R

BATCHES, EPISODES = 10, 9600


def coverage(cfg, d, o):
    cov = np.stack([d["H"][:, :, cfg.routes[r]].any(1).sum(1) for r in range(cfg.M)], 1)
    c = cov[np.arange(len(cov)), o["rstar"]]
    return 100 * (c.mean() - cov.mean()) / (cov.max(1).mean() - cov.mean()), 100 * (c == cov.max(1)).mean()


def one(N, seed, **kw):
    cfg = R.Config(N=N, mech="cheap", q=0.2, init="honest", init_strength=12.0, **kw); cfg.c0 = 0.25
    rng = np.random.default_rng(seed); pop = R.Population(cfg, rng)
    hold = (np.arange(pop.n_bs) // (15 * cfg.L)) == 1
    pop.bid[:, hold, 2] += 12; pop.bid[:, ~hold, 0] += 12
    f = lambda d, w=None, t=0: R.simulate(cfg, pop, d, claims_lvl=np.where(d["H"], 4, 1), cred=w)
    if cfg.rep:
        d, o, _ = R.play_games(cfg, rng, EPISODES, f, pop)
    else:
        d = R.draw(cfg, rng, EPISODES); o = f(d)
    return coverage(cfg, d, o)


def main():
    rows = [("max", {}), ("mean", dict(agg="mean")), ("trim", dict(agg="trim")), ("median", dict(agg="median"))]
    rows += [(f"rep_{r}_r{n}", dict(rep=r, rounds=n)) for r in ("actor", "audit") for n in (8, 32)]
    print("| router | " + " | ".join(f"N={N}" for N in (3, 6, 12, 24, 48)) + " |\n|" + "---|" * 6)
    for name, kw in rows:
        c = []
        for N in (3, 6, 12, 24, 48):
            v = np.array([one(N, s, **kw) for s in range(BATCHES)])
            c.append(f"{v[:, 0].mean():.1f} ± {v[:, 0].std(ddof=1) / np.sqrt(BATCHES):.1f} (best route {v[:, 1].mean():.1f}%)")
        print(f"| {name} | " + " | ".join(c) + " |", flush=True)


if __name__ == "__main__":
    main()
