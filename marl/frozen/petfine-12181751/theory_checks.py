"""Numerical checks of the theory reported in the paper's appendix (no training; a few seconds of numpy).
1. Pivot probability (Theorem 3): uniform initialisation, 4,000 episodes per N; for each agent i, the share of
   episodes in which setting i's claims to 0 changes the chosen route. Writes results/pivot.json.
2. Decision dependence of warranty income (Theorem 2 vs the remark on route-scoped settlement): honest
   initialisation, N=6, c0=0.85, 200,000 episodes; agent 0's mean warranty income when it holds exactly one skill,
   split by whether that skill is on the chosen route. Writes results/warranty_check.json."""
import json
import os

import numpy as np

from route_relay import Config, Population, draw, simulate

ROOT = os.path.dirname(os.path.abspath(__file__))


def pivot(Ns=(3, 6, 12, 24, 48), B=4000):
    res = {"N": [], "p": []}
    for N in Ns:
        cfg = Config(N=N, mech="cheap", lam_bid=1.0); cfg.c0 = 0.25
        rng = np.random.default_rng(0); pop = Population(cfg, rng); d = draw(cfg, rng, B); o = simulate(cfg, pop, d)
        piv = []
        for i in range(N):
            lv = o["lvl"].copy(); lv[:, i, :] = 0
            piv.append((simulate(cfg, pop, d, claims_lvl=lv)["rstar"] != o["rstar"]).mean())
        res["N"].append(N); res["p"].append(float(np.mean(piv)))
    json.dump(res, open(os.path.join(ROOT, "results", "pivot.json"), "w"))
    return res


def warranty(B=200000):
    res = {}
    for scope in ("all", "route"):
        c = Config(N=6, mech="warrant_audit", q=0.2, audit_scope=scope, init="honest", lam_bid=1.0); c.c0 = 0.85
        rng = np.random.default_rng(1); pop = Population(c, rng); d = draw(c, rng, B); o = simulate(c, pop, d)
        H = d["H"][:, 0, :]; one = H.sum(1) == 1                       # agent 0 holds exactly one skill
        k0 = H.argmax(1); on = (o["skills"] == k0[:, None]).any(1)
        a, b = o["pay"][one & on, 0], o["pay"][one & ~on, 0]
        res[scope] = {"on_route": float(a.mean()), "off_route": float(b.mean()), "se_on": float(a.std() / np.sqrt(len(a))),
                      "se_off": float(b.std() / np.sqrt(len(b))), "n_on": len(a), "n_off": len(b)}
    json.dump(res, open(os.path.join(ROOT, "results", "warranty_check.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    print("pivot", pivot())
    print("warranty", warranty())
