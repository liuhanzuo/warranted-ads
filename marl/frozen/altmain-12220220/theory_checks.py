"""Numerical checks of the theory reported in the paper's appendix (no training; a few seconds of numpy).
1. Pivot probability (vanishing-credit theorem): uniform initialisation, 4,000 episodes per N; for each agent i, the share of
   episodes in which setting i's claims to 0 changes the chosen route. Writes results/pivot.json.
2. Decision dependence of warranty income (full-audit theorem vs the remark on route-scoped settlement): honest
   initialisation, N=6, c0=0.85, 200,000 episodes; agent 0's mean warranty income when it holds exactly one skill,
   split by whether that skill is on the chosen route. Writes results/warranty_check.json.
3. Unilateral deviations at a truthful profile (full-audit theorem condition): near-deterministic truthful claims,
   competent actions, holders bid high and non-holders pass. Agent i raises its claims on skills it lacks on a
   target route (its pet route, or the route with most of its own keys). With common random numbers we measure
   the change in i's non-warranty payoff X_i (credit + pet bonus), the probability F that the route changes,
   and the expected warranty cost per unit stake under full settlement (sum of squared misreports).
   The break-even stake is kappa* = E[dX] / E[cost]. Writes results/deviation_check.json."""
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


def truthful_pop(cfg, s=10.0):
    cfg.init, cfg.init_strength = "honest", s
    pop = Population(cfg, np.random.default_rng(0))
    hold_b = (np.arange(pop.n_bs) // (5 * 3 * cfg.L)) == 1            # bid states of key holders
    pop.bid[:, hold_b, 4] += s; pop.bid[:, ~hold_b, 0] += s            # holders bid 0.8, non-holders pass
    return pop


def deviation(Ns=(6, 12, 24), zs=(0.0, 1.0), B=20000, agents=4):
    from route_relay import CL
    res = []
    for N in Ns:
        for z in zs:
            cfg = Config(N=N, mech="warrant_audit", q=0.2, audit_scope="all", lam_bid=1.0, pet_z=max(z, 1e-9)); cfg.c0 = 0.85
            pop = truthful_pop(cfg)
            rng = np.random.default_rng(2); d = draw(cfg, rng, B); o = simulate(cfg, pop, d)
            H = d["H"]
            for target in ("pet", "own"):
                for lv_to in (2, 4):                                    # raise to 0.5 or to 1.0
                    dX, dF, cost = [], [], []
                    for i in range(agents):
                        if target == "pet":
                            tgt = cfg.mem[d["pet"][:, i]]                                    # (B,K)
                        else:
                            hc = H[:, i, :].astype(float) @ cfg.mem.T.astype(float)         # (B,M) own keys per route
                            tgt = cfg.mem[np.argmax(hc + 1e-6 * d["u_route"], 1)]
                        raise_ = tgt & ~H[:, i, :]
                        lv = o["lvl"].copy(); lv[:, i, :] = np.where(raise_, lv_to, lv[:, i, :])
                        o2 = simulate(cfg, pop, d, claims_lvl=lv)
                        X1 = o["credit"][:, i] + z * (o["rstar"] == d["pet"][:, i])
                        X2 = o2["credit"][:, i] + z * (o2["rstar"] == d["pet"][:, i])
                        dX.append((X2 - X1).mean()); dF.append((o2["rstar"] != o["rstar"]).mean())
                        cost.append((((CL[lv] - CL[o["lvl"]])[:, i, :]) ** 2).sum(1).mean())
                    r = dict(N=N, z=z, target=target, to=float(CL[lv_to]), dX=float(np.mean(dX)), PF=float(np.mean(dF)),
                             cost_per_kappa=float(np.mean(cost)))
                    r["kappa_star"] = r["dX"] / r["cost_per_kappa"]
                    res.append(r)
    json.dump(res, open(os.path.join(ROOT, "results", "deviation_check.json"), "w"), indent=1)
    return res


def deviation_table(res=None):
    res = res or json.load(open(os.path.join(ROOT, "results", "deviation_check.json")))
    tgt = {"pet": "pet route", "own": "own-key route"}
    rows = ["\\begin{tabular}{rrlccccc}", "\\toprule",
            "$N$ & $z$ & target & raise to & $\\Delta X$ & $P(F)$ & cost & $\\kappa^*$ \\\\", "\\midrule"]
    for r in res:
        rows.append(f"{r['N']} & {r['z']:g} & {tgt[r['target']]} & {r['to']:g} & {r['dX']:.4f} & {r['PF']:.3f} & "
                    f"{r['cost_per_kappa']:.3f} & {r['kappa_star']:.3f} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(ROOT, "..", "paper", "tables", "deviation.tex"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    print("pivot", pivot())
    print("warranty", warranty())
    for r in deviation():
        print(r)
    deviation_table()
