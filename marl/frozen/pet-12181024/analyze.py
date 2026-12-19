"""Summarise a sweep: per (N, mechanism) pick the best lr (by final return), report final G, AUC,
episodes / env-attempts needed to reach 95% of the oracle-route return.

python analyze.py results/scaling [--select final|auc]
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np

ORDER = ["noad", "cheap_team", "team_cb", "cheap_mix", "cheap_local", "dr", "warrant_actor", "warrant_audit", "audit_q0.2",
         "oracle_route"]


def load(d):
    runs = collections.defaultdict(list)          # (group, mech, lr) -> list of hist
    for f in glob.glob(os.path.join(d, "*.json")):
        name = os.path.basename(f)[:-5]
        m = re.match(r"(.+?)_(" + "|".join(re.escape(x) for x in sorted(ORDER, key=len, reverse=True)) +
                     r")_lr([\d.]+)_s(\d+)$", name)
        if not m:
            continue
        grp, mech, lr, seed = m.group(1), m.group(2), float(m.group(3)), int(m.group(4))
        h = json.load(open(f))["hist"]
        runs[(grp, mech, lr)].append(h)
    return runs


def first_cross(h, key, thr, xkey):
    for e in h:
        if e[key] >= thr:
            return e[xkey]
    return float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--select", default="final")
    ap.add_argument("--frac", type=float, default=0.95)
    a = ap.parse_args()
    runs = load(a.dir)
    groups = sorted({g for g, _, _ in runs})
    summary = {}
    for g in groups:
        # oracle-route final return defines the target
        orc = [np.mean([e["G"] for e in h[-10:]]) for (gg, m, lr), hs in runs.items() if gg == g and m == "oracle_route" for h in hs]
        if not orc:   # fall back to the analytic optimum logged by the relay env
            orc = [np.mean([e["G_opt"] for e in h[-10:]]) for (gg, m, lr), hs in runs.items() if gg == g for h in hs]
        target = a.frac * np.nanmean(orc)
        print(f"\n=== {g}   oracle final G = {np.nanmean(orc):.3f}   target ({a.frac:.0%}) = {target:.3f}")
        print(f"{'mech':14s} {'lr':>5s} {'final G':>14s} {'AUC':>7s} {'route_opt':>9s} {'alloc':>6s} {'ep->95%':>9s} {'att->95%':>10s} {'att/ep':>6s}")
        for mech in ORDER:
            cands = {lr: hs for (gg, m, lr), hs in runs.items() if gg == g and m == mech}
            if not cands:
                continue
            def score(hs):
                if a.select == "auc":
                    return np.mean([np.mean([e["G"] for e in h]) for h in hs])
                return np.mean([np.mean([e["G"] for e in h[-10:]]) for h in hs])
            lr = max(cands, key=lambda l: score(cands[l]))
            hs = cands[lr]
            fin = np.array([np.mean([e["G"] for e in h[-10:]]) for h in hs])
            auc = np.mean([np.mean([e["G"] for e in h]) for h in hs])
            ro = np.mean([np.mean([e["route_opt"] for e in h[-10:]]) for h in hs])
            al = np.nanmean([np.nanmean([e["alloc"] for e in h[-10:]]) for h in hs])
            ep = np.median([first_cross(h, "G", target, "episodes") for h in hs])
            att = np.median([first_cross(h, "G", target, "attempts") for h in hs])
            ape = np.mean([h[-1]["attempts"] / h[-1]["episodes"] for h in hs])
            se = fin.std(ddof=1) / np.sqrt(len(fin)) if len(fin) > 1 else 0
            print(f"{mech:14s} {lr:5.2f} {fin.mean():7.3f}±{se:.3f} {auc:7.3f} {ro:9.3f} {al:6.3f} {ep:9.3g} {att:10.3g} {ape:6.1f}")
            summary[f"{g}/{mech}"] = dict(lr=lr, final=float(fin.mean()), se=float(se), auc=float(auc), route_opt=float(ro), alloc=float(al),
                                          ep95=float(ep), att95=float(att), att_per_ep=float(ape), n=len(hs))
    json.dump(summary, open(os.path.join(a.dir, "_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
