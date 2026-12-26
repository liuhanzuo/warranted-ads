"""Is Qwen3-8B undertrained at N=12, z=1? 600-step runs (q8r600_*) against the published 200-step runs (q8r_*).

python long8b_check.py        (works on unfinished runs: prints the windows that exist)

Fixed before the runs finished (2026-12-26). Primary outcomes, full audit vs local-credit cheap ads at 600 steps, Welch test,
3 v 3 seeds: (1) pet-minus-off gap = mean claim on unheld skills of the agent's favourite route minus the same on its other
unheld skills; (2) coordination value, measured from no-ads runs of the same length. Secondary: route choice, allocation.
Reading: undertrained if the cheap-ads gap grows well beyond its 200-step level (0.02-0.03; Qwen3.8-27B reaches 0.12-0.13);
if it stays there, 8B does not learn to use the bonus within three times the published budget.
"""
import json
import os
from math import exp, lgamma, pi, sqrt

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = ((1, 21), (91, 111), (181, 201), (281, 301), (381, 401), (481, 501), (581, 601))


def hist(tag):
    p = os.path.join(HERE, "results", "llm_mpt8b", tag + ".json")
    return json.load(open(p))["hist"] if os.path.exists(p) else []


def mean(rs, k):
    v = [r[k] for r in rs if r.get(k) is not None and r[k] == r[k]]
    return float(np.mean(v)) if v else float("nan")


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    x = np.linspace(abs(t), abs(t) + 400, 1000001)
    y = exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi) * (1 + x ** 2 / df) ** (-(df + 1) / 2)
    return float(2 * np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def evaluated(pre, stem):
    out = {}
    for s in range(3):
        e = [r for r in hist(f"{pre}_{stem}_s{s}") if r["phase"] == "eval"]
        if len(e) >= 30:
            out[s] = {k: mean(e, k) for k in ("G", "G_opt", "route_opt", "alloc", "claim_not_held_pet", "claim_not_held_off",
                                              "claim_rec_miss1")}
            out[s]["gap"] = out[s]["claim_not_held_pet"] - out[s]["claim_not_held_off"]
    return out


def main():
    print("training: pet-minus-off gap | route optimal, 20-step windows starting at step", [a for a, _ in WINDOWS])
    for m in ("cheap_local", "audit_all"):
        for s in range(3):
            tr = [r for r in hist(f"q8r600_N12_z1_{m}_s{s}") if r["phase"] == "train"]
            w = [tr[a:b] for a, b in WINDOWS if len(tr) >= b]
            print(f"  {m:12s} s{s} steps {max(len(tr) - 1, 0):3d}", [round(mean(x, "claim_not_held_pet") - mean(x, "claim_not_held_off"), 3)
                  for x in w], "|", [round(mean(x, "route_opt"), 2) for x in w])
    for pre in ("q8r", "q8r600"):
        ref = evaluated(pre, "N12_noad")
        R = {m: evaluated(pre, f"N12_z1_{m}") for m in ("cheap_local", "audit_all")}
        if len(ref) < 3 or any(len(r) < 3 for r in R.values()):
            print(pre, "evaluated seeds: no ads", len(ref), {m: len(r) for m, r in R.items()}, "- tests wait for 3 each"); continue
        gn = np.mean([r["G"] for r in ref.values()])
        print(f"{pre}: no-ads G {gn:.3f}")
        for r in R.values():
            for x in r.values():
                x["cv"] = 100 * (x["G"] - gn) / (x["G_opt"] - gn)
        for k in ("gap", "cv", "route_opt", "alloc", "claim_not_held_pet", "claim_rec_miss1"):
            a, b = [[R[m][s][k] for s in range(3)] for m in ("cheap_local", "audit_all")]
            print(f"  {k:18s} cheap local {np.round(a, 3).tolist()} mean {np.mean(a):.3f} | full audit {np.round(b, 3).tolist()} "
                  f"mean {np.mean(b):.3f} | p={welch(a, b):.4f}")


if __name__ == "__main__":
    main()
