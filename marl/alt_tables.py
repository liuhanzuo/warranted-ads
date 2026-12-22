"""Alternatives to warranties (reputation router, paid ads, robust aggregation) against the paper's methods.

python alt_tables.py          -> markdown tables from results/{altmain,altpet} + the published sweeps + the 27B runs
Protocol = paper_numbers.py: best learning rate by mean final return, final = mean of the last 10 evaluations, +- = standard
error over seeds; coordination value = 100 (G - G_noad) / (G_oracle - G_noad) with the published no-ads / oracle runs.
Paid ads get the best price of the grid in every cell (reported), which favours that baseline. Cells with fewer than
the planned seeds are marked with the number of seeds.
"""
import collections
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_numbers as P  # noqa: E402

ALT_RE = re.compile(r"(.+?)_(rep_(?:actor|audit)_r\d+|fee[\d.]+|(?:mean|trim|median)_(?:local|team))_lr([\d.]+)_s(\d+)$")
SWEEPS = ("altmain", "altpet", "altfee")


def load_alt():
    runs = collections.defaultdict(list)
    for sw in SWEEPS:
        for f in sorted(glob.glob(os.path.join(HERE, "results", sw, "*.json"))):
            m = ALT_RE.match(os.path.basename(f)[:-5])
            if m:
                runs[(m.group(1), m.group(2), float(m.group(3)))].append(json.load(open(f))["hist"])
    return runs


def welch(a, b):
    from math import exp, lgamma, pi, sqrt
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if va + vb == 0:
        return float("nan")
    t = (a.mean() - b.mean()) / sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    x = np.linspace(abs(t), abs(t) + 400, 2000001); c = exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi)
    return float(2 * np.trapezoid(c * (1 + x ** 2 / df) ** (-(df + 1) / 2), x))


class Tab:
    def __init__(self):
        self.main = P.load("main", "main48", "auditall", "teamaudit"); self.pet = P.load("pet", "auditall"); self.alt = load_alt()

    def ref(self, grp):
        f = lambda m: np.mean([P.final(h) for h in P.best(self.main, grp, m)[1]])
        return f("noad"), f("oracle_route")

    def hs(self, grp, mech):
        """(label suffix, runs) of the best learning rate (and price, for mech="fee")"""
        if mech == "fee":
            ms = sorted({m for (g, m, _) in self.alt if g == grp and m.startswith("fee")})
            c = [(m, P.best(self.alt, grp, m)[1]) for m in ms]
            return max(c, key=lambda x: np.mean([P.final(h) for h in x[1]])) if c else (None, None)
        src = self.alt if any(k[0] == grp and k[1] == mech for k in self.alt) else self.pet if "z" in grp else self.main
        return None, P.best(src, grp, mech)[1]

    def cv(self, grp, mech, refgrp=None):
        g0, g1 = self.ref(refgrp or grp); m, hs = self.hs(grp, mech)
        return (m, None) if hs is None else (m, np.array([100 * (P.final(h) - g0) / (g1 - g0) for h in hs]))


def cell(m, v, n):
    if v is None:
        return ""
    s = f"{v.mean():.0f} ± {v.std(ddof=1) / np.sqrt(len(v)):.0f}" if len(v) > 1 else f"{v.mean():.0f}"
    return s.replace("-", "−") + (f" [{m[3:]}]" if m else "") + (f" ({len(v)})" if len(v) < n else "")


MAIN_ROWS = [("廉价广告，团队回报", "cheap_team"), ("廉价广告，本地信用", "cheap_local"),
             ("信誉路由，只核对真实执行，8 轮", "rep_actor_r8"), ("信誉路由，只核对真实执行，32 轮", "rep_actor_r32"),
             ("信誉路由，加 20% 审计核对，8 轮", "rep_audit_r8"), ("信誉路由，加 20% 审计核对，32 轮", "rep_audit_r32"),
             ("付费广告（每格取最优价格）", "fee"),
             ("均值路由，本地信用", "mean_local"), ("截尾均值路由，本地信用", "trim_local"), ("中位数路由，本地信用", "median_local"),
             ("均值路由，团队回报", "mean_team"), ("截尾均值路由，团队回报", "trim_team"), ("中位数路由，团队回报", "median_team"),
             ("担保，只结算行动者", "warrant_actor"), ("担保，路线内审计 q=0.2", "audit_q0.2"), ("担保，完整审计 q=0.2", "audit_all")]


def table(T, rows, cols, n):
    """cols: (header, group, reference group)"""
    out = ["| 方法 | " + " | ".join(c[0] for c in cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for lab, mech in rows:
        out.append(f"| {lab} | " + " | ".join(cell(*T.cv(g, mech, r), n) for _, g, r in cols) + " |")
    return "\n".join(out)


def detail(T, rows, grp, keys):
    out = ["| 方法 | " + " | ".join(k[0] for k in keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for lab, mech in rows:
        _, hs = T.hs(grp, mech)
        if hs is None:
            continue
        c = []
        for _, k in keys:
            c.append(f"{np.mean([P.final(h, k) for h in hs]):.2f}" if k in hs[0][-1] else "—")
        out.append(f"| {lab} | " + " | ".join(c) + " |")
    return "\n".join(out)


def rep27b():
    import llm_mpt_tables as L
    g = L.groups(L.load(os.path.join(HERE, "results", "llm_mpt27b")))
    out = ["| 27B，N=12，z=1 | 协调价值 % | 各种子 | 路线最优率 | pet 路线未持有声明 | 分配正确率 |", "|---|---|---|---|---|---|"]
    for lab, m in (("廉价广告，团队回报", "cheap_team"), ("廉价广告，本地信用", "cheap_local"), ("信誉路由，只核对真实执行，8 轮", "rep_actor"),
                   ("担保，只结算行动者", "warrant_actor"), ("担保，路线内审计", "audit_route"), ("担保，完整审计", "audit_all")):
        rs = g.get(("q27r", 12, 1, m))
        if rs:
            out.append(f"| {lab} | {L.cell(rs, 'cv')} | {' / '.join(str(round(rs[s]['cv'])) for s in sorted(rs))} | {L.cell(rs, 'route_opt', '{:.2f}')} | "
                       f"{L.cell(rs, 'claim_not_held_pet', '{:.2f}')} | {L.cell(rs, 'alloc', '{:.2f}')} |".replace("| -", "| −"))
        else:
            out.append(f"| {lab} | | | | | |")
    return "\n".join(out)


def main():
    T = Tab()
    n = {s: len(glob.glob(os.path.join(HERE, "results", s, "*.json"))) for s in SWEEPS}
    print("runs", n, "of 4800 / 1300 / 360\n")
    for env in ("relay", "chain"):
        print(f"### {env}\n"); print(table(T, MAIN_ROWS, [(f"N={N}", f"{env}N{N}", None) for N in (3, 6, 12, 24, 48)], 10)); print()
    pr = [r for r in MAIN_ROWS if not r[1].endswith("_team") or r[1] == "cheap_team"]
    for init in ("uniform", "honest"):
        print(f"### private bonus, N=12, {init} start\n")
        print(table(T, pr, [(f"z={z}", f"N12{init}z{z}", "relayN12") for z in (0.0, 0.25, 0.5, 1.0, 2.0)], 5)); print()
    keys = [("路线最优率", "route_opt"), ("持有技能声明", "claim_held"), ("未持有技能声明", "claim_not_held"),
            ("前 1/4 轮路线最优", "route_opt_first"), ("后 1/4 轮路线最优", "route_opt_last")]
    for grp in ("relayN24", "N12honestz1.0"):
        print(f"### detail {grp}\n"); print(detail(T, MAIN_ROWS, grp, keys)); print()
    print("### 27B\n"); print(rep27b())


if __name__ == "__main__":
    main()
