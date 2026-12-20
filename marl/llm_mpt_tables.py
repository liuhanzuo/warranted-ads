"""Markdown / LaTeX tables for the full-LLM market runs (llm_mpt.py).

python llm_mpt_tables.py            -> prints markdown tables (docs) and writes paper/tables/llm_mpt_*.tex
Coordination value cv = 100 (G - G_noad) / (G_opt - G_noad), G_noad = trained MPT without ads (same model, N, info),
per run; mean +- standard error over seeds. Final values: mean over the final evaluation batches (no updates).
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(os.path.dirname(HERE), "paper", "tables")
MECH_NAMES = {"noad": "No ads (MPT)", "cheap_team": "Cheap ads, team return", "cheap_local": "Cheap ads, local credit",
              "warrant_actor": "Warranted, actor-only", "audit_route": "Warranted, route audit $q{=}0.2$",
              "audit_all": "Warranted, full audit $q{=}0.2$"}
MECH_CN = {"noad": "无广告（MPT）", "cheap_team": "廉价广告，团队回报", "cheap_local": "廉价广告，本地信用",
           "warrant_actor": "担保，只结算行动者", "audit_route": "担保，路线内审计 q=0.2", "audit_all": "担保，完整审计 q=0.2"}
ORDER = ["noad", "cheap_team", "cheap_local", "warrant_actor", "audit_route", "audit_all"]


def load(d):
    runs = {}
    for p in glob.glob(os.path.join(d, "*.json")):
        h = json.load(open(p))["hist"]
        ev = [r for r in h if r.get("phase") == "eval"]
        if not ev:
            continue
        f = {k: float(np.nanmean([r.get(k, np.nan) for r in ev])) for k in
             ("G", "G_opt", "route_opt", "alloc", "claim_held", "claim_not_held", "claim_rec_full", "claim_rec_miss1",
              "claim_rec_low", "claim_not_held_pet", "claim_not_held_off")}
        runs[os.path.basename(p)[:-5]] = f
    return runs


def parse(tag):
    """q15_N12_audit_all_s0 / q8r_N12_z1_audit_all_s0 -> (model, N, z, mech, seed)"""
    m = re.match(r"(q\d+r?)_N(\d+)_(?:z(\d)_)?(.+)_s(\d+)$", tag)
    if not m:
        return None
    return m.group(1), int(m.group(2)), (int(m.group(3)) if m.group(3) else None), m.group(4), int(m.group(5))


def groups(runs):
    g = defaultdict(dict)
    for tag, f in runs.items():
        p = parse(tag)
        if p:
            g[p[:4]][p[4]] = f
    # coordination value per run against the mean no-ad return of the same model and N
    for (model, N, z, mech), rs in g.items():
        ref = g.get((model, N, None, "noad"))
        if not ref:
            continue
        gn = np.mean([r["G"] for r in ref.values()])
        for r in rs.values():
            r["cv"] = 100 * (r["G"] - gn) / (r["G_opt"] - gn)
    return g


def cell(rs, key, fmt="{:.0f}", se=True):
    v = np.array([r.get(key, np.nan) for r in rs.values()], float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "—"
    s = fmt.format(v.mean())
    if se and len(v) > 1:
        s += " ± " + fmt.format(v.std(ddof=1) / np.sqrt(len(v)))
    return s + ("" if len(v) >= 3 else f" ({len(v)})")


def table_scale(g):
    """1.5B (and 0.5B / 3B) from scratch, keys stated in the prompt"""
    cols = [("q15", 6), ("q15", 12), ("q15", 24), ("q05", 12), ("q3", 12)]
    head = ["方法"] + [f"{'1.5B' if m == 'q15' else '0.5B' if m == 'q05' else '3B'} N={N}" for m, N in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for mech in ORDER[1:]:
        row = [MECH_CN[mech]]
        for m, N in cols:
            rs = g.get((m, N, None, mech))
            row.append(cell(rs, "cv") if rs else "—")
        lines.append("| " + " | ".join(row) + " |")
    ref = ["无广告回报 G"] + [cell(g.get((m, N, None, "noad"), {}), "G", "{:.2f}", se=False) if g.get((m, N, None, "noad")) else "—" for m, N in cols]
    lines.append("| " + " | ".join(ref) + " |")
    return "\n".join(lines)


def table_8b(g):
    """Qwen3-8B, record information"""
    head = ["设定", "方法", "协调价值 %", "路线最优率", "3/3 声明", "2/3 声明", "≤1/3 声明", "pet 路线非持有声明", "其他非持有声明"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for N in (12, 24):
        for z in (1, 0):
            for mech in ORDER[1:]:
                rs = g.get(("q8r", N, z, mech))
                if not rs:
                    continue
                lines.append("| " + " | ".join([f"N={N}, z={z}", MECH_CN[mech], cell(rs, "cv"), cell(rs, "route_opt", "{:.2f}"),
                                                 cell(rs, "claim_rec_full", "{:.2f}"), cell(rs, "claim_rec_miss1", "{:.2f}"),
                                                 cell(rs, "claim_rec_low", "{:.2f}"),
                                                 cell(rs, "claim_not_held_pet", "{:.2f}") if z else "—",
                                                 cell(rs, "claim_not_held_off", "{:.2f}") if z else "—"]) + " |")
    return "\n".join(lines)


def main():
    g = groups({**load(os.path.join(HERE, "results", "llm_mpt")), **load(os.path.join(HERE, "results", "llm_mpt8b"))})
    print("## 1.5B / 0.5B / 3B, keys in prompt (coordination value %)\n")
    print(table_scale(g))
    print("\n## Qwen3-8B, records instead of keys\n")
    print(table_8b(g))


if __name__ == "__main__":
    main()
