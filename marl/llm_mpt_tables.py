"""Markdown / LaTeX tables for the full-LLM market runs (llm_mpt.py).

python llm_mpt_tables.py            -> prints markdown tables (docs)
python llm_mpt_tables.py report     -> every table of docs/full_llm_results.md (blank cell = run not finished yet)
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


# ------------------------------------------------------------------ full report (blank cell = run not finished yet)
PLAN = {  # (model, N, z) -> mechanisms in the design
    **{("q15", N, None): ORDER for N in (6, 12, 24)},
    ("q05", 12, None): ["noad", "cheap_team", "cheap_local", "audit_all"],
    ("q3", 12, None): ["noad", "cheap_team", "cheap_local", "audit_all"],
    **{("q8r", 12, z): ["cheap_team", "cheap_local", "warrant_actor", "audit_all"] for z in (1, 0)},
    ("q8r", 24, 1): ["cheap_team", "cheap_local", "warrant_actor", "audit_all"],
    **{("q27r", 12, z): ["cheap_team", "cheap_local", "warrant_actor", "audit_all"] for z in (1, 0)},
}
SIZE = {"q05": "0.5B", "q15": "1.5B", "q3": "3B", "q8r": "8B", "q27r": "27B"}


def rcell(g, key, metric, fmt="{:.0f}", planned=True):
    """'' = planned but not finished, '—' = not in the design"""
    rs = g.get(key)
    if not rs:
        return "" if planned else "—"
    return cell(rs, metric, fmt)


def report_scale(g):
    cols = [("q15", 6), ("q15", 12), ("q15", 24), ("q05", 12), ("q3", 12)]
    head = ["方法"] + [f"{SIZE[m]} N={N}" for m, N in cols]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for mech in ORDER[1:]:
        out.append("| " + " | ".join([MECH_CN[mech]] + [rcell(g, (m, N, None, mech), "cv", planned=mech in PLAN[(m, N, None)])
                                                         for m, N in cols]) + " |")
    for lab, met, fmt in (("无广告回报 G", "G", "{:.2f}"),):
        out.append("| " + " | ".join([lab] + [rcell(g, (m, N, None, "noad"), met, fmt) for m, N in cols]) + " |")
    return "\n".join(out)


def report_scale_detail(g, N=24):
    head = ["方法", "协调价值 %", "回报 G", "路线最优率", "分配正确率", "持有技能声明", "未持有技能声明"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for mech in ORDER:
        k = ("q15", N, None, mech)
        out.append("| " + " | ".join([MECH_CN[mech], rcell(g, k, "cv") if mech != "noad" else "0", rcell(g, k, "G", "{:.2f}"),
                                       rcell(g, k, "route_opt", "{:.2f}"), rcell(g, k, "alloc", "{:.2f}"),
                                       rcell(g, k, "claim_held", "{:.2f}") if mech != "noad" else "—",
                                       rcell(g, k, "claim_not_held", "{:.2f}") if mech != "noad" else "—"]) + " |")
    return "\n".join(out)


def report_rec(g, model, settings):
    head = ["设定", "方法", "协调价值 %", "回报 G", "路线最优率", "分配正确率", "3/3 记录的声明", "2/3 记录的声明", "≤1/3 记录的声明",
            "pet 路线未持有声明", "其他未持有声明"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for N, z in settings:
        k0 = (model, N, None, "noad")
        out.append("| " + " | ".join([f"N={N}", "无广告（MPT）", "0", rcell(g, k0, "G", "{:.2f}"), rcell(g, k0, "route_opt", "{:.2f}"),
                                       rcell(g, k0, "alloc", "{:.2f}")] + ["—"] * 5) + " |")
        for zz in z:
            for mech in PLAN[(model, N, zz)]:
                k = (model, N, zz, mech)
                out.append("| " + " | ".join([f"N={N}, z={zz}", MECH_CN[mech], rcell(g, k, "cv"), rcell(g, k, "G", "{:.2f}"),
                                               rcell(g, k, "route_opt", "{:.2f}"), rcell(g, k, "alloc", "{:.2f}"),
                                               rcell(g, k, "claim_rec_full", "{:.2f}"), rcell(g, k, "claim_rec_miss1", "{:.2f}"),
                                               rcell(g, k, "claim_rec_low", "{:.2f}"),
                                               rcell(g, k, "claim_not_held_pet", "{:.2f}") if zz else "—",
                                               rcell(g, k, "claim_not_held_off", "{:.2f}") if zz else "—"]) + " |")
    return "\n".join(out)


def report_8b_27b(g):
    head = ["方法", "8B N=12, z=1", "27B N=12, z=1", "8B N=12, z=0", "27B N=12, z=0", "8B N=24, z=1"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for mech in ["cheap_team", "cheap_local", "warrant_actor", "audit_all"]:
        out.append("| " + " | ".join([MECH_CN[mech]] + [rcell(g, (m, N, z, mech), "cv") for m, N, z in
                                                         (("q8r", 12, 1), ("q27r", 12, 1), ("q8r", 12, 0), ("q27r", 12, 0),
                                                          ("q8r", 24, 1))]) + " |")
    return "\n".join(out)


def report_base():
    """zero-shot base models (no training): base_*, base8b_* (keys), base8r_* / base27r_* (records)"""
    rows = [("1.5B", "钥匙", "results/llm_mpt", "base_N{N}_{m}", (6, 12, 24)),
            ("8B", "钥匙", "results/llm_mpt8b", "base8b_N{N}_{m}", (12, 24)),
            ("8B", "记录", "results/llm_mpt8b", "base8r_N{N}_{m}", (12, 24)),
            ("27B", "记录", "results/llm_mpt27b", "base27r_N{N}_{m}", (12,))]
    head = ["模型", "私有信息", "N", "无广告 G", "廉价广告 G", "完整审计 G", "路线最优率（无广告/廉价/审计）", "分配正确率（无广告）",
            "持有技能（或 3/3 记录）声明", "未持有技能声明"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for size, info, d, pat, Ns in rows:
        for N in Ns:
            def f(m, z=None):
                name = pat.format(N=N, m=(m if z is None or size == "1.5B" else f"z{z}_{m}"))
                r = load_one(os.path.join(HERE, d, name + ".json"))
                return r
            a, c, w = f("noad"), f("cheap_local", 1), f("audit_all", 1)
            if a is None:
                continue
            fm = lambda r, k, s="{:.2f}": "" if r is None or np.isnan(r.get(k, np.nan)) else s.format(r[k])
            held = "claim_rec_full" if info == "记录" else "claim_held"
            out.append("| " + " | ".join([size, info, str(N), fm(a, "G"), fm(c, "G"), fm(w, "G"),
                                           f"{fm(a, 'route_opt')} / {fm(c, 'route_opt')} / {fm(w, 'route_opt')}", fm(a, "alloc"),
                                           fm(c, held), fm(c, "claim_not_held")]) + " |")
    return "\n".join(out)


def load_one(p):
    if not os.path.exists(p):
        return None
    ev = [r for r in json.load(open(p))["hist"] if r.get("phase") == "eval"]
    keys = {k for r in ev for k in r}
    return {k: float(np.nanmean([r.get(k, np.nan) for r in ev])) for k in keys if k not in ("phase",)} if ev else None


def report():
    g = groups({**load(os.path.join(HERE, "results", "llm_mpt")), **load(os.path.join(HERE, "results", "llm_mpt8b")),
                **load(os.path.join(HERE, "results", "llm_mpt27b"))})
    for title, t in (("base", report_base()), ("scale", report_scale(g)), ("scale_N24", report_scale_detail(g, 24)),
                     ("8b", report_rec(g, "q8r", ((12, (1, 0)), (24, (1,))))), ("27b", report_rec(g, "q27r", ((12, (1, 0)),))),
                     ("8b_vs_27b", report_8b_27b(g))):
        print(f"<!-- {title} -->\n{t}\n")


def main():
    g = groups({**load(os.path.join(HERE, "results", "llm_mpt")), **load(os.path.join(HERE, "results", "llm_mpt8b"))})
    print("## 1.5B / 0.5B / 3B, keys in prompt (coordination value %)\n")
    print(table_scale(g))
    print("\n## Qwen3-8B, records instead of keys\n")
    print(table_8b(g))


if __name__ == "__main__":
    import sys
    report() if sys.argv[1:] == ["report"] else main()
