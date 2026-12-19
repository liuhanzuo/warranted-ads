"""Every number and table in the paper, computed from results/*.json.
Writes ../paper/numbers.json and ../paper/tables/*.tex. Protocol: for each (group, method) the learning rate
with the best mean final return over seeds is selected; 'final' = mean over the last 10 evaluations;
± = standard error over seeds."""
import collections
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(ROOT, "..", "paper")
os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
MECH_RE = r"(audit_q0\.2|audit_all|warrant_actor|warrant_audit|cheap_team|team_cb|team_audit|cheap_local|cheap_mix|dr|noad|oracle_route)"
NAME = re.compile(rf"(.+?)_{MECH_RE}_lr([\d.]+)_s(\d+)$")
LABEL = {"noad": "No ads (MPT)", "oracle_route": "Oracle route", "cheap_team": "Cheap ads, team signal",
         "team_cb": "Cheap ads, team + central baseline", "dr": "Cheap ads, difference rewards",
         "cheap_local": "Cheap ads, local credit", "warrant_actor": "Warranted ads, actor-only",
         "warrant_audit": "Warranted ads, route-scoped audit ($q{=}1$)", "audit_q0.2": "Warranted ads, route-scoped audit ($q{=}0.2$)",
         "team_audit": "Team signal + audited warranty ($q{=}0.2$)",
         "audit_all": "Warranted ads, full audit ($q{=}0.2$)"}


def load(*sweeps):
    runs = collections.defaultdict(list)
    for sweep in sweeps:
      for f in sorted(glob.glob(os.path.join(ROOT, "results", sweep, "*.json"))):
          m = NAME.match(os.path.basename(f)[:-5])
          if m:
              runs[(m.group(1), m.group(2), float(m.group(3)))].append(json.load(open(f))["hist"])
    return runs


def final(h, key="G", n=10):
    return float(np.mean([e[key] for e in h[-n:]]))


def best(runs, grp, mech):
    c = {lr: hs for (g, m, lr), hs in runs.items() if g == grp and m == mech}
    if not c:
        return None, None
    lr = max(c, key=lambda l: np.mean([final(h) for h in c[l]]))
    return lr, c[lr]


def stat(vals):
    v = np.asarray(vals, float)
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, "n": int(len(v))}


def summarize(runs, grp, mech, keys=("G", "route_opt", "alloc", "claim_held", "claim_not_held")):
    lr, hs = best(runs, grp, mech)
    if hs is None:
        return None
    out = {"lr": lr}
    for k in keys:
        if k in hs[0][-1]:
            out[k] = stat([final(h, k) for h in hs])
    return out


def norm(runs, grp, mech, ref_runs=None, ref_grp=None):
    ref_runs = ref_runs or runs; ref_grp = ref_grp or grp
    _, lo = best(ref_runs, ref_grp, "noad"); _, hi = best(ref_runs, ref_grp, "oracle_route"); _, hs = best(runs, grp, mech)
    if lo is None or hi is None or hs is None:
        return None
    g0 = np.mean([final(h) for h in lo]); g1 = np.mean([final(h) for h in hi])
    return stat([(final(h) - g0) / (g1 - g0) for h in hs])


def fmt(s, d=2, pct=False):
    if s is None:
        return "--"
    m, e = (100 * s["mean"], 100 * s["se"]) if pct else (s["mean"], s["se"])
    return f"{m:.{0 if pct else d}f}{{\\scriptsize$\\pm${e:.{0 if pct else d}f}}}"


def bold_best(cells, vals):
    if not vals or all(v is None for v in vals):
        return cells
    vmax = max(v for v in vals if v is not None)
    return [f"\\textbf{{{c}}}" if v is not None and v >= vmax - 0.02 else c for c, v in zip(cells, vals)]


NUM = {}


def main_table():
    runs = load("main", "main48", "teamaudit", "auditall")
    Ns = (3, 6, 12, 24, 48); mechs = ["cheap_team", "team_cb", "dr", "cheap_local", "warrant_actor", "warrant_audit", "audit_q0.2", "audit_all", "team_audit"]
    NUM["main"] = {}
    for env in ("relay", "chain"):
        for N in Ns:
            g = f"{env}N{N}"
            NUM["main"][g] = {m: summarize(runs, g, m) for m in mechs + ["noad", "oracle_route"]}
            for m in mechs:
                if NUM["main"][g][m]:
                    NUM["main"][g][m]["norm"] = norm(runs, g, m)
    rows = []
    cols = [(e, N) for e in ("relay", "chain") for N in Ns]
    best_by_col = {}
    for e, N in cols:
        vals = [(NUM["main"][f"{e}N{N}"].get(m) or {}).get("norm") for m in mechs]
        best_by_col[(e, N)] = max((v["mean"] for v in vals if v), default=None)
    for m in mechs:
        cells = []
        for e, N in cols:
            s = (NUM["main"][f"{e}N{N}"].get(m) or {}).get("norm")
            c = fmt(s, pct=True)
            if s and round(100 * s["mean"]) >= 97:          # bold: displayed value at least 97% of the oracle's
                c = f"\\textbf{{{c}}}"
            cells.append(c)
        rows.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    ref = []
    for m in ("noad", "oracle_route"):
        ref.append(f"{LABEL[m]} (return $G$) & " + " & ".join(fmt((NUM['main'][f'{e}N{N}'].get(m) or {}).get('G')) for e, N in cols) + r" \\")
    nN = len(Ns)
    tex = (r"\begin{tabular}{l" + "c" * (2 * nN) + "}\n\\toprule\n"
           rf"& \multicolumn{{{nN}}}{{c}}{{Relay}} & \multicolumn{{{nN}}}{{c}}{{Chain (retries)}} \\" "\n"
           rf"\cmidrule(lr){{2-{nN + 1}}}\cmidrule(lr){{{nN + 2}-{2 * nN + 1}}}" "\n"
           r"Method & " + " & ".join(f"$N{{=}}{N}$" for _ in range(2) for N in Ns) + r" \\" "\n\\midrule\n"
           + "\n".join(rows) + "\n\\midrule\n" + "\n".join(ref) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "main.tex"), "w").write(tex)


def drift_table():
    runs = load("drift", "auditall"); ref = load("main")
    mechs = ["cheap_team", "team_cb", "dr", "cheap_local", "warrant_actor", "audit_q0.2", "audit_all"]
    NUM["drift"] = {}
    for env in ("relay", "chain"):
        for N in (6, 12, 24):
            for z in (0.0, 0.5):
                g = f"{env}N{N}z{z}"
                NUM["drift"][g] = {}
                for m in mechs:
                    s = summarize(runs, g, m)
                    if s:
                        s["norm"] = norm(runs, g, m, ref, f"{env}N{N}")
                        lr, hs = best(runs, g, m)
                        s["claim_not_held_init"] = stat([h[0]["claim_not_held"] for h in hs])
                    NUM["drift"][g][m] = s
    rows = []
    for m in mechs:
        cells = []
        for env in ("relay", "chain"):
            for N in (6, 12, 24):
                s = NUM["drift"][f"{env}N{N}z0.0"].get(m)
                cells.append(fmt(s["norm"], pct=True) + " / " + f"{s['claim_not_held']['mean']:.2f}" if s else "--")
        rows.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    tex = (r"\begin{tabular}{l" + "c" * 6 + "}\n\\toprule\n"
           r"& \multicolumn{3}{c}{Relay} & \multicolumn{3}{c}{Chain} \\" "\n"
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
           r"Method & $N{=}6$ & $N{=}12$ & $N{=}24$ & $N{=}6$ & $N{=}12$ & $N{=}24$ \\" "\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "drift.tex"), "w").write(tex)


def pet_numbers():
    runs = load("pet", "auditall")
    NUM["pet"] = {}
    for N in (6, 12):
        for init in ("uniform", "honest"):
            for z in (0.0, 0.25, 0.5, 1.0, 2.0):
                g = f"N{N}{init}z{z}"
                NUM["pet"][g] = {m: summarize(runs, g, m) for m in
                                 ("cheap_team", "cheap_local", "warrant_actor", "audit_q0.2", "warrant_audit", "audit_all")}


def localmkt_table():
    runs = load("localmkt")
    NUM["localmkt"] = {}
    for (g, m, lr) in list(runs):
        pass
    groups = sorted({(g, m) for (g, m, lr) in runs})
    for g, m in groups:
        NUM["localmkt"][f"{g}|{m}"] = summarize(runs, g, m)
    rows = []
    for bond in (0.0, 0.5, 1.0, 2.0, 4.0):
        for ad in ("cheap_local", "audit_q0.2"):
            cells = []
            for N in (3, 6, 12):
                s = NUM["localmkt"].get(f"N{N}bond{bond}|{ad}")
                cells.append(f"{fmt(s['G'])} & {s['alloc']['mean']:.2f}" if s else "-- & --")
            rows.append(f"{bond:g} & {LABEL[ad]} & " + " & ".join(cells) + r" \\")
    for key, lab in (("bond2res0.4|audit_q0.2", "2 + reserve 0.4 & " + LABEL["audit_q0.2"]),
                     ("teambids|cheap_team", "team-trained bids & " + LABEL["cheap_team"])):
        cells = []
        for N in (3, 6, 12):
            s = NUM["localmkt"].get(f"N{N}{key}")
            cells.append(f"{fmt(s['G'])} & {s['alloc']['mean']:.2f}" if s else "-- & --")
        rows.append(lab + " & " + " & ".join(cells) + r" \\")
    tex = (r"\begin{tabular}{llcccccc}" "\n\\toprule\n"
           r"& & \multicolumn{2}{c}{$N{=}3$} & \multicolumn{2}{c}{$N{=}6$} & \multicolumn{2}{c}{$N{=}12$} \\" "\n"
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n"
           r"Bid bond $\kappa_b$ & Ads & $G$ & alloc & $G$ & alloc & $G$ & alloc \\" "\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "localmkt.tex"), "w").write(tex)


def ablation_table():
    runs = load("ablation")
    NUM["ablation"] = {}
    for (g, m, lr) in runs:
        if not g.startswith("petz"):
            NUM["ablation"][g] = summarize(runs, g, m)
    def cell(g):
        s = NUM["ablation"].get(g)
        return fmt(s["G"], 3) if s else "--"
    kap = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0); qs = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
    tex = (r"\begin{tabular}{l" + "c" * 6 + "}\n\\toprule\n"
           r"stake $\kappa$ & " + " & ".join(f"{k:g}" for k in kap) + r" \\" "\n"
           r"$G$ & " + " & ".join(cell(f"kappa{k}") for k in kap) + r" \\" "\n\\midrule\n"
           r"audit rate $q$ & " + " & ".join(f"{q:g}" for q in qs) + r" \\" "\n"
           r"$G$ & " + " & ".join(cell(f"q{q}") for q in qs) + r" \\" "\n\\midrule\n"
           r"\multicolumn{3}{l}{scoring: centered Brier / plain Brier} & \multicolumn{4}{l}{" + cell("centered") + " / " + cell("brier") + r"} \\" "\n"
           r"\multicolumn{3}{l}{chain: warranty in action signal / not} & \multicolumn{4}{l}{" + cell("chainPayAct") + " / " + cell("chainNoPayAct") + r"} \\" "\n"
           "\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "ablation.tex"), "w").write(tex)


def shared_table():
    runs = load("shared")
    mechs = ["cheap_team", "team_cb", "cheap_local", "warrant_actor", "audit_q0.2"]
    NUM["shared"] = {}
    for N in (6, 12, 24):
        g = f"sharedN{N}"
        NUM["shared"][g] = {m: summarize(runs, g, m) for m in mechs + ["noad", "oracle_route"]}
        for m in mechs:
            if NUM["shared"][g][m]:
                NUM["shared"][g][m]["norm"] = norm(runs, g, m)
    rows = [f"{LABEL[m]} & " + " & ".join(fmt((NUM['shared'][f'sharedN{N}'].get(m) or {}).get('norm'), pct=True) for N in (6, 12, 24)) + r" \\"
            for m in mechs]
    tex = ("\\begin{tabular}{lccc}\n\\toprule\nMethod (shared parameters) & $N{=}6$ & $N{=}12$ & $N{=}24$ \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "shared.tex"), "w").write(tex)


def routes10_table():
    runs = load("routes10")
    mechs = ["cheap_team", "team_cb", "cheap_local", "warrant_actor", "audit_q0.2", "team_audit"]
    NUM["routes10"] = {}
    for N in (6, 12, 24):
        g = f"r10N{N}"
        NUM["routes10"][g] = {m: summarize(runs, g, m) for m in mechs + ["noad", "oracle_route"]}
        for m in mechs:
            if NUM["routes10"][g][m]:
                NUM["routes10"][g][m]["norm"] = norm(runs, g, m)
    rows = [f"{LABEL[m]} & " + " & ".join(fmt((NUM['routes10'][f'r10N{N}'].get(m) or {}).get('norm'), pct=True) for N in (6, 12, 24)) + r" \\"
            for m in mechs]
    ref = [f"{LABEL[m]} (return $G$) & " + " & ".join(fmt((NUM['routes10'][f'r10N{N}'].get(m) or {}).get('G')) for N in (6, 12, 24)) + r" \\"
           for m in ("noad", "oracle_route")]
    tex = ("\\begin{tabular}{lccc}\n\\toprule\nMethod ($K{=}10$, 8 random routes) & $N{=}6$ & $N{=}12$ & $N{=}24$ \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\midrule\n" + "\n".join(ref) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "routes10.tex"), "w").write(tex)


def long48_table():
    runs = load("long48")
    mechs = ["cheap_team", "team_cb", "warrant_actor", "audit_q0.2", "audit_all", "team_audit"]
    NUM["long48"] = {}
    for env in ("relay", "chain"):
        g = f"{env}N48L"
        NUM["long48"][g] = {m: summarize(runs, g, m) for m in mechs + ["noad", "oracle_route"]}
        for m in mechs:
            if NUM["long48"][g][m]:
                NUM["long48"][g][m]["norm"] = norm(runs, g, m)
    rows = [f"{LABEL[m]} & " + " & ".join(fmt((NUM['long48'][f'{e}N48L'].get(m) or {}).get('norm'), pct=True) for e in ("relay", "chain")) + r" \\"
            for m in mechs]
    tex = ("\\begin{tabular}{lcc}\n\\toprule\nMethod ($N{=}48$, 18{,}000 iterations) & Relay & Chain \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "long48.tex"), "w").write(tex)


def petkappa_numbers():
    runs = load("petkappa", "auditall")
    NUM["petkappa"] = {f"{m}|z{z}k{k}": summarize(runs, f"N12z{z}k{k}", m)
                       for m in ("audit_q0.2", "audit_all") for z in (1.0, 2.0, 4.0) for k in (0.5, 1.0, 2.0, 4.0, 8.0)}


def lowinit_table():
    runs = load("lowinit"); ref = load("main", "main48")
    mechs = ["cheap_team", "team_cb", "dr", "cheap_local", "warrant_actor", "audit_q0.2", "audit_all"]
    NUM["lowinit"] = {}
    cols = [(e, N) for e in ("relay", "chain") for N in (12, 24, 48)]
    for e, N in cols:
        g = f"{e}N{N}low"
        NUM["lowinit"][g] = {}
        for m in mechs:
            s = summarize(runs, g, m)
            if s:
                s["norm"] = norm(runs, g, m, ref_runs=ref, ref_grp=f"{e}N{N}")
                NUM["lowinit"][g][m] = s
    rows = []
    for m in mechs:
        cells = []
        for e, N in cols:
            s = NUM["lowinit"][f"{e}N{N}low"].get(m)
            cells.append("--" if not s else f"{fmt(s['norm'], pct=True)} / {s['claim_not_held']['mean']:.2f}")
        rows.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    tex = ("\\begin{tabular}{lcccccc}\n\\toprule\n& \\multicolumn{3}{c}{Relay} & \\multicolumn{3}{c}{Chain} \\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nMethod & $N{=}12$ & $N{=}24$ & $N{=}48$ & $N{=}12$ & $N{=}24$ & $N{=}48$ \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "lowinit.tex"), "w").write(tex)


def perclaim_table():
    """Each claim credited with its own settlement vs. the agent's total signal for every claim (main runs)."""
    runs = load("perclaim"); ref = load("main", "main48", "teamaudit", "auditall")
    if not runs:
        return
    mechs = ["warrant_actor", "audit_q0.2", "audit_all", "team_audit"]
    cols = [(e, N) for e in ("relay", "chain") for N in (12, 24, 48)]
    NUM["perclaim"] = {}
    rows = []
    for m in mechs:
        for variant in ("total", "perclaim"):
            cells = []
            for e, N in cols:
                g = f"{e}N{N}" + ("pc" if variant == "perclaim" else "")
                R = runs if variant == "perclaim" else ref
                s = summarize(R, g, m)
                if s:
                    s["norm"] = norm(R, g, m, ref_runs=ref, ref_grp=f"{e}N{N}")
                    NUM["perclaim"].setdefault(g, {})[m] = s
                cells.append("--" if not s or not s.get("norm") else
                             f"{fmt(s['norm'], pct=True)} / {s['claim_not_held']['mean']:.2f}")
            lab = LABEL[m] if variant == "total" else "\\quad per-claim credit"
            rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    tex = ("\\begin{tabular}{lcccccc}\n\\toprule\n& \\multicolumn{3}{c}{Relay} & \\multicolumn{3}{c}{Chain} \\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nMethod & $N{=}12$ & $N{=}24$ & $N{=}48$ & $N{=}12$ & $N{=}24$ & $N{=}48$ \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "perclaim.tex"), "w").write(tex)


def brier_table():
    runs = load("brier"); ref = load("main", "main48"); pet = load("pet")
    NUM["brier"] = {}
    rows = []
    for e, N in [(e, N) for e in ("relay", "chain") for N in (24, 48)]:
        g = f"{e}N{N}brier"; NUM["brier"][g] = {}
        cells = []
        for m in ("warrant_actor", "audit_q0.2"):
            s = summarize(runs, g, m); s["norm"] = norm(runs, g, m, ref_runs=ref, ref_grp=f"{e}N{N}")
            c = summarize(ref, f"{e}N{N}", m); c["norm"] = norm(ref, f"{e}N{N}", m)
            NUM["brier"][g][m] = {"brier": s, "centered": c}
            cells += [fmt(c["norm"], pct=True), fmt(s["norm"], pct=True)]
        rows.append(f"{e.capitalize()}, $N{{=}}{N}$ & " + " & ".join(cells) + r" \\")
    for z in (0.25, 1.0):
        g = f"N12uniformz{z}brier"
        s = summarize(runs, g, "warrant_actor"); s["norm"] = norm(runs, g, "warrant_actor", ref_runs=ref, ref_grp="relayN12")
        c = summarize(pet, f"N12uniformz{z}", "warrant_actor"); c["norm"] = norm(pet, f"N12uniformz{z}", "warrant_actor", ref_runs=ref, ref_grp="relayN12")
        NUM["brier"][g] = {"warrant_actor": {"brier": s, "centered": c}}
        rows.append(f"Relay, $N{{=}}12$, bonus $z{{=}}{z:g}$ & {fmt(c['norm'], pct=True)} & {fmt(s['norm'], pct=True)} & -- & -- \\\\")
    tex = ("\\begin{tabular}{lcccc}\n\\toprule\n& \\multicolumn{2}{c}{Actor-only} & \\multicolumn{2}{c}{Route-scoped audit ($q{=}0.2$)} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nSetting & centered & plain Brier & centered & plain Brier \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAPER, "tables", "brier.tex"), "w").write(tex)


def petfine_numbers():
    runs = load("petfine"); ref = load("main")
    NUM["petfine"] = {}
    rs = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 2.0)
    for z in (0.5, 1.0, 2.0, 4.0, 8.0):
        vals = []
        for r in rs:
            v = norm(runs, f"N12z{z}r{r}", "audit_all", ref_runs=ref, ref_grp="relayN12")
            NUM["petfine"][f"z{z}r{r}"] = v; vals.append(v["mean"])
        k90 = None
        for a, b, va, vb in zip(rs[:-1], rs[1:], vals[:-1], vals[1:]):
            if va < 0.9 <= vb:
                k90 = z * (a + (0.9 - va) * (b - a) / (vb - va)); break
        NUM["petfine"][f"kappa90_z{z}"] = k90


if __name__ == "__main__":
    for f in (main_table, drift_table, pet_numbers, localmkt_table, ablation_table, petkappa_numbers, shared_table, routes10_table, long48_table, lowinit_table, perclaim_table, brier_table, petfine_numbers):
        try:
            f()
        except Exception as e:  # partial results while sweeps run
            print("skip", f.__name__, repr(e))
    json.dump(NUM, open(os.path.join(PAPER, "numbers.json"), "w"), indent=1)
    print("wrote", os.path.abspath(os.path.join(PAPER, "numbers.json")))
