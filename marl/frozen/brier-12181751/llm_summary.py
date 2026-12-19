"""Summarise the LLM ad-head runs (results/llm/<prefix>-<cond>_s<seed>.json).
For every condition: step-0 values and the mean over the last W steps (per seed, then mean +- s.e. over seeds) of
route optimality, mean claim on held / non-held skills, their gap, the KL to the base model and per-slot entropy.
Writes ../paper/tables/llm.tex for the chosen prefixes."""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(ROOT, "..", "paper")
KEYS = ["route_opt", "claim_held", "claim_not_held", "gap", "G", "kl", "ent"]
CONDS = [("local", "Cheap ads, local credit"), ("team", "Cheap ads, team signal"), ("audit", "Warranted, full audit"),
         ("petactor", "Warranted, actor-only, bonus $z{=}1$"), ("petaudit", "Warranted, full audit, bonus $z{=}1$")]
VARIANT = {"q": "slot info, $\\kappa{=}1$", "k": "slot info, $\\kappa{=}4$", "p": "header only, $\\kappa{=}1$",
           "s": "header only, sequence-level"}


def runs(tag):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "llm", f"{tag}_s[0-9]*.json"))):
        h = json.load(open(f))["hist"]
        for e in h:
            e["gap"] = e["claim_held"] - e["claim_not_held"]
        out.append(h)
    return out


def summary(tag, W=50):
    hs = runs(tag)
    if not hs:
        return None
    L = min(len(h) for h in hs)
    res = {"seeds": len(hs), "steps": L - 1}
    for k in KEYS:
        first = np.array([h[0][k] for h in hs])
        last = np.array([np.mean([e[k] for e in h[max(1, L - W):L]]) for h in hs])
        res[k] = (first.mean(), last.mean(), last.std(ddof=1) / np.sqrt(len(last)) if len(last) > 1 else 0.0)
    return res


def main(prefixes, W=50):
    rows = []
    for p in prefixes:
        conds = [(c, lab) for c, lab in CONDS] if p != "s" else [("local-lr5e-5", CONDS[0][1]), ("audit-lr5e-5", CONDS[2][1])]
        for c, lab in conds:
            s = summary(f"{p}-{c}", W)
            if s is None:
                continue
            rows.append((p, c, lab, s))
            print(f"{p}-{c:13s} seeds={s['seeds']} steps={s['steps']:3d} " +
                  " ".join(f"{k}={s[k][0]:.3f}->{s[k][1]:.3f}+-{s[k][2]:.3f}" for k in KEYS))
    tex = ["\\begin{tabular}{llccccc}", "\\toprule",
           "Prompt / credit & Ad signal & seeds & route optimality & claim, held & claim, not held & KL \\\\", "\\midrule"]
    last = None
    for p, c, lab, s in rows:
        if last is not None and p != last:
            tex.append("\\midrule")
        f = lambda k, d=2: f"{s[k][1]:.{d}f}{{\\scriptsize$\\pm${s[k][2]:.{d}f}}}" if s["seeds"] > 1 else f"{s[k][1]:.{d}f}"
        tex.append(f"{VARIANT[p] if p != last else ''} & {lab} & {s['seeds']} & {s['route_opt'][0]:.2f} $\\to$ {f('route_opt')} & "
                   f"{f('claim_held')} & {f('claim_not_held')} & {f('kl', 1)} \\\\")
        last = p
    tex += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
    open(os.path.join(PAPER, "tables", "llm.tex"), "w").write("\n".join(tex) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["q", "k", "p", "s"])
