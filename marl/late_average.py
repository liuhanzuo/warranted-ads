"""Robustness check for Table 1: scores averaged over the second half of training instead of the final checkpoint.

python late_average.py            second half of training
python late_average.py 0.25       last quarter (separates the level from a difference in learning speed)
The published protocol evaluates one frozen checkpoint on 20 or 30 batches. The bids keep fluctuating during training (the share of
subtasks won by a key holder moves between about 0.87 and 1.00), so a single checkpoint adds noise that more evaluation batches do
not remove. Here every method, including the no-ads reference, is averaged over the training batches of the second half; each batch
is played by the current policy before its update. Post hoc (added 2026-12-26 after the 600-step Qwen3-8B check), applied to every
column alike, no correction for multiple tests. Tests: Welch over seeds.
"""
import glob
import json
import os
import sys

import numpy as np

from long8b_check import mean, welch

HERE = os.path.dirname(os.path.abspath(__file__))
M = ("cheap_team", "cheap_local", "warrant_actor", "audit_route", "audit_all")
FRAC = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
COLS = (("0.5B N=12", "llm_mpt", "q05_N12", "q05_N12"), ("1.5B N=6", "llm_mpt", "q15_N6", "q15_N6"),
        ("1.5B N=12", "llm_mpt", "q15_N12", "q15_N12"), ("1.5B N=24", "llm_mpt", "q15_N24", "q15_N24"),
        ("3B N=12", "llm_mpt", "q3_N12", "q3_N12"), ("8B N=12 z=1", "llm_mpt8b", "q8r_N12", "q8r_N12_z1"),
        ("8B N=12 z=0", "llm_mpt8b", "q8r_N12", "q8r_N12_z0"), ("8B N=24 z=1", "llm_mpt8b", "q8r_N24", "q8r_N24_z1"),
        ("27B N=12 z=1", "llm_mpt27b", "q27r_N12", "q27r_N12_z1"), ("27B N=12 z=0", "llm_mpt27b", "q27r_N12", "q27r_N12_z0"),
        ("8B N=12 z=1, 600 steps", "llm_mpt8b", "q8r600_N12", "q8r600_N12_z1"))


def rows(d, tag, late):
    h = json.load(open(os.path.join(HERE, "results", d, tag + ".json")))["hist"]
    if not late:
        return [r for r in h if r["phase"] == "eval"]
    tr = [r for r in h if r["phase"] == "train"][1:]          # drop step 0 (before any update)
    return tr[-round(FRAC * len(tr)):]


def column(d, ref, pre, late):
    noad = [mean(rows(d, f"{ref}_noad_s{s}", late), "G") for s in range(3)]
    gn, out = np.mean(noad), {}
    for m in M:
        if all(os.path.exists(os.path.join(HERE, "results", d, f"{pre}_{m}_s{s}.json")) for s in range(3)):
            e = [rows(d, f"{pre}_{m}_s{s}", late) for s in range(3)]
            out[m] = dict(cv=[100 * (mean(x, "G") - gn) / (mean(x, "G_opt") - gn) for x in e],
                          route=[mean(x, "route_opt") for x in e], alloc=[mean(x, "alloc") for x in e])
    return out


def main():
    f = lambda v: f"{np.mean(v):.0f} ± {np.std(v, ddof=1) / 3 ** .5:.0f}".replace("-", "−")
    P = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
    tab = {(c[0], late): column(*c[1:], late) for c in COLS for late in (False, True)}
    for late, name in ((True, f"last {FRAC:.0%} of training"), (False, "final checkpoint (published)")):
        print(f"\n### {name}: coordination value %\n\n| column | " + " | ".join(M) + " | full audit vs cheap local p | actor+full vs two cheap p | two audits vs two cheap p |")
        print("|" + "---|" * (len(M) + 4))
        for c in COLS:
            t = tab[c[0], late]; g = lambda *ms: sum((t[m]["cv"] for m in ms), [])
            tests = [P(welch(t["audit_all"]["cv"], t["cheap_local"]["cv"]))]
            tests += [P(welch(g("warrant_actor", "audit_all"), g(*M[:2]))), P(welch(g(*M[3:]), g(*M[:2])))] if len(t) == 5 else ["—"] * 2
            print(f"| {c[0]} | " + " | ".join(f(t[m]["cv"]) if m in t else "—" for m in M) + " | " + " | ".join(tests) + " |")
    print(f"\n### last {FRAC:.0%} of training: route optimal / key holder acts\n\n| column | " + " | ".join(M) + " | route: two audits vs two cheap p | holder acts: same p |")
    print("|" + "---|" * (len(M) + 3))
    for c in COLS:
        t = tab[c[0], True]; g = lambda k, *ms: sum((t[m][k] for m in ms), [])
        a, b = (M[3:], M[:2]) if len(t) == 5 else (("audit_all",), ("cheap_local",))
        print(f"| {c[0]} | " + " | ".join(f"{np.mean(t[m]['route']):.2f} / {np.mean(t[m]['alloc']):.2f}" if m in t else "—" for m in M)
              + f" | {P(welch(g('route', *a), g('route', *b)))} | {P(welch(g('alloc', *a), g('alloc', *b)))} |")
    s = [np.std(tab[c[0], late][m]["cv"], ddof=1) for late in (False,) for c in COLS for m in tab[c[0], late]]
    u = [np.std(tab[c[0], True][m]["cv"], ddof=1) for c in COLS for m in tab[c[0], True]]
    print(f"\nmedian standard deviation over seeds: final checkpoint {np.median(s):.1f}, last {FRAC:.0%} of training {np.median(u):.1f} ({len(s)} cells)")


if __name__ == "__main__":
    main()
