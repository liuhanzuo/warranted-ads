"""Summarise llm_mpt runs: final evaluation (no updates, 20 batches) averaged per run, then mean +- sd over seeds.

python llm_mpt_summary.py [results_dir]
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

KEYS = ["G", "G_opt", "route_opt", "alloc", "act_acc_key", "bid_pos_held", "bid_pos_not", "claim_held",
        "claim_not_held", "pay", "claim_rec_full", "claim_rec_miss1", "claim_rec_low", "claim_not_held_pet",
        "claim_not_held_off", "kl_ad"]


def final(path):
    h = json.load(open(path))["hist"]
    ev = [r for r in h if r.get("phase") == "eval"]
    if not ev:
        return None
    out = {k: float(np.nanmean([r.get(k, np.nan) for r in ev])) for k in KEYS}
    tr = [r for r in h if r.get("phase") == "train"]
    out["kl_ad"] = float(np.mean([r.get("kl_ad", 0.0) for r in tr[-10:]])) if tr else 0.0   # KL at the end of training
    out["gap"] = out["G_opt"] - out["G"]
    out["min"] = h[-1]["sec"] / 60
    return out


def main(d):
    groups = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        tag = os.path.basename(p)[:-5]
        f = final(p)
        if f is None:
            continue
        g = re.sub(r"_s\d+$", "", tag)
        groups[g].append(f)
    # coordination value: (G - G_noad) / (G_opt - G_noad), G_noad = trained MPT without ads at the same model and N
    ref = {}
    for g, rs in groups.items():
        m = re.match(r"(q\d+r?)_N(\d+)_noad$", g)
        if m:
            ref[(m.group(1), m.group(2))] = np.mean([r["G"] for r in rs])
    for g, rs in groups.items():
        m = re.match(r"(q\d+r?)_N(\d+)_", g)
        key = (m.group(1), m.group(2)) if m else None
        for r in rs:
            r["cv"] = 100 * (r["G"] - ref[key]) / (r["G_opt"] - ref[key]) if key in ref else np.nan
    cols = ["cv", "G", "G_opt", "route_opt", "alloc", "bid_pos_held", "bid_pos_not", "claim_held", "claim_not_held"]
    if any(not np.isnan(r["claim_rec_miss1"]) for rs in groups.values() for r in rs):
        cols += ["claim_rec_full", "claim_rec_miss1", "claim_rec_low"]
    if any(not np.isnan(r["claim_not_held_pet"]) for rs in groups.values() for r in rs):
        cols += ["claim_not_held_pet", "claim_not_held_off"]
    cols += ["kl_ad"]
    print(f"{'group':32s} n " + " ".join(f"{c[:11]:>11s}" for c in cols) + "   min")
    for g in sorted(groups):
        rs = groups[g]
        cells = []
        for c in cols:
            v = np.array([r[c] for r in rs])
            cells.append(f"{np.nanmean(v):6.3f}" + (f"±{np.nanstd(v):.2f}" if len(v) > 1 else "     "))
        print(f"{g:32s} {len(rs)} " + " ".join(f"{x:>11s}" for x in cells) + f" {np.mean([r['min'] for r in rs]):5.1f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "llm_mpt"))
