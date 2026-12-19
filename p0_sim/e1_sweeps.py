"""E1 follow-up sweeps (selfish agents, lambda = 0, rent rho = 0.05):
  (a) WBB bond size kappa -> where does capability sorting come back?
  (b) AAR audit noise sigma_q -> how good must the platform's audit be?
"""
import json
import os

import numpy as np

from e1_sorting import run

SEEDS = 3
rows = []
for beta in (0.1, 0.2):
    for kappa in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
        rs = [run("WBB", 0.0, beta, rho=0.05, kappa=kappa, seed=s) for s in range(SEEDS)]
        row = {"sweep": "WBB_kappa", "beta": beta, "kappa": kappa,
               "eff": float(np.mean([r["eff"] for r in rs])),
               "spearman": float(np.mean([r["spearman"] for r in rs])),
               "price": float(np.mean([r["price"] for r in rs])),
               "bid_by_bin": np.mean([r["bid_by_bin"] for r in rs], axis=0).round(3).tolist()}
        rows.append(row)
        print(row, flush=True)
for beta in (0.0, 0.2):
    for sq in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
        rs = [run("AAR", 0.0, beta, rho=0.05, sigma_q=sq, seed=s) for s in range(SEEDS)]
        row = {"sweep": "AAR_sigma", "beta": beta, "sigma_q": sq,
               "eff": float(np.mean([r["eff"] for r in rs])),
               "spearman": float(np.mean([r["spearman"] for r in rs])),
               "price": float(np.mean([r["price"] for r in rs])),
               "eff_rand": float(np.mean([r["eff_rand"] for r in rs]))}
        rows.append(row)
        print(row, flush=True)
os.makedirs("results", exist_ok=True)
json.dump(rows, open("results/e1_sweeps.json", "w"), indent=1)
