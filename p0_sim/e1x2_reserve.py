"""Joint check E1 x E2: does a reserve share (needed against hold-up, E2: r >= r* = 0.375) break sorting (E1)?
Patches the E1 pricing so the winner always passes back at least `reserve`."""
import json
import numpy as np
import e1_sorting as E

_orig = E.winner_probs_and_price
RES = {"r": 0.0}

def patched(bids, P, Q, mech):
    wprob, price = _orig(bids, P, Q, mech)
    return wprob, np.maximum(price, RES["r"])

E.winner_probs_and_price = patched
rows = []
for mech in ("M0", "WBB"):
    for beta in (0.0, 0.1, 0.2):
        for r in (0.0, 0.4, 0.6):
            RES["r"] = r
            rs = [E.run(mech, 0.0, beta, rho=0.05, kappa=1.0, seed=s) for s in range(3)]
            m = {k: float(np.mean([x[k] for x in rs])) for k in ("eff", "spearman", "price")}
            m.update({"mech": mech, "beta": beta, "reserve": r}); rows.append(m)
            print(f"{mech:3s} lam=0 beta={beta:.1f} reserve={r:.1f}  eff={m['eff']:.3f} sp={m['spearman']:.2f} price={m['price']:.2f}", flush=True)
json.dump(rows, open("results/e1x2_reserve.json", "w"), indent=1)
