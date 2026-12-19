"""E2: hold-up in a two-step bucket brigade.

Step 1: upstream agent U (the only one who can do step 1) picks effort e in {0, 0.5, 1}. Effort
costs c*e (real cost, counted in team welfare), pays a small immediate reward a*e, and raises the
downstream success probability p2 = p0 + g*e.
Step 2: downstream agent D (optionally competing with an identical C) bids a revenue share b and acts.
  v2 = p2 * R2,  D's credit = (1 - price) * v2 - rho  [- kappa * price * (1 - p2) under WBB]
  v1 = a*e + price * v2,  U's credit = (1 - bU) * v1 - rho - c*e   (bU = 0.2; U is the first actor,
  so its own pass-back is discarded as in MPT)
Team welfare G = a*e + p2*R2 - c*e.
Objective of each agent: lambda * G + (1 - lambda) * own credit.
Learning: Hedge on exact expected utilities against the others' current mixed strategies; metrics are
the time average over the last quarter of iterations.

Selfish (lambda = 0) analytic threshold with the defaults: U exerts effort iff
  (1 - bU) * (a + price * g * R2) > c   <=>   price > (c / (1 - bU) - a) / (g * R2) = 0.375
"""
import itertools
import json
import os

import numpy as np

LEVELS = np.array([0.2, 0.4, 0.6, 0.8])  # D must act on step 2, so no pass level here
EFFORTS = np.array([0.0, 0.5, 1.0])


def softmax(w, eta):
    z = eta * (w - w.max())
    e = np.exp(z)
    return e / e.sum()


def run(mech, lam, R2=1.0, p0=0.2, g=0.7, a=0.05, c=0.25, rho=0.05, bU=0.2, kappa=1.0,
        iters=3000, eta=2.0, reserve=0.0):
    compete = mech.startswith("compete")
    second_price = mech.endswith("SP")
    wbb = "WBB" in mech
    nD = 2 if compete else 1
    wU = np.zeros(len(EFFORTS))
    wD = np.zeros((nD, len(LEVELS)))
    hist = []

    def outcome(e, bids):
        """Expected quantities given effort e and the downstream bids (array of length nD)."""
        p2 = p0 + g * e
        v2 = p2 * R2
        top = bids.max()
        winners = np.flatnonzero(bids >= top - 1e-12)
        wprob = np.zeros(nD)
        wprob[winners] = 1.0 / len(winners)
        if second_price and nD > 1:
            others = [np.delete(bids, j).max() for j in range(nD)]
            price_j = np.array([max(min(o, bids[j]), LEVELS[0]) for j, o in enumerate(others)])
        else:
            price_j = bids.copy()
        price_j = np.maximum(price_j, reserve)
        price = (wprob * price_j).sum()
        creditD = wprob * ((1 - price_j) * v2 - rho - (kappa * price_j * (1 - p2) if wbb else 0.0))
        v1 = a * e + price * v2
        creditU = (1 - bU) * v1 - rho - c * e
        G = a * e + v2 - c * e
        return G, creditU, creditD, price

    for it in range(iters):
        pU = softmax(wU, eta)
        pD = np.array([softmax(wD[j], eta) for j in range(nD)])
        # enumerate the joint distribution (small)
        uU = np.zeros(len(EFFORTS))
        uD = np.zeros((nD, len(LEVELS)))
        stats = np.zeros(3)  # E[e], E[price], E[G]
        for combo in itertools.product(range(len(LEVELS)), repeat=nD):
            bids = LEVELS[list(combo)]
            pb = np.prod([pD[j, combo[j]] for j in range(nD)])
            for ei, e in enumerate(EFFORTS):
                G, cU, cD, price = outcome(e, bids)
                uU[ei] += pb * (lam * G + (1 - lam) * cU)
                stats += pU[ei] * pb * np.array([e, price, G])
                # combo doubles as "own level li = combo[j], others = combo[-j]" for each D agent j
                for j in range(nD):
                    po = np.prod([pD[k, combo[k]] for k in range(nD) if k != j])
                    uD[j, combo[j]] += po * pU[ei] * (lam * G + (1 - lam) * cD[j])
        wU += uU
        wD += uD
        if it >= iters * 3 // 4:
            hist.append(stats)
    h = np.mean(hist, axis=0)
    return {"effort": float(h[0]), "price": float(h[1]), "G": float(h[2]),
            "G_eff": a * 1 + (p0 + g) * R2 - c * 1}


def main():
    mechs = [("M0_mono", {}), ("reserve_0.4", {"reserve": 0.4}), ("reserve_0.6", {"reserve": 0.6}),
             ("WBB_mono", {}), ("compete_FP", {}), ("compete_SP", {}), ("compete_WBB", {})]
    rows = []
    for (name, kw), lam in itertools.product(mechs, (1.0, 0.5, 0.0)):
        mech = name if not name.startswith("reserve") else "M0_mono"
        r = run(mech, lam, **kw)
        r.update({"mech": name, "lam": lam})
        rows.append(r)
        print(f"{name:12s} lam={lam:.1f}  effort={r['effort']:.2f}  price(upstream share)={r['price']:.2f}  "
              f"G={r['G']:.3f} (efficient {r['G_eff']:.3f})", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/e2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
