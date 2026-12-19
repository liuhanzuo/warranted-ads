"""E1: do learned revenue-share bids sort agents by capability?

One contested MPT turn, repeated. N agents each draw a private success probability p_i ~ U(0,1)
and bid on MPT's grid {0, .2, .4, .6, .8} (0 = pass; if everyone passes the auction reopens at the
0.2 floor with a uniformly random winner, as in the MPT repo). The winner acts and succeeds with
probability p_w.

Winner's credit (expected over its success), MPT-style:
    (1 - price) * p_w * R  +  beta  -  rho  [-  kappa * price * (1 - p_w)   for WBB]
  price  = share passed back to the previous actor (the revenue-share "payment")
  rho    = participation rent (0.05 in the repo)
  beta   = private benefit of acting that is NOT inside the share (e.g. the training data /
           experience the winner gets). This is the knob the warranty-bond run's derivation says
           flips sorting when beta > rho.
Team value of the turn: G = p_w * R.
Agent i's objective: lambda * G + (1 - lambda) * credit_i (credit_i = 0 when it loses).

Learning: every agent runs Hedge (multiplicative weights) over bid levels, separately for each of
`bins` buckets of its own p. Feedback is full-information counterfactual expected utility of every
bid level against the other agents' realised bids -- the toy analogue of MPT's counterfactual
branches. Metrics are averaged over the last `eval_frac` of iterations.

Mechanisms
  M0   MPT as released: highest bid wins, price = own bid (first-price share).
  SP   second-price share: price = max(second-highest bid, 0.2 floor).
  WBB  warranty-backed bids: first-price share + bond kappa * price forfeited on failure.
  AAR  audited ad rank: rank by bid * q, q = p + N(0, sigma_q) (platform audit), price = the
       quality-weighted critical share max(0.2, second_score / q_w), capped at own bid.
"""
import argparse
import itertools
import json
import time

import numpy as np

LEVELS = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
FLOOR = 0.2


def winner_probs_and_price(bids, P, Q, mech):
    """bids, P, Q: (B, N). Returns win prob (B, N) and the price each agent would pay if it won."""
    B, N = bids.shape
    allpass = bids.max(axis=1) == 0.0
    score = bids * Q if mech == "AAR" else bids.copy()
    top = score.max(axis=1, keepdims=True)
    is_top = (score >= top - 1e-12) & (score > 0)
    wprob = is_top / np.maximum(is_top.sum(axis=1, keepdims=True), 1)
    wprob[allpass] = 1.0 / N

    # price if agent j wins
    if mech in ("M0", "WBB"):
        price = bids.copy()
    elif mech == "SP":
        # second-highest bid among the others
        other_max = np.empty_like(bids)
        for j in range(N):
            other_max[:, j] = np.delete(bids, j, axis=1).max(axis=1)
        price = np.maximum(np.minimum(other_max, bids), FLOOR)
    elif mech == "AAR":
        other_score = np.empty_like(score)
        for j in range(N):
            other_score[:, j] = np.delete(score, j, axis=1).max(axis=1)
        crit = other_score / np.maximum(Q, 1e-6)
        price = np.minimum(np.maximum(crit, FLOOR), bids)
    else:
        raise ValueError(mech)
    price[allpass] = FLOOR
    price = np.where(bids > 0, price, FLOOR)  # a passer can only win via the floor reopen
    return wprob, price


def utility(i, bids, P, Q, mech, lam, beta, rho, kappa, R):
    wprob, price = winner_probs_and_price(bids, P, Q, mech)
    credit = (1.0 - price) * P * R + beta - rho
    if mech == "WBB":
        credit = credit - kappa * price * (1.0 - P)
    team = (wprob * P * R).sum(axis=1)
    own = wprob[:, i] * credit[:, i]
    return lam * team + (1.0 - lam) * own, wprob, price


def run(mech, lam, beta, rho=0.05, kappa=1.0, sigma_q=0.1, N=3, bins=5, iters=400, batch=256,
        eta=1.0, eval_frac=0.25, R=1.0, seed=0):
    rng = np.random.default_rng(seed)
    L = len(LEVELS)
    W = np.zeros((N, bins, L))
    ev = {"eff": [], "eff_rand": [], "spearman": [], "price": [], "reopen": [], "bid_by_bin": []}
    eval_start = int(iters * (1 - eval_frac))
    for it in range(iters):
        P = rng.random((batch, N))
        Q = np.clip(P + sigma_q * rng.standard_normal((batch, N)), 1e-3, 1.0) if mech == "AAR" else np.ones_like(P)
        Bn = np.minimum((P * bins).astype(int), bins - 1)
        logits = eta * W
        probs = np.exp(logits - logits.max(axis=2, keepdims=True))
        probs /= probs.sum(axis=2, keepdims=True)
        # sample realised bids
        u = rng.random((batch, N, 1))
        cdf = np.cumsum(probs[np.arange(N)[None, :], Bn], axis=2)  # (B, N, L)
        idx = (u > cdf).sum(axis=2).clip(0, L - 1)
        bids = LEVELS[idx]

        # counterfactual utility of every level for every agent
        for i in range(N):
            Ui = np.empty((batch, L))
            for l in range(L):
                b2 = bids.copy()
                b2[:, i] = LEVELS[l]
                Ui[:, l], _, _ = utility(i, b2, P, Q, mech, lam, beta, rho, kappa, R)
            for b in range(bins):
                m = Bn[:, i] == b
                if m.any():
                    W[i, b] += Ui[m].mean(axis=0)

        if it >= eval_start:
            _, wprob, price = utility(0, bids, P, Q, mech, lam, beta, rho, kappa, R)
            ev["eff"].append(((wprob * P).sum(axis=1)).mean() / P.max(axis=1).mean())
            ev["eff_rand"].append(P.mean() / P.max(axis=1).mean())
            pr, br = P.ravel(), bids.ravel()
            rp = np.argsort(np.argsort(pr))
            # average ranks for ties in bids
            order = np.argsort(br, kind="stable")
            rb = np.empty_like(br)
            sb = br[order]
            uniq, start = np.unique(sb, return_index=True)
            ends = np.r_[start[1:], len(sb)]
            for s, e in zip(start, ends):
                rb[order[s:e]] = (s + e - 1) / 2.0
            sp = np.corrcoef(rp, rb)[0, 1] if np.ptp(br) > 0 else 0.0
            ev["spearman"].append(sp)
            ev["price"].append((wprob * price).sum(axis=1).mean())
            ev["reopen"].append((bids.max(axis=1) == 0).mean())
            ev["bid_by_bin"].append([[bids[Bn[:, i] == b, i].mean() if (Bn[:, i] == b).any() else np.nan
                                      for b in range(bins)] for i in range(N)])
    out = {k: float(np.nanmean(v)) for k, v in ev.items() if k != "bid_by_bin"}
    out["bid_by_bin"] = np.nanmean(np.array(ev["bid_by_bin"]), axis=(0, 1)).round(3).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--out", default="results/e1.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--rhos", default="0.05,0.0")
    a = ap.parse_args()
    mechs = ["M0", "SP", "WBB", "AAR"]
    lams = [1.0, 0.5, 0.0]
    betas = [0.0, 0.05, 0.1, 0.2]
    if a.quick:
        mechs, lams, betas = ["M0"], [0.0], [0.0, 0.2]
    rhos = [float(x) for x in a.rhos.split(",")]
    rows = []
    t0 = time.time()
    for rho, mech, lam, beta in itertools.product(rhos, mechs, lams, betas):
        rs = [run(mech, lam, beta, rho=rho, iters=a.iters, seed=s) for s in range(a.seeds)]
        row = {"mech": mech, "lam": lam, "beta": beta, "rho": rho}
        for k in ("eff", "eff_rand", "spearman", "price", "reopen"):
            vals = np.array([r[k] for r in rs])
            row[k] = float(vals.mean())
            row[k + "_sd"] = float(vals.std())
        row["bid_by_bin"] = np.mean([r["bid_by_bin"] for r in rs], axis=0).round(3).tolist()
        rows.append(row)
        print(f"rho={rho:.2f} {mech:4s} lam={lam:.1f} beta={beta:.2f}  eff={row['eff']:.3f}±{row['eff_sd']:.3f} "
              f"(rand {row['eff_rand']:.3f})  spearman={row['spearman']:+.3f}  price={row['price']:.3f}  "
              f"bid_by_p_bin={row['bid_by_bin']}  [{time.time()-t0:.0f}s]", flush=True)
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
