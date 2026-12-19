"""E3: lock-in from winner-only training (learning by doing).

N agents, K task types. Agent i's success prob on type k: p = sigmoid(th_g[i] + th[i,k]).
Each episode: type k ~ U{K}; bids are informative (b_i = p_ik + sigma_b * noise, i.e. sorting works as in
E1 with rent/WBB); the winner acts and is the only one trained (as in MPT: only the acting agent gets
action-policy gradient). Expected REINFORCE step on a Bernoulli reward scales with p(1-p):
  th[w,k] += eta_s * 4p(1-p);  th_g[w] += eta_g * 4p(1-p);  th[w,k'] -= eta_x * 4p(1-p) for k' != k.
Mechanisms:
  M0     : highest bid wins.
  trial  : with prob phi the turn goes to a uniformly random non-top agent (free trial / exploration subsidy).
  pace   : budget pacing; score_i = b_i * exp(-mu_i), mu_i <- max(0, mu_i + alpha * (win_i - 1/N)).
           (global share cap, the KPCM / Paced-Brigade family)
  pace_k : pacing per task type (share cap within each k), allows cross-type specialization.
Regimes: transfer (general skill), specific (independent per type), interference (specialising on k hurts k').
"""
import json
import os

import numpy as np

# Symmetric regimes: all agents start from the same base model (as in MPT), differences are noise only.
# Hidden-ceiling regimes: for each type k one "late bloomer" h(k) = k has a higher ceiling (0.95 vs 0.6) but
# starts lower (logit -2.0 vs -0.5), i.e. latent potential is NOT visible in current bids.
REGIMES = {
    "sym_transfer":     dict(eta_g=0.010, eta_s=0.010, eta_x=0.000, hidden=False),
    "sym_specific":     dict(eta_g=0.000, eta_s=0.020, eta_x=0.000, hidden=False),
    "sym_interference": dict(eta_g=0.000, eta_s=0.020, eta_x=0.012, hidden=False),
    "hidden_specific":  dict(eta_g=0.000, eta_s=0.020, eta_x=0.000, hidden=True),
    "hidden_transfer":  dict(eta_g=0.010, eta_s=0.010, eta_x=0.000, hidden=True),
}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def run(regime, mech, phi=0.0, alpha=0.02, N=3, K=3, T=6000, S=200, sigma_b=0.05, th0=-1.0, sd0=0.1,
        seed=0, window=500):
    eta_g, eta_s, eta_x, hidden = (REGIMES[regime][k] for k in ("eta_g", "eta_s", "eta_x", "hidden"))
    rng = np.random.default_rng(seed)
    th = th0 + sd0 * rng.standard_normal((S, N, K))
    ceil = np.ones((N, K))
    if hidden:
        ceil[:] = 0.6
        th += 0.5                                           # incumbents start at logit -0.5
        for k_ in range(K):
            ceil[k_ % N, k_] = 0.95
            th[:, k_ % N, k_] -= 1.5                        # late bloomer starts at logit -2.0
    thg = np.zeros((S, N))
    mu = np.zeros((S, N)) if mech == "pace" else np.zeros((S, N, K))
    wins = np.zeros((S, N))
    wins_k = np.zeros((S, N, K))
    perf_all, perf_last = [], []
    ar = np.arange(S)
    for t in range(T):
        k = rng.integers(K, size=S)
        p = ceil[:, k].T * sig(thg + th[ar, :, k])          # (S, N)
        bids = p + sigma_b * rng.standard_normal((S, N))
        if mech == "pace":
            score = bids * np.exp(-mu)
        elif mech == "pace_k":
            score = bids * np.exp(-mu[ar, :, k])
        else:
            score = bids
        w = score.argmax(1)
        if mech == "rr":
            w = rng.integers(N, size=S)                      # uniform allocation, everyone trains equally
        if mech == "trial" and phi > 0:
            explore = rng.random(S) < phi
            alt = (w + 1 + rng.integers(N - 1, size=S)) % N   # uniform over non-top agents
            w = np.where(explore, alt, w)
        pw = p[ar, w]
        perf_all.append(pw.mean())
        if t >= T - window:
            perf_last.append(pw.mean())
            wins[ar, w] += 1
            wins_k[ar, w, k] += 1
        q = pw / ceil[w, k]
        step = 4 * q * (1 - q)              # gradient wrt logit of the sigmoid part
        th[ar, w, k] += eta_s * step
        thg[ar, w] += eta_g * step
        if eta_x > 0:
            others = np.ones((S, K), bool); others[ar, k] = False
            th[ar, w, :] -= (eta_x * step)[:, None] * others
        if mech == "pace":
            onehot = np.zeros((S, N)); onehot[ar, w] = 1
            mu = np.maximum(0, mu + alpha * (onehot - 1.0 / N))
        elif mech == "pace_k":
            onehot = np.zeros((S, N)); onehot[ar, w] = 1
            mu[ar, :, k] = np.maximum(0, mu[ar, :, k] + alpha * (onehot - 1.0 / N))
    P = ceil[None] * sig(thg[:, :, None] + th)              # (S, N, K) final capability
    Ps = np.sort(P, axis=1)
    best_agent = P.argmax(1)                                # (S, K)
    n_spec = np.array([len(set(r)) for r in best_agent])
    share = wins / wins.sum(1, keepdims=True)
    return {
        "perf_cum": float(np.mean(perf_all)),             # online success over the whole run (learning speed)
        "perf_last": float(np.mean(perf_last)),           # online success at the end (includes trial/pacing cost)
        "cap_best": float(Ps[:, -1, :].mean()),           # team capability if the best agent always plays
        "cap_backup": float(Ps[:, -2, :].mean()),         # second-best per type (redundancy)
        "cap_mean": float(P.mean()),
        "top_share": float(share.max(1).mean()),          # share of the most active agent (1/N = balanced)
        "n_distinct_best": float(n_spec.mean()),          # 1 = one agent best on all types, K = full specialisation
        "frac_monopoly": float((n_spec == 1).mean()),
    }


def main():
    configs = [("rr", {}), ("M0", {}), ("trial", {"phi": 0.05}), ("trial", {"phi": 0.15}), ("trial", {"phi": 0.3}),
               ("pace", {}), ("pace_k", {})]
    rows = []
    for regime in REGIMES:
        for mech, kw in configs:
            r = run(regime, mech, **kw)
            name = mech + (f"_{kw['phi']}" if "phi" in kw else "")
            r.update({"regime": regime, "mech": name})
            rows.append(r)
            print(f"{regime:12s} {name:10s} perf_cum={r['perf_cum']:.3f} perf_last={r['perf_last']:.3f} "
                  f"cap_best={r['cap_best']:.3f} backup={r['cap_backup']:.3f} top_share={r['top_share']:.2f} "
                  f"distinct_best={r['n_distinct_best']:.2f} monopoly={r['frac_monopoly']:.2f}", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/e3.json", "w"), indent=1)


if __name__ == "__main__":
    main()
