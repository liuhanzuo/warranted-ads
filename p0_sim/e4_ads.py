"""E4: do ads help, and when do they need a warranty?

A relay with a coordination decision that a scalar bid cannot inform (MPT has no channel for it):
- The step-1 actor must choose a plan k in {A, B} before step 2 happens.
- Two followers j = 1, 2 hold private, plan-specific capabilities c_{j,A}, c_{j,B} (4 levels each) and a
  "pet plan" f_j (a plan that brings them private benefit z whenever it is chosen, e.g. it makes them needed
  later or earns a format/side reward). Types are 2-D (+ pet), so "how good am I" is not enough.
- After the plan is chosen, the better follower on that plan acts on step 2 (sorting is assumed solved,
  see E1) and passes the share b back to the actor.
- Ads: before the plan choice each follower posts a public claim (claim_A, claim_B).

Team value V = max_j c_{j,k} (step-2 success probability under the chosen plan).
Follower utility = lam * V + (1 - lam) * [win * ((1 - b) * c * R2 + bias_win) + z * 1[k = f_j] - penalty]
  bias_win = beta - rho from E1 (private value of acting beyond the share).
Receiver (step-1 actor): its credit 0.8 * (r1 + b * V) - rho is increasing in V, so it maximises V.

Mechanisms:
  noad          : no channel (MPT as is).
  cheap         : free claims.
  warrant_actor : the follower that acts pays kappa * Brier(claim on the chosen plan, outcome).
  warrant_audit : both followers pay kappa * Brier on the chosen plan; the non-actor's claim is checked with
                  a counterfactual branch (machinery MPT already has). Same expectation with audit rate q and
                  penalty kappa / q.
Learning: Hedge for senders (type -> message; one symmetric strategy for both followers) and for the
receiver (message pair -> plan), on exact expected utilities. Senders start honest-leaning (pretrained LLMs
mostly tell the truth: honest message has prob 0.5 at t=0), the receiver starts credulous.
"""
import json
import os

import numpy as np

LV = np.array([0.125, 0.375, 0.625, 0.875])
L = len(LV)
TYPES = [(iA, iB, f) for iA in range(L) for iB in range(L) for f in range(2)]
NT = len(TYPES)
C = np.array([[LV[iA], LV[iB]] for iA, iB, _ in TYPES])            # (NT, 2) true capability per plan
F = np.array([f for _, _, f in TYPES])
MSGS = [(a, b) for a in range(L) for b in range(L)]
NM = len(MSGS)
CH = np.array([[LV[a], LV[b]] for a, b in MSGS])                    # (NM, 2) claimed capability
HONEST = np.array([MSGS.index((iA, iB)) for iA, iB, _ in TYPES])
PT = np.full(NT, 1.0 / NT)

V = np.maximum(C[:, None, :], C[None, :, :])                         # (NT, NT, 2)
W = (C[:, None, :] > C[None, :, :]) + 0.5 * (C[:, None, :] == C[None, :, :])
BRIER = (CH[:, None, :] - C[None, :, :]) ** 2 + C[None] * (1 - C[None])   # (NM, NT, 2)
PET = (F[:, None] == np.arange(2)[None, :]).astype(float)            # (NT, 2)

V_NOINFO = float(np.einsum("a,b,ab->", PT, PT, V[:, :, 0]))         # plan chosen blind (MPT)
V_FULL = float(np.einsum("a,b,ab->", PT, PT, V.max(2)))             # plan chosen with full information


def softmax(Wt, eta):
    z = eta * (Wt - Wt.max(-1, keepdims=True))
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def run(mech, lam, bias_win=0.0, z=0.0, kappa=1.0, b=0.6, R2=1.0, iters=3000, eta=0.5,
        honest_init=True, credulous=5.0):
    if mech == "noad":
        return {"V": V_NOINFO, "eff_info": 0.0, "honest": float("nan"), "infl_pet": float("nan"),
                "infl_other": float("nan"), "penalty": 0.0}
    S = (1 - b) * C * R2 + bias_win
    A = lam * V + (1 - lam) * (W * S[:, None, :] + z * PET[:, None, :])     # (NT, NT, 2)
    pen_w = {"warrant_actor": W, "warrant_audit": np.ones_like(W)}.get(mech)
    Ws = np.zeros((NT, NM))
    if honest_init:
        Ws[np.arange(NT), HONEST] = np.log(NM - 1) / eta
    Wr = credulous * np.maximum(CH[:, None, :], CH[None, :, :])               # (NM, NM, 2)
    hist = []
    for it in range(iters):
        sig = softmax(Ws, eta)                    # (NT, NM)
        pi = softmax(Wr, eta)                     # (NM, NM, 2)
        ps = PT[:, None] * sig
        Pm = ps.sum(0)
        EV = np.einsum("am,bn,abk->mnk", ps, ps, V, optimize=True)
        Wr += EV / (np.outer(Pm, Pm)[:, :, None] + 1e-12)
        G = 0.5 * (np.einsum("bn,mnk->mbk", sig, pi) + np.einsum("bn,nmk->mbk", sig, pi))   # (NM, NT, 2)
        U = np.einsum("b,mbk,abk->am", PT, G, A, optimize=True)
        pen = np.zeros_like(U)
        if pen_w is not None:
            pen = kappa * np.einsum("b,mbk,mak,abk->am", PT, G, BRIER, pen_w, optimize=True)
            U -= (1 - lam) * pen
        Ws += U
        if it >= iters * 3 // 4:
            val = np.einsum("am,bn,mnk,abk->", ps, ps, pi, V, optimize=True)
            honest = float((sig[np.arange(NT), HONEST] * PT).sum())
            infl = sig @ CH - C                   # expected claim minus truth, (NT, 2)
            hist.append([val, honest, ((infl * PET).sum(1) * PT).sum(), ((infl * (1 - PET)).sum(1) * PT).sum(),
                         (sig * pen).sum(1) @ PT])
    h = np.mean(hist, axis=0)
    return {"V": float(h[0]), "eff_info": float((h[0] - V_NOINFO) / (V_FULL - V_NOINFO)), "honest": float(h[1]),
            "infl_pet": float(h[2]), "infl_other": float(h[3]), "penalty": float(h[4])}


def fmt(r):
    return (f"V={r['V']:.3f} info_captured={r['eff_info']:+.2f} honest={r['honest']:.2f} "
            f"inflation(pet/other)={r['infl_pet']:+.2f}/{r['infl_other']:+.2f} penalty={r['penalty']:.3f}")


def main():
    print(f"V_noinfo={V_NOINFO:.4f} V_full={V_FULL:.4f}")
    biases = {"aligned": dict(bias_win=0.0, z=0.0), "win_bias": dict(bias_win=0.2, z=0.0),
              "pet_0.3": dict(bias_win=0.0, z=0.3), "pet_0.6": dict(bias_win=0.0, z=0.6)}
    rows = []
    for bname, bkw in biases.items():
        for lam in (1.0, 0.5, 0.0):
            for mech in ("noad", "cheap", "warrant_actor", "warrant_audit"):
                r = run(mech, lam, **bkw)
                r.update({"bias": bname, "lam": lam, "mech": mech, "kappa": 1.0})
                rows.append(r)
                print(f"{bname:9s} lam={lam:.1f} {mech:13s} {fmt(r)}", flush=True)
    print("--- kappa sweep (lam=0) ---")
    for bname in ("pet_0.3", "win_bias"):
        for mech in ("warrant_actor", "warrant_audit"):
            for kappa in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
                r = run(mech, 0.0, kappa=kappa, **biases[bname])
                r.update({"bias": bname, "lam": 0.0, "mech": mech, "kappa": kappa, "sweep": "kappa"})
                rows.append(r)
                print(f"{bname:9s} {mech:13s} kappa={kappa:<4} {fmt(r)}", flush=True)
    print("--- robustness: skeptical start (no honest prior, receiver uniform) ---")
    for bname in ("aligned", "pet_0.3"):
        for lam in (1.0, 0.0):
            for mech in ("cheap", "warrant_audit"):
                r = run(mech, lam, honest_init=False, credulous=0.0, **biases[bname])
                r.update({"bias": bname, "lam": lam, "mech": mech, "kappa": 1.0, "sweep": "skeptical"})
                rows.append(r)
                print(f"{bname:9s} lam={lam:.1f} {mech:13s} skeptical {fmt(r)}", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump({"V_noinfo": V_NOINFO, "V_full": V_FULL, "rows": rows}, open("results/e4.json", "w"), indent=1)


if __name__ == "__main__":
    main()
