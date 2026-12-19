"""Route Relay: market-based multi-agent learning with (warranted) ads.

One episode
 1. Private information: agent i holds the key for skill k with prob h (H[b,i,k]); every key has a secret value
    KV[b,k] in {0..A-1} that only holders observe.
 2. Ad phase: every agent posts a confidence claim for every skill, level in CL = {0, .25, .5, .75, 1}.
 3. The platform picks the route r* maximising claimed success  sum_l max_i claim[i, R[r,l]]
    (mechanism "noad": uniformly random route, as in MPT where no such channel exists).
 4. For each subtask l of r*: sealed share auction (bids in {0,.2,.4,.6,.8}, all-pass -> random agent at 0.2);
    the winner picks an action in {0..A-1}; success iff action == KV[b, k_l]; reward 1 per success.
 5. Bucket brigade (MPT): v_l = r_l + price_{l+1} v_{l+1};  credit_l = (1 - price_l) v_l - rho  to the winner.
 6. Warranty (centered Brier, a proper scoring rule) on claims about the skills of r*:
      pay = kappa * [(c0 - y)^2 - (claim - y)^2],  c0 = platform baseline (running actor success rate)
    "warrant_actor": only the actor of subtask l is scored, with the real outcome.
    "warrant_audit": additionally each non-actor is scored with prob q on a counterfactual attempt
                     (MPT-style branch), payment scaled by 1/q.
Training signal for each decision:  S = lam * G + (1 - lam) * X
    X = local credit (+ warranty payments); G = team return (sum of rewards).
    lam_msg / lam_bid / lam_act may differ (MPT trains actions on local credit).
    msg_signal="dr": difference reward G - G_{-i} (agent i's claims replaced by 0) from N counterfactual
    re-simulations with common random numbers (an expensive, aligned upper baseline).
Policies: tabular softmax per agent, REINFORCE with per-(agent, state) batch-mean baselines, Adam.
"""
import argparse
import json
import os
import time

import numpy as np

CL = np.array([0.0, 0.25, 0.5, 0.75, 1.0])     # claim levels
LEVELS = np.array([0.0, 0.2, 0.4, 0.6, 0.8])   # bid levels (0 = pass)
FLOOR = 0.2
ROUTES_6 = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 0], [1, 3, 5]])


class Adam:
    def __init__(self, shape, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m = np.zeros(shape); self.v = np.zeros(shape); self.t = 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, theta, g):                     # gradient ascent
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t); vh = self.v / (1 - self.b2 ** self.t)
        theta += self.lr * mh / (np.sqrt(vh) + self.eps)


def softmax(x):
    z = x - x.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def sample(probs, u):
    """probs (..., n), u (...) uniform -> index (...)"""
    c = np.cumsum(probs, -1)
    return np.minimum((u[..., None] > c).sum(-1), probs.shape[-1] - 1)


class Config:
    def __init__(self, **kw):
        self.N = 3; self.K = 6; self.A = 4; self.h = None; self.cover = 0.6
        self.mech = "cheap"           # noad | cheap | warrant_actor | warrant_audit | oracle_route
        self.lam_msg = 0.0; self.lam_bid = 0.0; self.lam_act = 0.0; self.msg_signal = "mix"   # or "dr"
        self.kappa = 1.0; self.q = 1.0; self.rho = 0.05
        self.B = 512; self.iters = 2000; self.lr = 0.05; self.seed = 0; self.eval_every = 50
        self.__dict__.update(kw)
        if self.h is None:            # keep P(skill covered by >= 1 agent) = cover for any N
            self.h = 1 - (1 - self.cover) ** (1.0 / self.N)
        self.routes = ROUTES_6
        self.M, self.L = self.routes.shape
        mem = np.zeros((self.M, self.K), bool)
        for r in range(self.M):
            mem[r, self.routes[r]] = True
        self.mem = mem


class Population:
    def __init__(self, cfg, rng):
        N, A, L = cfg.N, cfg.A, cfg.L
        self.n_ms = 2 * L                      # holds_k x (other held keys on best route through k: 0..L-1)
        self.n_bs = 2 * 5 * 3 * L              # holds x own claim level x others' max claim bucket x position
        self.n_as = A + 1                      # observed key value or "no key"
        self.msg = np.zeros((N, self.n_ms, 5))
        self.bid = np.zeros((N, self.n_bs, 5))
        self.act = np.zeros((N, self.n_as, A))
        self.opt = {k: Adam(getattr(self, k).shape, cfg.lr) for k in ("msg", "bid", "act")}


def draw(cfg, rng, B):
    N, K, A, L, M = cfg.N, cfg.K, cfg.A, cfg.L, cfg.M
    return {
        "H": rng.random((B, N, K)) < cfg.h,
        "KV": rng.integers(A, size=(B, K)),
        "u_msg": rng.random((B, N, K)), "u_route": rng.random((B, M)),
        "u_bid": rng.random((B, L, N)), "u_tie": rng.random((B, L, N)),
        "u_act": rng.random((B, L, N)), "u_audit": rng.random((B, L, N)),
    }


def msg_state(cfg, H):
    """state = holds_k * L + min(other held keys on the best route through k, L-1)"""
    Hf = H.astype(float)
    hc = np.einsum("bik,rk->bir", Hf, cfg.mem.astype(float))           # held keys per route
    other = hc[..., None] - Hf[:, :, None, :]                            # (B,N,M,K) exclude k itself
    other = np.where(cfg.mem[None, None], other, -1)
    m = np.clip(other.max(2), 0, cfg.L - 1).astype(int)                 # (B,N,K)
    return H.astype(int) * cfg.L + m


def simulate(cfg, pop, d, claims_lvl=None, record=True):
    """Run a batch of episodes. claims_lvl overrides the sampled claim levels (for counterfactuals)."""
    N, K, A, L, M = cfg.N, cfg.K, cfg.A, cfg.L, cfg.M
    H, KV = d["H"], d["KV"]
    B = H.shape[0]
    ar = np.arange(B)
    out = {}
    use_ads = cfg.mech not in ("noad", "oracle_route")
    if use_ads:
        ms = msg_state(cfg, H)                                           # (B,N,K)
        pm = softmax(pop.msg)                                            # (N, n_ms, 5)
        probs = pm[np.arange(N)[None, :, None], ms]                      # (B,N,K,5)
        lvl = sample(probs, d["u_msg"]) if claims_lvl is None else claims_lvl
        claim = CL[lvl]
        route_score = np.stack([claim[:, :, cfg.routes[r]].max(1).sum(1) for r in range(M)], 1)
        rstar = np.argmax(route_score + 1e-6 * d["u_route"], 1)
        out.update(ms=ms, lvl=lvl)
    else:
        lvl = np.zeros((B, N, K), int); claim = CL[lvl]
        if cfg.mech == "oracle_route":
            cov = np.stack([H[:, :, cfg.routes[r]].any(1).sum(1) for r in range(M)], 1)
            rstar = np.argmax(cov + 1e-6 * d["u_route"], 1)
        else:
            rstar = np.argmax(d["u_route"], 1)
    skills = cfg.routes[rstar]                                           # (B,L)
    pb = softmax(pop.bid); pa = softmax(pop.act)
    winners = np.zeros((B, L), int); price = np.zeros((B, L)); rew = np.zeros((B, L))
    bstate = np.zeros((B, L, N), int); blvl = np.zeros((B, L, N), int)
    astate = np.zeros((B, L), int); aact = np.zeros((B, L), int)
    pay = np.zeros((B, N)); pay_step = np.zeros((B, L)); n_audit = 0
    c0 = cfg.c0
    for l in range(L):
        k = skills[:, l]
        hk = H[ar, :, k]                                                  # (B,N)
        own = lvl[ar, :, k]                                               # (B,N) claim level on k
        # others' max claim bucket: 0 -> {0,.25}, 1 -> {.5,.75}, 2 -> {1}
        srt = np.sort(own, 1)
        top1, top2 = srt[:, -1:], srt[:, -2:-1]
        first = np.argmax(own, 1)                                         # one holder of the max
        oth = np.where(np.arange(N)[None] == first[:, None], top2, top1)  # max over the other agents
        ob = np.where(oth >= 4, 2, np.where(oth >= 2, 1, 0))
        bs = (((hk.astype(int) * 5 + own) * 3 + ob) * L + l)
        bl = sample(pb[np.arange(N)[None], bs], d["u_bid"][:, l])          # (B,N)
        bv = LEVELS[bl]
        top = bv.max(1)
        score = bv + 1e-6 * d["u_tie"][:, l]
        w = np.argmax(score, 1)
        p = np.where(top > 0, bv[ar, w], FLOOR)
        obs = np.where(hk, KV[ar, k][:, None], A)                         # (B,N)
        acts = sample(pa[np.arange(N)[None], obs], d["u_act"][:, l])      # every agent's would-be action
        succ = (acts == KV[ar, k][:, None]).astype(float)                 # (B,N)
        winners[:, l] = w; price[:, l] = p; rew[:, l] = succ[ar, w]
        bstate[:, l] = bs; blvl[:, l] = bl; astate[:, l] = obs[ar, w]; aact[:, l] = acts[ar, w]
        if cfg.mech in ("warrant_actor", "warrant_audit"):
            cj = claim[ar, :, k]                                          # (B,N)
            score_all = cfg.kappa * ((c0 - succ) ** 2 - (cj - succ) ** 2)
            is_actor = np.zeros((B, N), bool); is_actor[ar, w] = True
            scored = is_actor.astype(float)
            if cfg.mech == "warrant_audit":
                aud = (~is_actor) & (d["u_audit"][:, l] < cfg.q)
                scored = scored + aud / cfg.q
                n_audit += aud.sum()
            pl = score_all * scored
            pay += pl
            pay_step[:, l] = pl[ar, w]
    # bucket brigade
    v = np.zeros((B, L)); v[:, L - 1] = rew[:, L - 1]
    for l in range(L - 2, -1, -1):
        v[:, l] = rew[:, l] + price[:, l + 1] * v[:, l + 1]
    credit_step = (1 - price) * v - cfg.rho                               # (B,L) to winners
    credit = np.zeros((B, N))
    for l in range(L):
        np.add.at(credit, (ar, winners[:, l]), credit_step[:, l])
    G = rew.sum(1)
    out.update(rstar=rstar, skills=skills, winners=winners, price=price, rew=rew, G=G, credit=credit,
               credit_step=credit_step, pay=pay, pay_step=pay_step, bstate=bstate, blvl=blvl,
               astate=astate, aact=aact, n_audit=n_audit, claim=claim)
    return out


def pg_grad(table_shape, states, actions, adv_raw, probs):
    """REINFORCE gradient for one agent's tabular softmax with per-state mean baseline.
    states/actions/adv_raw: flat arrays. Returns (grad, n)."""
    ns, na = table_shape
    cnt = np.bincount(states, minlength=ns).astype(float)
    mean = np.bincount(states, weights=adv_raw, minlength=ns) / np.maximum(cnt, 1)
    adv = adv_raw - mean[states]
    g = np.zeros((ns, na))
    np.add.at(g, (states, actions), adv)
    g -= np.bincount(states, weights=adv, minlength=ns)[:, None] * probs
    return g


def train(cfg, log_path=None, verbose=True):
    rng = np.random.default_rng(cfg.seed)
    pop = Population(cfg, rng)
    cfg.c0 = 1.0 / cfg.A
    N, K, L, A = cfg.N, cfg.K, cfg.L, cfg.A
    hist = []
    t0 = time.time()
    attempts = 0
    for it in range(cfg.iters + 1):
        d = draw(cfg, rng, cfg.B)
        o = simulate(cfg, pop, d)
        B = cfg.B; ar = np.arange(B)
        G = o["G"]
        X = o["credit"] + o["pay"]                                        # (B,N) local signal
        attempts += B * L + o["n_audit"]
        # message signal
        if cfg.mech not in ("noad", "oracle_route"):
            if cfg.msg_signal == "dr":
                Smsg = np.zeros((B, N))
                for i in range(N):
                    lv = o["lvl"].copy(); lv[:, i, :] = 0
                    oc = simulate(cfg, pop, d, claims_lvl=lv)
                    Smsg[:, i] = G - oc["G"]
                    attempts += B * L
            else:
                Smsg = cfg.lam_msg * G[:, None] + (1 - cfg.lam_msg) * X
        Sbid = cfg.lam_bid * G[:, None] + (1 - cfg.lam_bid) * X
        if it > 0:
            pm, pb, pa = softmax(pop.msg), softmax(pop.bid), softmax(pop.act)
            gm = np.zeros_like(pop.msg); gb = np.zeros_like(pop.bid); ga = np.zeros_like(pop.act)
            for i in range(N):
                if cfg.mech not in ("noad", "oracle_route"):
                    s = o["ms"][:, i, :].ravel(); a = o["lvl"][:, i, :].ravel()
                    adv = np.repeat(Smsg[:, i], K)
                    gm[i] = pg_grad(pop.msg[i].shape, s, a, adv, pm[i]) / B
                s = o["bstate"][:, :, i].ravel(); a = o["blvl"][:, :, i].ravel()
                adv = np.repeat(Sbid[:, i], L)
                gb[i] = pg_grad(pop.bid[i].shape, s, a, adv, pb[i]) / B
                mask = o["winners"] == i                                  # (B,L)
                if mask.any():
                    loc = o["credit_step"] + o["pay_step"]
                    sa = cfg.lam_act * G[:, None] + (1 - cfg.lam_act) * loc
                    ga[i] = pg_grad(pop.act[i].shape, o["astate"][mask], o["aact"][mask], sa[mask], pa[i]) / B
            pop.opt["msg"].step(pop.msg, gm); pop.opt["bid"].step(pop.bid, gb); pop.opt["act"].step(pop.act, ga)
            # platform baseline: running actor success rate
            cfg.c0 = 0.99 * cfg.c0 + 0.01 * o["rew"].mean()
        if it % cfg.eval_every == 0:
            m = evaluate(cfg, pop, o, d)
            m.update(it=it, episodes=(it + 1) * cfg.B, attempts=int(attempts), sec=round(time.time() - t0, 1))
            hist.append(m)
            if verbose:
                print(json.dumps(m), flush=True)
    if log_path:
        with open(log_path, "w") as f:
            json.dump({"cfg": {k: v for k, v in cfg.__dict__.items() if isinstance(v, (int, float, str))},
                       "hist": hist}, f)
    return hist


def evaluate(cfg, pop, o, d):
    H = d["H"]; B = H.shape[0]; ar = np.arange(B); L, A, M = cfg.L, cfg.A, cfg.M
    cov = np.stack([H[:, :, cfg.routes[r]].any(1).sum(1) for r in range(M)], 1)    # true coverage per route
    best = cov.max(1)
    g_opt = best + (L - best) / A                                         # oracle expected return
    chosen_cov = cov[ar, o["rstar"]]
    # was the actor a key holder whenever someone on the team held the key?
    hk = np.stack([H[ar, :, o["skills"][:, l]] for l in range(L)], 1)      # (B,L,N)
    any_h = hk.any(2)
    actor_h = hk[ar[:, None], np.arange(L)[None], o["winners"]]
    m = {"G": float(o["G"].mean()), "G_opt": float(g_opt.mean()),
         "route_opt": float((chosen_cov == best).mean()),
         "alloc": float(actor_h[any_h].mean()) if any_h.any() else float("nan"),
         "act_acc_key": float(softmax(pop.act)[:, np.arange(A), np.arange(A)].mean()),
         "pay": float(o["pay"].mean())}
    if "lvl" in o:
        cl = o["claim"]
        m["claim_held"] = float(cl[H].mean()) if H.any() else float("nan")
        m["claim_not_held"] = float(cl[~H].mean())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="{}", help="config overrides as JSON")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = Config(**json.loads(a.json))
    train(cfg, log_path=a.out)


if __name__ == "__main__":
    main()
