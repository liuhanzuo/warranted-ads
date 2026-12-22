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

Alternatives to warranties (all with mech="cheap", i.e. no outcome-contingent payment):
  fee > 0         paid ads: posting claim c costs fee * c, whatever the outcome (costly signal / money burning)
  agg             robust router: per-skill claims are aggregated by "median", "trim" (mean without the ceil(0.1 N)
                  highest and lowest claims) or "mean" instead of "max"
  rep + rounds    reputation router: games of `rounds` episodes; the router replaces claim c of agent i by
                  1/A + w_i (c - 1/A), w_i = (good checks + 1) / (checks + 2), reset at the start of a game. A check is
                  good if the claim is on the right side of 1/2 (c >= .5 and success, or c <= .5 and failure).
                  rep="actor": only the owner's real attempts are checked; rep="audit": every other claim is also
                  checked with prob q by a test attempt (no money). Keys and private routes are redrawn every episode,
                  so per-episode returns are comparable with the one-shot methods. The ad head sees its own
                  credibility (3 buckets) and is trained on its signal summed over the remaining rounds.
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
        self.env = "relay"            # relay: one turn per subtask | chain: retry the current subtask until success
        self.T = None                 # turns per episode (relay: L; chain: L + extra_turns)
        self.extra_turns = 3
        self.mech = "cheap"           # noad | cheap | warrant_actor | warrant_audit | oracle_route
        self.lam_msg = 0.0; self.lam_bid = 0.0; self.lam_act = 0.0; self.msg_signal = "mix"   # or "dr"
        self.kappa = 1.0; self.q = 1.0; self.rho = 0.05; self.score = "centered"   # or "brier"
        self.bid_bond = 0.0           # WBB on bids: actor forfeits bid_bond * price on a failed attempt
        self.reserve = 0.0            # minimum pass-back share
        self.pet_z = 0.0              # explicit private benefit z if the agent's (random) pet route is chosen
        self.init = "uniform"         # uniform | honest (pretrained-like: competent actions, calibrated claims)
        self.init_strength = 3.0
        self.pay_in_action = False    # True: warranty payments also enter the action signal (invites sandbagging)
        self.share_params = False     # True: all agents share one set of (tabular) parameters
        self.audit_scope = "route"    # warrant_audit: "route" = claims on the chosen route only; "all" = every claim
        self.fee = 0.0                # paid ads: posting claim c costs fee * c (not contingent on the outcome)
        self.agg = "max"              # router aggregation over agents: max | mean | median | trim
        self.rep = ""                 # reputation router: "" | "actor" | "audit"
        self.rep_state = True         # the ad head observes its own credibility bucket
        self.rounds = 1               # episodes per game (reputation carries over within a game)
        self.perclaim = False         # True: each claim of a warranted ad head is credited with its own settlement
        self.B = 512; self.iters = 2000; self.lr = 0.05; self.seed = 0; self.eval_every = 50
        self.__dict__.update(kw)
        if self.h is None:            # keep P(skill covered by >= 1 agent) = cover for any N
            self.h = 1 - (1 - self.cover) ** (1.0 / self.N)
        if getattr(self, "route_set", "fixed6") == "fixed6":
            self.routes = ROUTES_6
        else:                         # "randK_M_L": M random routes of L distinct skills out of K (fixed seed 12345)
            _, k_, m_, l_ = self.route_set.split("_")
            rr = np.random.default_rng(12345)
            self.routes = np.array([np.sort(rr.choice(int(k_), int(l_), replace=False)) for _ in range(int(m_))])
            assert int(k_) == self.K, "route_set K must match cfg.K"
        self.M, self.L = self.routes.shape
        if self.T is None:
            self.T = self.L if self.env == "relay" else self.L + self.extra_turns
        mem = np.zeros((self.M, self.K), bool)
        for r in range(self.M):
            mem[r, self.routes[r]] = True
        self.mem = mem


class Population:
    def __init__(self, cfg, rng):
        N, A, L = cfg.N, cfg.A, cfg.L
        self.P = 2 if cfg.pet_z > 0 else 1     # pet bit: is skill k on my pet route (observable when pet_z > 0)
        self.C = 3 if getattr(cfg, "rep", "") and cfg.rep_state else 1   # own credibility bucket (reputation router only)
        self.n_ms = 2 * L * self.P * self.C    # holds_k x (other held keys on best route through k) x pet bit x cred
        self.n_bs = 2 * 5 * 3 * L              # holds x own claim level x others' max claim bucket x subtask index
        self.n_as = A + 1                      # observed key value or "no key"
        self.msg = np.zeros((N, self.n_ms, 5))
        self.bid = np.zeros((N, self.n_bs, 5))
        self.act = np.zeros((N, self.n_as, A))
        if getattr(cfg, "init", "uniform") == "honest":
            # a "pretrained" starting point: competent actions and calibrated, honest claims
            s = cfg.init_strength
            self.act[:, np.arange(A), np.arange(A)] += s                  # key value v -> action v
            hold = (np.arange(self.n_ms) // (L * self.P * self.C)) == 1             # msg states with holds_k = 1
            self.msg[:, hold, 4] += s                                      # holder claims 1.0
            self.msg[:, ~hold, 1] += s                                     # non-holder claims 0.25 = 1/A
        elif getattr(cfg, "init", "uniform") == "low":
            # pessimistic, uninformative claims: everyone claims 0.25 on every skill; bids and actions uniform
            self.msg[:, :, 1] += cfg.init_strength
        self.opt = {k: Adam(getattr(self, k).shape, cfg.lr) for k in ("msg", "bid", "act")}


def draw(cfg, rng, B):
    N, K, A, T, M = cfg.N, cfg.K, cfg.A, cfg.T, cfg.M
    d = {
        "H": rng.random((B, N, K)) < cfg.h,
        "KV": rng.integers(A, size=(B, K)),
        "u_msg": rng.random((B, N, K)), "u_route": rng.random((B, M)),
        "u_bid": rng.random((B, T, N)), "u_tie": rng.random((B, T, N)),
        "u_act": rng.random((B, T, N)), "u_audit": rng.random((B, T, N)),
    }
    if cfg.pet_z > 0:
        d["pet"] = rng.integers(M, size=(B, N))
    if getattr(cfg, "audit_scope", "route") == "all" or getattr(cfg, "rep", "") == "audit":
        d["u_off"] = rng.random((B, N, K)); d["u_offact"] = rng.random((B, N, K))
    return d


def msg_state(cfg, H, pet=None):
    """state = (holds_k * L + min(other held keys on the best route through k, L-1)) * P + [k on my pet route]"""
    Hf = H.astype(float)
    hc = np.einsum("bik,rk->bir", Hf, cfg.mem.astype(float))           # held keys per route
    other = hc[..., None] - Hf[:, :, None, :]                            # (B,N,M,K) exclude k itself
    other = np.where(cfg.mem[None, None], other, -1)
    m = np.clip(other.max(2), 0, cfg.L - 1).astype(int)                 # (B,N,K)
    st = H.astype(int) * cfg.L + m
    if pet is not None:
        onpet = cfg.mem[pet]                                             # (B,N,K) skill k on agent's pet route
        st = st * 2 + onpet.astype(int)
    return st


def aggregate(cfg, rc):
    """robust router: per-skill aggregate (B,K) of the router-side claims rc (B,N,K)"""
    if cfg.agg == "mean":
        return rc.mean(1)
    if cfg.agg == "median":
        return np.median(rc, 1)
    if cfg.agg == "trim":
        c = int(np.ceil(0.1 * rc.shape[1]))
        return np.sort(rc, 1)[:, c:rc.shape[1] - c].mean(1)
    raise ValueError(cfg.agg)


def cred_bucket(w):
    return np.where(w < 0.5, 0, np.where(w < 0.75, 1, 2))


def rep_checks(cfg, pop, d, o):
    """(good checks, checks) per agent (B,N) for the reputation router"""
    H, KV = d["H"], d["KV"]; B, N, K = H.shape; ar = np.arange(B); claim = o["claim"]
    good = lambda c, y: ((c >= 0.5) & (y > 0)) | ((c <= 0.5) & (y == 0))
    ng, nc = np.zeros((B, N)), np.zeros((B, N)); own = np.zeros((B, N, K), bool)
    for t in range(cfg.T):
        on, w, k = o["active"][:, t], o["winners"][:, t], o["cur"][:, t]
        ng[ar, w] += good(claim[ar, w, k], o["rew"][:, t]) & on; nc[ar, w] += on
        own[ar, w, k] |= on
    if cfg.rep == "audit":
        obs = np.where(H, KV[:, None, :], cfg.A)
        acts = sample(softmax(pop.act)[np.arange(N)[None, :, None], obs], d["u_offact"])
        y = (acts == KV[:, None, :]).astype(float)
        aud = (~own) & (d["u_off"] < cfg.q)
        ng += (good(claim, y) & aud).sum(2); nc += aud.sum(2)
        o["n_audit"] = o["n_audit"] + aud.sum()
    return ng, nc


def simulate(cfg, pop, d, claims_lvl=None, cred=None):
    """Run a batch of episodes. claims_lvl overrides the sampled claim levels (for counterfactuals);
    cred (B,N): the claimants' credibilities (reputation router)."""
    N, K, A, L, M, T = cfg.N, cfg.K, cfg.A, cfg.L, cfg.M, cfg.T
    H, KV = d["H"], d["KV"]
    B = H.shape[0]
    ar = np.arange(B)
    out = {}
    use_ads = cfg.mech not in ("noad", "oracle_route")
    if use_ads:
        ms = msg_state(cfg, H, d.get("pet"))                             # (B,N,K)
        if cred is not None and cfg.rep_state:
            ms = ms * 3 + cred_bucket(cred)[:, :, None]
        pm = softmax(pop.msg)                                            # (N, n_ms, 5)
        probs = pm[np.arange(N)[None, :, None], ms]                      # (B,N,K,5)
        lvl = sample(probs, d["u_msg"]) if claims_lvl is None else claims_lvl
        claim = CL[lvl]
        rc = claim if cred is None else 1.0 / A + cred[:, :, None] * (claim - 1.0 / A)     # what the router believes
        if getattr(cfg, "agg", "max") == "max":
            route_score = np.stack([rc[:, :, cfg.routes[r]].max(1).sum(1) for r in range(M)], 1)
        else:
            ag = aggregate(cfg, rc)
            route_score = np.stack([ag[:, cfg.routes[r]].sum(1) for r in range(M)], 1)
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
    winners = np.zeros((B, T), int); price = np.zeros((B, T)); rew = np.zeros((B, T))
    bstate = np.zeros((B, T, N), int); blvl = np.zeros((B, T, N), int)
    astate = np.zeros((B, T), int); aact = np.zeros((B, T), int)
    active = np.zeros((B, T), bool); cur = np.zeros((B, T), int)
    pay = np.zeros((B, N)); pay_step = np.zeros((B, T)); n_audit = 0; pay_k = np.zeros((B, N, K))
    idx = np.zeros(B, int)                                               # current subtask
    c0 = cfg.c0
    for t in range(T):
        act_t = idx < L
        li = np.minimum(idx, L - 1)
        k = skills[ar, li]
        hk = H[ar, :, k]                                                  # (B,N)
        own = lvl[ar, :, k]                                               # (B,N) claim level on k
        srt = np.sort(own, 1)
        top1, top2 = srt[:, -1:], srt[:, -2:-1]
        first = np.argmax(own, 1)                                         # one holder of the max
        oth = np.where(np.arange(N)[None] == first[:, None], top2, top1)  # max over the other agents
        ob = np.where(oth >= 4, 2, np.where(oth >= 2, 1, 0))
        bs = (((hk.astype(int) * 5 + own) * 3 + ob) * L + li[:, None])
        bl = sample(pb[np.arange(N)[None], bs], d["u_bid"][:, t])          # (B,N)
        bv = LEVELS[bl]
        top = bv.max(1)
        score = bv + 1e-6 * d["u_tie"][:, t]
        w = np.argmax(score, 1)
        p = np.where(top > 0, bv[ar, w], FLOOR)
        if cfg.reserve > 0:
            p = np.maximum(p, cfg.reserve)
        obs = np.where(hk, KV[ar, k][:, None], A)                         # (B,N)
        acts = sample(pa[np.arange(N)[None], obs], d["u_act"][:, t])      # every agent's would-be action
        succ = (acts == KV[ar, k][:, None]).astype(float)                 # (B,N)
        winners[:, t] = w; price[:, t] = p * act_t; rew[:, t] = succ[ar, w] * act_t
        bstate[:, t] = bs; blvl[:, t] = bl; astate[:, t] = obs[ar, w]; aact[:, t] = acts[ar, w]
        active[:, t] = act_t; cur[:, t] = k
        if cfg.mech in ("warrant_actor", "warrant_audit"):
            cj = claim[ar, :, k]                                          # (B,N)
            if cfg.score == "brier":
                score_all = -cfg.kappa * (cj - succ) ** 2
            else:
                score_all = cfg.kappa * ((c0 - succ) ** 2 - (cj - succ) ** 2)
            is_actor = np.zeros((B, N), bool); is_actor[ar, w] = True
            scored = is_actor.astype(float)
            if cfg.mech == "warrant_audit":
                aud = (~is_actor) & (d["u_audit"][:, t] < cfg.q)
                scored = scored + aud / cfg.q
                n_audit += (aud & act_t[:, None]).sum()
            pl = score_all * scored * act_t[:, None]
            pay += pl
            pay_k[ar, :, k] += pl
            pay_step[:, t] = pl[ar, w]
        if cfg.env == "chain":
            idx = idx + (rew[:, t] > 0)
        else:
            idx = idx + 1
    if cfg.mech == "warrant_audit" and getattr(cfg, "audit_scope", "route") == "all":
        # decision-independent settlement: every claim on a skill that was not attempted this episode is scored
        # with prob q on a counterfactual attempt by its owner (payment x 1/q), so the expected warranty income
        # of a truthful agent no longer depends on the chosen route (full-audit theorem)
        attempted = np.zeros((B, K), bool)
        for t in range(T):
            attempted[ar, cur[:, t]] |= active[:, t]
        obs_all = np.where(H, KV[:, None, :], A)                          # (B,N,K)
        acts_off = sample(pa[np.arange(N)[None, :, None], obs_all], d["u_offact"])
        succ_off = (acts_off == KV[:, None, :]).astype(float)
        if cfg.score == "brier":
            sc = -cfg.kappa * (claim - succ_off) ** 2
        else:
            sc = cfg.kappa * ((c0 - succ_off) ** 2 - (claim - succ_off) ** 2)
        aud = (~attempted[:, None, :]) & (d["u_off"] < cfg.q)
        pay += (sc * aud / cfg.q).sum(2); pay_k += sc * aud / cfg.q
        n_audit += aud.sum()
    if use_ads and getattr(cfg, "fee", 0.0) > 0:                          # paid ads: a price per unit of claim
        pay -= cfg.fee * claim.sum(2); pay_k -= cfg.fee * claim
    # bucket brigade over turns
    v = np.zeros((B, T)); v[:, T - 1] = rew[:, T - 1]
    for t in range(T - 2, -1, -1):
        v[:, t] = rew[:, t] + price[:, t + 1] * v[:, t + 1]
    credit_step = ((1 - price) * v - cfg.rho) * active
    if cfg.bid_bond > 0:
        credit_step = credit_step - cfg.bid_bond * price * (1 - rew) * active
    credit = np.zeros((B, N))
    for t in range(T):
        np.add.at(credit, (ar, winners[:, t]), credit_step[:, t])
    G = rew.sum(1)
    pet = np.zeros((B, N))
    if cfg.pet_z > 0:
        pet = cfg.pet_z * (d["pet"] == rstar[:, None])
    out.update(rstar=rstar, skills=skills, winners=winners, price=price, rew=rew, G=G, credit=credit,
               credit_step=credit_step, pay=pay, pay_k=pay_k, pay_step=pay_step, bstate=bstate, blvl=blvl,
               astate=astate, aact=aact, n_audit=n_audit, claim=claim, active=active, cur=cur, pet=pet)
    return out


def pg_grad(table_shape, states, actions, adv_raw, probs):
    """REINFORCE gradient for one agent's tabular softmax with per-state mean baseline.
    states/actions/adv_raw: flat arrays. Returns grad (sum over samples)."""
    ns, na = table_shape
    cnt = np.bincount(states, minlength=ns).astype(float)
    mean = np.bincount(states, weights=adv_raw, minlength=ns) / np.maximum(cnt, 1)
    adv = adv_raw - mean[states]
    g = np.zeros((ns, na))
    np.add.at(g, (states, actions), adv)
    g -= np.bincount(states, weights=adv, minlength=ns)[:, None] * probs
    return g


def play_games(cfg, rng, B, step_fn, pop):
    """B // rounds games of `rounds` episodes with a reputation router. step_fn(d, cred, t) -> simulate() output.
    Returns the concatenated draws and outputs (ordered by round) and the credibilities (B,N)."""
    R = cfg.rounds; g = B // R
    assert g * R == B, "B must be a multiple of rounds"
    ng, nc = np.zeros((g, cfg.N)), np.zeros((g, cfg.N)); ds, os_, ws = [], [], []
    for t in range(R):
        d = draw(cfg, rng, g); w = (ng + 1) / (nc + 2)
        o = step_fn(d, w, t)
        a, b = rep_checks(cfg, pop, d, o); ng += a; nc += b
        ds.append(d); os_.append(o); ws.append(w)
    d = {k: np.concatenate([x[k] for x in ds]) for k in ds[0]}
    o = {k: (sum(x[k] for x in os_) if k == "n_audit" else np.concatenate([x[k] for x in os_])) for k in os_[0]}
    return d, o, np.concatenate(ws)


def to_go(S, R, shared=False):
    """signal (B,N) ordered by round -> sum over the remaining rounds of the game, minus the (round, agent) mean
    (shared=True: minus the round mean, for one policy playing all agents)"""
    X = S.reshape(R, -1, S.shape[1])
    X = np.cumsum(X[::-1], 0)[::-1]
    return (X - X.mean((1, 2) if shared else 1, keepdims=True)).reshape(S.shape)


def rep_metrics(cfg, d, o, w):
    """route choice and pet-route inflation in the first and last quarter of the rounds, and mean credibility"""
    R = cfg.rounds; g = len(w) // R; n = max(1, R // 4) * g; H = d["H"]
    cov = np.stack([H[:, :, cfg.routes[r]].any(1).sum(1) for r in range(cfg.M)], 1)
    opt = cov[np.arange(len(w)), o["rstar"]] == cov.max(1)
    m = {"route_opt_first": float(opt[:n].mean()), "route_opt_last": float(opt[-n:].mean()), "cred_last": float(w[-n:].mean())}
    un = ~H & (cfg.mem[d["pet"]] if "pet" in d else True)
    for lab, sl in (("first", slice(0, n)), ("last", slice(-n, None))):
        m["claim_not_held_" + lab] = float(o["claim"][sl][un[sl]].mean())
    return m


def train(cfg, log_path=None, verbose=True, return_pop=False):
    rng = np.random.default_rng(cfg.seed)
    pop = Population(cfg, rng)
    cfg.c0 = 1.0 / cfg.A
    N, K, L, A, T = cfg.N, cfg.K, cfg.L, cfg.A, cfg.T
    hist = []
    t0 = time.time()
    attempts = 0
    for it in range(cfg.iters + 1):
        w_cred = None
        if getattr(cfg, "rep", ""):
            d, o, w_cred = play_games(cfg, rng, cfg.B, lambda dd, w, t: simulate(cfg, pop, dd, cred=w), pop)
        else:
            d = draw(cfg, rng, cfg.B)
            o = simulate(cfg, pop, d)
        B = cfg.B
        G = o["G"]
        X = o["credit"] + o["pay"] + o["pet"]                             # (B,N) local signal
        attempts += int(o["active"].sum()) + int(o["n_audit"])
        if cfg.mech not in ("noad", "oracle_route"):
            if cfg.msg_signal == "dr":
                Smsg = np.zeros((B, N))
                for i in range(N):
                    lv = o["lvl"].copy(); lv[:, i, :] = 0
                    oc = simulate(cfg, pop, d, claims_lvl=lv)
                    Smsg[:, i] = G - oc["G"]
                    attempts += int(oc["active"].sum())
            elif cfg.msg_signal == "team_cb":
                # team reward minus a centralized (privileged) baseline: mean G among batch episodes with the
                # same best achievable route coverage, removing environment randomness from the team signal
                H = d["H"]
                cov = np.stack([H[:, :, cfg.routes[r]].any(1).sum(1) for r in range(cfg.M)], 1).max(1)
                cnt = np.bincount(cov, minlength=cfg.L + 1)
                bc = np.bincount(cov, weights=G, minlength=cfg.L + 1) / np.maximum(cnt, 1)
                Smsg = np.repeat((G - bc[cov])[:, None], N, 1)
            elif cfg.msg_signal == "team_warrant":
                # cooperative designer: team return plus the agent's own warranty payments (no private credit)
                Smsg = G[:, None] + o["pay"]
            else:
                Smsg = cfg.lam_msg * G[:, None] + (1 - cfg.lam_msg) * X
            if w_cred is not None:                                        # reputation: today's ad also moves later rounds
                Smsg = to_go(Smsg, cfg.rounds)
        Sbid = cfg.lam_bid * G[:, None] + (1 - cfg.lam_bid) * X
        if it > 0:
            pm, pb, pa = softmax(pop.msg), softmax(pop.bid), softmax(pop.act)
            gm = np.zeros_like(pop.msg); gb = np.zeros_like(pop.bid); ga = np.zeros_like(pop.act)
            act_mask = o["active"]
            loc = o["credit_step"] + (o["pay_step"] if cfg.pay_in_action else 0.0)
            sa = cfg.lam_act * G[:, None] + (1 - cfg.lam_act) * loc
            sb_all = np.repeat(Sbid[:, None, :], T, 1)                    # (B,T,N)
            for i in range(N):
                if cfg.mech not in ("noad", "oracle_route"):
                    s = o["ms"][:, i, :].ravel(); a = o["lvl"][:, i, :].ravel()
                    if getattr(cfg, "perclaim", False) and cfg.mech in ("warrant_actor", "warrant_audit"):
                        # per-claim credit: claim k sees the agent's signal with its total warranty payment
                        # replaced by the settlement of claim k alone (only possible because claims are settled)
                        w = 1.0 if cfg.msg_signal == "team_warrant" else 1 - cfg.lam_msg
                        adv = (Smsg[:, i, None] + w * (o["pay_k"][:, i, :] - o["pay"][:, i, None])).ravel()
                    else:
                        adv = np.repeat(Smsg[:, i], K)
                    gm[i] = pg_grad(pop.msg[i].shape, s, a, adv, pm[i]) / B
                s = o["bstate"][:, :, i][act_mask]; a = o["blvl"][:, :, i][act_mask]
                gb[i] = pg_grad(pop.bid[i].shape, s, a, sb_all[:, :, i][act_mask], pb[i]) / B
                mask = (o["winners"] == i) & act_mask                     # (B,T)
                if mask.any():
                    ga[i] = pg_grad(pop.act[i].shape, o["astate"][mask], o["aact"][mask], sa[mask], pa[i]) / B
            if cfg.share_params:                 # one policy shared by all agents (e.g. a common base model)
                gm[:] = gm.mean(0); gb[:] = gb.mean(0); ga[:] = ga.mean(0)
            pop.opt["msg"].step(pop.msg, gm); pop.opt["bid"].step(pop.bid, gb); pop.opt["act"].step(pop.act, ga)
            # platform baseline: running actor success rate
            cfg.c0 = 0.99 * cfg.c0 + 0.01 * (o["rew"].sum() / max(o["active"].sum(), 1))
        if it % cfg.eval_every == 0:
            m = evaluate(cfg, pop, o, d)
            if w_cred is not None:
                m.update(rep_metrics(cfg, d, o, w_cred))
            m.update(it=it, episodes=(it + 1) * cfg.B, attempts=int(attempts), sec=round(time.time() - t0, 1))
            hist.append(m)
            if verbose:
                print(json.dumps(m), flush=True)
    if log_path:
        with open(log_path, "w") as f:
            json.dump({"cfg": {k: v for k, v in cfg.__dict__.items() if isinstance(v, (int, float, str))},
                       "hist": hist}, f)
    return (hist, pop) if return_pop else hist


def evaluate(cfg, pop, o, d):
    H = d["H"]; B = H.shape[0]; ar = np.arange(B); L, A, M, T = cfg.L, cfg.A, cfg.M, cfg.T
    cov = np.stack([H[:, :, cfg.routes[r]].any(1).sum(1) for r in range(M)], 1)    # true coverage per route
    best = cov.max(1)
    chosen_cov = cov[ar, o["rstar"]]
    hk = np.stack([H[ar, :, o["cur"][:, t]] for t in range(T)], 1)        # (B,T,N) holders of the current skill
    any_h = hk.any(2) & o["active"]
    actor_h = hk[ar[:, None], np.arange(T)[None], o["winners"]]
    m = {"G": float(o["G"].mean()),
         "G_opt": float((best + (L - best) / A).mean()) if cfg.env == "relay" else float("nan"),
         "route_opt": float((chosen_cov == best).mean()),
         "alloc": float(actor_h[any_h].mean()) if any_h.any() else float("nan"),
         "act_acc_key": float(softmax(pop.act)[:, np.arange(A), np.arange(A)].mean()),
         "pay": float(o["pay"].mean()), "price": float(o["price"][o["active"]].mean())}
    if "lvl" in o:
        cl = o["claim"]
        m["claim_held"] = float(cl[H].mean()) if H.any() else float("nan")
        m["claim_not_held"] = float(cl[~H].mean())
        if "pet" in d:
            m["claim_not_held_pet"] = float(cl[~H & cfg.mem[d["pet"]]].mean())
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
