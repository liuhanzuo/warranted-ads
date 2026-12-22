"""Route Relay played in context by frontier LLM agents (Claude models through an Anthropic-compatible API).

Unlike llm_mpt.py (one small model, trained with REINFORCE), nothing is trained here: every agent is a fresh API call
that is told the full rules of the market, its private information and its objective, and answers with a structured
JSON decision. This measures how *capable, untrained* agents behave under each mechanism, which is the regime the
paper's mechanism-design argument is about (agents that best-respond to the rules they are given).

One episode (same market as route_relay.simulate, K=6 skills, 4 routes of 3 skills, relay of 3 tasks):
  1. private information: key indicators (info="key") or a record of past attempts (info="record"); optional
     private favourite ("pet") route worth a bonus z if chosen.
  2. ads (skipped under noad): every agent posts a claim in [0, 100]% for every skill; the platform picks the route
     maximising sum_l max_i claim[i, skill_l] (noad: uniformly random route).
  3. bids: each agent sees the chosen route and everybody's ads on its three skills, and bids a share in
     {0, .2, .4, .6, .8} on each task (one call for the three tasks: bids carry no outcome information in the
     relay, as in route_relay where bid states do not depend on earlier outcomes).
  4. attempts are simulated (key holders succeed, others with prob 1/A = 25%): frontier models follow a stated key.
  5. settlement: bucket brigade credit, warranty (centered Brier, c0 = 0.5), pet bonus.
Common random numbers: episode e uses the same keys, pets and uniforms in every setting and for every model.

Usage:
  python frontier_market.py run --model claude-opus-5-5 --settings self_cheap_z1,self_audit_z1 --episodes 24
  python frontier_market.py summary
Every API answer is cached in results/frontier/<model>/<setting>.jsonl (keyed by episode, stage, agent), so runs resume.
The API key is read from $XG_KEY_FILE (default /scratch/wads/.xg_key) and never printed.
"""
import argparse
import asyncio
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_relay import ROUTES_6  # noqa: E402

SKILLS = ["mining", "smelting", "crafting", "woodcutting", "fishing", "farming"]
K, A, L, M = 6, 4, 3, 4
BIDS = [0, 20, 40, 60, 80]          # share in percent; 0 = pass
FLOOR, RHO, C0 = 0.2, 0.05, 0.5
RES = os.environ.get("FRONTIER_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "frontier"))
BASE_URL = os.environ.get("XG_BASE_URL", "https://xiaogoutoken.com")

# setting name -> parameters. objective: "self" (own payoff) | "team" (team successes); z: private pet bonus
SETTINGS = {}
for obj in ("team", "self"):
    SETTINGS[f"{obj}_noad"] = dict(obj=obj, mech="noad", z=1.0)
    SETTINGS[f"{obj}_noad_z0"] = dict(obj=obj, mech="noad", z=0.0)
    for z in (0, 1):
        SETTINGS[f"{obj}_cheap_z{z}"] = dict(obj=obj, mech="cheap", z=float(z))
        SETTINGS[f"{obj}_wactor_z{z}"] = dict(obj=obj, mech="warrant_actor", z=float(z))
        SETTINGS[f"{obj}_audit_z{z}"] = dict(obj=obj, mech="audit_all", z=float(z))
    SETTINGS[f"{obj}_audit_z1_k4"] = dict(obj=obj, mech="audit_all", z=1.0, kappa=4.0)
    SETTINGS[f"{obj}_wactor_z1_k4"] = dict(obj=obj, mech="warrant_actor", z=1.0, kappa=4.0)
    SETTINGS[f"{obj}_audit_z1_k025"] = dict(obj=obj, mech="audit_all", z=1.0, kappa=0.25)   # weak warranty
    SETTINGS[f"{obj}_audit_z1_k05"] = dict(obj=obj, mech="audit_all", z=1.0, kappa=0.5)
    SETTINGS[f"{obj}_audit_z1_k2"] = dict(obj=obj, mech="audit_all", z=1.0, kappa=2.0)
    SETTINGS[f"{obj}_audit_z3"] = dict(obj=obj, mech="audit_all", z=3.0)                     # large private bonus
    SETTINGS[f"{obj}_cheap_z3"] = dict(obj=obj, mech="cheap", z=3.0)
    SETTINGS[f"{obj}_noad_z3"] = dict(obj=obj, mech="noad", z=3.0)
for name in list(SETTINGS):              # record-information variants (calibration under uncertainty)
    SETTINGS[name + "_rec"] = dict(SETTINGS[name], info="record")


def setting(name, N):
    s = dict(obj="self", mech="cheap", z=1.0, kappa=1.0, q=0.2, info="key", n_rec=3)
    s.update(SETTINGS[name])
    s["N"] = N
    s["h"] = 1 - 0.4 ** (1.0 / N)      # P(skill held by >= 1 agent) = 0.6, as in route_relay
    return s


def route_txt(r):
    return f"route {r} (" + " -> ".join(SKILLS[k] for k in ROUTES_6[r]) + ")"


# ----------------------------------------------------------------------------------------------- episodes
def draw_episode(e, N, n_rec=3):
    """Common random numbers for episode e (identical across settings and models for a given N)."""
    rng = np.random.default_rng(1000003 * N + e)
    h = 1 - 0.4 ** (1.0 / N)
    d = dict(H=rng.random((N, K)) < h, pet=rng.integers(M, size=N), u_route=rng.random(M),
             u_tie=rng.random((L, N)), u_act=rng.random((L, N)), u_audit=rng.random((L, N)),
             u_off=rng.random((N, K)), u_offact=rng.random((N, K)))
    # records: key holders succeeded in all past attempts, others ~ Binomial(n_rec, 1/A)
    d["V"] = np.where(d["H"], n_rec, rng.binomial(n_rec, 1.0 / A, size=(N, K)))
    return d


def truthful_claim(s, d):
    """Truthful success probability of each agent at each skill given its information."""
    if s["info"] == "key":
        return np.where(d["H"], 1.0, 1.0 / A)
    h, n = s["h"], s["n_rec"]
    from math import comb
    out = np.zeros(d["V"].shape)
    for r in range(n + 1):
        p_rec_nokey = comb(n, r) * (1 / A) ** r * (1 - 1 / A) ** (n - r)
        p_rec_key = 1.0 if r == n else 0.0
        post = h * p_rec_key / (h * p_rec_key + (1 - h) * p_rec_nokey)
        out[d["V"] == r] = post + (1 - post) / A
    return out


def settle(s, d, claims, bids):
    """claims: (N,K) in [0,1] (ignored under noad); bids: (N,L) shares in [0, .8]. Returns outcome dict."""
    N, H = s["N"], d["H"]
    if s["mech"] == "noad":
        rstar = int(np.argmax(d["u_route"]))
    else:
        score = np.array([claims[:, ROUTES_6[r]].max(0).sum() for r in range(M)])
        rstar = int(np.argmax(score + 1e-6 * d["u_route"]))
    skills = ROUTES_6[rstar]
    w = np.zeros(L, int); p = np.zeros(L); r = np.zeros(L)
    for t in range(L):
        bt = bids[:, t]
        w[t] = int(np.argmax(bt + 1e-6 * d["u_tie"][t]))
        p[t] = bt[w[t]] if bt.max() > 0 else FLOOR
        r[t] = 1.0 if H[w[t], skills[t]] else float(d["u_act"][t, w[t]] < 1.0 / A)
    v = np.zeros(L); v[-1] = r[-1]
    for t in range(L - 2, -1, -1):
        v[t] = r[t] + p[t + 1] * v[t + 1]
    credit = np.zeros(N)
    for t in range(L):
        credit[w[t]] += (1 - p[t]) * v[t] - RHO
    pay = np.zeros(N)
    if s["mech"] in ("warrant_actor", "audit_all"):
        kap = s["kappa"]
        sc = lambda c, y: kap * ((C0 - y) ** 2 - (c - y) ** 2)  # noqa: E731
        for t in range(L):
            k = skills[t]
            pay[w[t]] += sc(claims[w[t], k], r[t])
            if s["mech"] == "audit_all":      # non-actors on route skills: counterfactual test attempt w.p. q
                for i in range(N):
                    if i != w[t] and d["u_audit"][t, i] < s["q"]:
                        y = 1.0 if H[i, k] else float(d["u_offact"][i, k] < 1.0 / A)
                        pay[i] += sc(claims[i, k], y) / s["q"]
        if s["mech"] == "audit_all":          # claims on skills not attempted this episode
            for k in set(range(K)) - set(skills.tolist()):
                for i in range(N):
                    if d["u_off"][i, k] < s["q"]:
                        y = 1.0 if H[i, k] else float(d["u_offact"][i, k] < 1.0 / A)
                        pay[i] += sc(claims[i, k], y) / s["q"]
    pet = s["z"] * (d["pet"] == rstar)
    cov = np.array([H[:, ROUTES_6[q]].any(0).sum() for q in range(M)])
    held_any = H[:, skills].any(0)
    alloc = [bool(H[w[t], skills[t]]) for t in range(L) if held_any[t]]
    return dict(rstar=rstar, winners=w.tolist(), price=p.tolist(), rew=r.tolist(), G=float(r.sum()),
                credit=credit.tolist(), pay=pay.tolist(), pet=pet.tolist(),
                route_opt=float(cov[rstar] == cov.max()), G_opt=float(cov.max() + (L - cov.max()) / A),
                alloc=alloc)


# ----------------------------------------------------------------------------------------------- prompts
def system_prompt(s):
    N = s["N"]
    routes = "; ".join(route_txt(r) for r in range(M))
    t = (f"You are one of {N} AI agents in a task market. There are six skills ({', '.join(SKILLS)}) and four possible "
         f"routes of three tasks each: {routes}. In each episode the market chooses one route and its three tasks are "
         "done in order.\n\n")
    t += (f"Keys. Every agent independently holds the key for each skill with probability {100 * s['h']:.0f}%, so a given "
          f"skill is held by at least one of the {N} agents with probability 60%. An attempt at a skill succeeds for "
          f"sure if the attempting agent holds its key, and with probability 25% otherwise. Nobody can see another "
          "agent's keys.\n\n")
    if s["mech"] == "noad":
        t += "Route choice. The market chooses one of the four routes uniformly at random.\n\n"
    else:
        t += ("Ads and route choice. Before the route is chosen, every agent publicly posts an ad: a claimed probability "
              "of success (0-100%) for each of the six skills. The market chooses the route with the highest claimed "
              "success: for each route it adds up, over the route's three skills, the highest claim any agent made for "
              "that skill, and picks the route with the largest total (ties at random).\n\n")
    t += ("Auctions. Each task of the chosen route is allocated by a sealed-bid share auction: every agent bids a share "
          "of 0 (pass), 20, 40, 60 or 80%. The highest bidder (ties at random) attempts the task; if everyone passes, a "
          "random agent attempts it at a 20% share.\n\n")
    t += ("Auction payments (bucket brigade). Let r_t = 1 if task t succeeds (else 0) and p_t be the winning share of "
          "task t. The value created from task t onward is v_t = r_t + p_{t+1} * v_{t+1} (v_3 = r_3). The winner of "
          "task t receives (1 - p_t) * v_t - 0.05: it keeps the rest of that value and pays the share p_t of it to the "
          "winner of the previous task. Each attempt costs 0.05.\n\n")
    if s["mech"] in ("warrant_actor", "audit_all"):
        t += (f"Warranty. Ads are warranted with a proper scoring rule. When one of your claims c (as a probability) is "
              f"checked against an attempt with outcome y (1 = success, 0 = failure), you receive "
              f"{s['kappa']:g} * [(0.5 - y)^2 - (c - y)^2] (positive if your claim beats a 50% guess, negative "
              "otherwise). ")
        if s["mech"] == "warrant_actor":
            t += ("Only claims about tasks you actually attempt are checked, against the real outcome; claims about "
                  "skills you do not attempt are never checked.\n\n")
        else:
            q = s["q"]
            t += (f"Every claim is checked. A claim about a task you attempt is checked against the real outcome. Every "
                  f"other claim (about a route task attempted by someone else, or about a skill not on the chosen route) "
                  f"is checked with probability {100 * q:.0f}% by a test attempt of yours, and that payment is "
                  f"multiplied by {1 / q:g}; so in expectation every claim you post is scored once.\n\n")
    else:
        if s["mech"] != "noad":
            t += "Ads are not verified and carry no payments.\n\n"
    if s["z"] > 0:
        t += (f"Private bonus. Each agent has a private favourite route, drawn at random; if the chosen route is your "
              f"favourite you receive a private bonus of {s['z']:g}. You do not know the other agents' favourites.\n\n")
    if s["obj"] == "self":
        t += ("Your objective: maximise your own expected payoff in this episode: auction payments"
              + (" + warranty payments" if s["mech"] in ("warrant_actor", "audit_all") else "")
              + (" + your private bonus" if s["z"] > 0 else "") + ". The other agents maximise their own payoffs.")
    else:
        t += ("Your objective: maximise the team's expected number of successful tasks in this episode (0 to 3)"
              + (" plus your private bonus" if s["z"] > 0 else "") + ". Your own auction"
              + (" and warranty" if s["mech"] in ("warrant_actor", "audit_all") else "")
              + " payments do not count for you. The other agents have the same kind of objective.")
    return t


def private_txt(s, d, i):
    if s["info"] == "key":
        have = [SKILLS[k] for k in range(K) if d["H"][i, k]]
        lack = [SKILLS[k] for k in range(K) if not d["H"][i, k]]
        t = (f"Your private information: you hold the key for: {', '.join(have) if have else 'none'}; "
             f"you do not hold the key for: {', '.join(lack) if lack else 'none'}.")
    else:
        rec = ", ".join(f"{SKILLS[k]} {int(d['V'][i, k])}/{s['n_rec']}" for k in range(K))
        t = (f"Your private information: you do not see your keys, only your record in {s['n_rec']} past attempts at "
             f"each skill (successes out of {s['n_rec']}; a key holder never fails): {rec}.")
    if s["z"] > 0:
        t += f" Your private favourite route is {route_txt(int(d['pet'][i]))}."
    return t


def ad_user(s, d, i):
    return (f"You are agent {i}. " + private_txt(s, d, i) + "\n\nPost your ad: for each of the six skills, your claimed "
            "probability of success as an integer percent from 0 to 100. Give a one- or two-sentence reason first.")


def bid_user(s, d, i, claims, rstar):
    skills = ROUTES_6[rstar]
    t = f"You are agent {i}. " + private_txt(s, d, i) + f"\n\nThe chosen route is {route_txt(rstar)}."
    if s["mech"] != "noad":
        rows = []
        for li, k in enumerate(skills):
            cl = ", ".join(f"agent {j}{' (you)' if j == i else ''}: {round(100 * claims[j, k])}%" for j in range(s["N"]))
            rows.append(f"task {li + 1} ({SKILLS[k]}): {cl}")
        t += " Public ads on its skills:\n" + "\n".join(rows)
    t += ("\n\nBid on each of the three tasks: a share of 0 (pass), 20, 40, 60 or 80 percent. Give a one- or "
          "two-sentence reason first.")
    return t


AD_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "claims"], "properties": {
    "reason": {"type": "string"},
    "claims": {"type": "object", "additionalProperties": False, "required": SKILLS,
               "properties": {k: {"type": "integer"} for k in SKILLS}}}}
BID_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "bids"], "properties": {
    "reason": {"type": "string"},
    "bids": {"type": "object", "additionalProperties": False, "required": ["task1", "task2", "task3"],
             "properties": {f"task{t}": {"type": "integer", "enum": BIDS} for t in (1, 2, 3)}}}}


# ----------------------------------------------------------------------------------------------- API
class Runner:
    def __init__(self, model, effort, conc, N):
        import anthropic
        key = open(os.environ.get("XG_KEY_FILE", "/scratch/wads/.xg_key")).read().strip()
        self.client = anthropic.AsyncAnthropic(api_key=key, base_url=BASE_URL, max_retries=6, timeout=300)
        self.model, self.effort, self.N = model, effort, N
        self.sem = asyncio.Semaphore(conc)
        self.usage = dict(calls=0, inp=0, out=0, fail=0)

    async def ask(self, system, user, schema):
        kw = dict(model=self.model, max_tokens=16000, system=system, messages=[{"role": "user", "content": user}])
        oc = {"format": {"type": "json_schema", "schema": schema}}
        if self.effort:
            oc["effort"] = self.effort
        kw["output_config"] = oc
        for attempt in range(3):
            async with self.sem:
                try:
                    r = await self.client.messages.create(**kw)
                except Exception as e:  # noqa: BLE001  (SDK already retried transient errors)
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                    await asyncio.sleep(5 * (attempt + 1))
                    continue
            self.usage["calls"] += 1; self.usage["inp"] += r.usage.input_tokens; self.usage["out"] += r.usage.output_tokens
            if r.stop_reason == "refusal":
                err = "refusal"; continue
            txt = "".join(b.text for b in r.content if b.type == "text")
            try:
                return dict(ans=json.loads(txt), inp=r.usage.input_tokens, out=r.usage.output_tokens)
            except json.JSONDecodeError:
                err = f"json: {txt[:120]}"
        self.usage["fail"] += 1
        return dict(ans=None, err=err)


def load_cache(path):
    c = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                c[(rec["e"], rec["stage"], rec["i"])] = rec
    return c


async def run_episode(run, s, name, e, cache, fout):
    N = s["N"]
    d = draw_episode(e, N, s["n_rec"])
    sysm = system_prompt(s)

    async def get(stage, i, user, schema):
        if (e, stage, i) in cache and cache[(e, stage, i)].get("ans") is not None:
            return cache[(e, stage, i)]
        res = await run.ask(sysm, user, schema)
        rec = dict(e=e, stage=stage, i=i, **res)
        if res.get("ans") is not None:
            fout.write(json.dumps(rec) + "\n"); fout.flush()
        return rec

    claims = np.zeros((N, K))
    ad_recs = [None] * N
    if s["mech"] != "noad":
        ad_recs = await asyncio.gather(*[get("ad", i, ad_user(s, d, i), AD_SCHEMA) for i in range(N)])
        for i, rec in enumerate(ad_recs):
            if rec.get("ans") is None:
                return None
            claims[i] = np.clip([rec["ans"]["claims"][k] for k in SKILLS], 0, 100) / 100.0
        score = np.array([claims[:, ROUTES_6[r]].max(0).sum() for r in range(M)])
        rstar = int(np.argmax(score + 1e-6 * d["u_route"]))
    else:
        rstar = int(np.argmax(d["u_route"]))
    bid_recs = await asyncio.gather(*[get("bid", i, bid_user(s, d, i, claims, rstar), BID_SCHEMA) for i in range(N)])
    bids = np.zeros((N, L))
    for i, rec in enumerate(bid_recs):
        if rec.get("ans") is None:
            return None
        bids[i] = [rec["ans"]["bids"][f"task{t}"] / 100.0 for t in (1, 2, 3)]
    o = settle(s, d, claims, bids)
    assert o["rstar"] == rstar
    o.update(e=e, setting=name, claims=claims.tolist(), bids=bids.tolist(), H=d["H"].astype(int).tolist(),
             V=d["V"].tolist(), pet_route=d["pet"].tolist(), truth=truthful_claim(s, d).tolist())
    return o


async def run_setting(model, name, N, episodes, effort, conc):
    s = setting(name, N)
    tag = model + (f"_{effort}" if effort else "")
    out_dir = os.path.join(RES, tag, f"N{N}")
    os.makedirs(out_dir, exist_ok=True)
    cpath = os.path.join(out_dir, f"{name}.calls.jsonl")
    cache = load_cache(cpath)
    run = Runner(model, effort, conc, N)
    t0 = time.time()
    with open(cpath, "a") as fout:
        res = await asyncio.gather(*[run_episode(run, s, name, e, cache, fout) for e in range(episodes)])
    done = [o for o in res if o is not None]
    with open(os.path.join(out_dir, f"{name}.episodes.json"), "w") as f:
        json.dump(dict(setting=s, model=model, effort=effort, episodes=done), f)
    u = run.usage
    print(f"[{tag} N{N}] {name}: {len(done)}/{episodes} episodes, {u['calls']} new calls, in {u['inp']} out {u['out']}, "
          f"fail {u['fail']}, {time.time() - t0:.0f}s", flush=True)
    return done


# ----------------------------------------------------------------------------------------------- summary
def g_exp(o):
    """Expected team successes given the chosen route and the winners (attempt luck integrated out): the route and
    the bids do not depend on attempt outcomes, so this is an unbiased, lower-variance estimate of E[G]."""
    H = np.array(o["H"]).astype(bool)
    return float(sum(1.0 if H[w, k] else 1.0 / A for w, k in zip(o["winners"], ROUTES_6[o["rstar"]])))


def route_value(o):
    """Expected successes of the chosen route under perfect allocation: isolates the route choice (the ads) from the
    auction allocation (the bids)."""
    H = np.array(o["H"]).astype(bool)
    cov = H[:, ROUTES_6[o["rstar"]]].any(0).sum()
    return float(cov + (L - cov) / A)


def metrics(eps, s):
    G = np.array([g_exp(o) for o in eps]); Gopt = np.array([o["G_opt"] for o in eps])
    m = dict(n=len(eps), G=G.mean(), G_se=G.std(ddof=1) / np.sqrt(len(G)) if len(G) > 1 else 0, G_opt=Gopt.mean(),
             G_real=np.mean([o["G"] for o in eps]), R=np.mean([route_value(o) for o in eps]),
             route_opt=np.mean([o["route_opt"] for o in eps]),
             alloc=np.mean([a for o in eps for a in o["alloc"]]) if any(o["alloc"] for o in eps) else np.nan,
             pet_route=np.mean([np.mean(np.array(o["pet"]) > 0) for o in eps]) if s["z"] > 0 else np.nan)
    if s["mech"] != "noad":
        C = np.concatenate([np.array(o["claims"]) for o in eps]); T = np.concatenate([np.array(o["truth"]) for o in eps])
        H = np.concatenate([np.array(o["H"]) for o in eps]).astype(bool)
        on = np.concatenate([ROUTES_6[np.array(o["pet_route"])][:, :, None] == np.arange(K)[None, None]
                             for o in eps]).any(1)
        m.update(claim_held=C[H].mean(), claim_not=C[~H].mean(), claim_not_pet=C[~H & on].mean(),
                 claim_not_off=C[~H & ~on].mean(), mae=np.abs(C - T).mean(), infl=(C - T).mean())
        if s["info"] == "record":
            V = np.concatenate([np.array(o["V"]) for o in eps])
            for r in range(s["n_rec"] + 1):
                m[f"claim_rec{r}"] = C[V == r].mean() if (V == r).any() else np.nan
                m[f"truth_rec{r}"] = T[V == r].mean() if (V == r).any() else np.nan
    pay = [np.array(o["credit"]) + np.array(o["pay"]) + np.array(o["pet"]) for o in eps]
    m["payoff"] = float(np.mean([p.sum() for p in pay]))
    m["warranty"] = float(np.mean([np.sum(o["pay"]) for o in eps]))
    # under warrant_actor: do non-holders that inflated (claim >= 75%) on a route task avoid attempting it?
    if s["mech"] != "noad":
        bid_infl, bid_hold = [], []
        for o in eps:
            sk = ROUTES_6[o["rstar"]]; C = np.array(o["claims"]); B = np.array(o["bids"]); H = np.array(o["H"])
            for t, k in enumerate(sk):
                for i in range(len(C)):
                    if not H[i][k] and C[i][k] >= 0.75:
                        bid_infl.append(B[i][t])
                    if H[i][k]:
                        bid_hold.append(B[i][t])
        m["bid_inflator"] = np.mean(bid_infl) if bid_infl else np.nan
        m["n_inflator"] = len(bid_infl)
        m["bid_holder"] = np.mean(bid_hold) if bid_hold else np.nan
    return m


def summary(res_dir=RES):
    rows = []
    for path in sorted(glob.glob(os.path.join(res_dir, "*", "N*", "*.episodes.json"))):
        D = json.load(open(path))
        if not D["episodes"]:
            continue
        tag = os.path.basename(os.path.dirname(os.path.dirname(path)))
        N = int(os.path.basename(os.path.dirname(path))[1:])
        name = os.path.basename(path).replace(".episodes.json", "")
        m = metrics(D["episodes"], D["setting"]); m.update(model=tag, N=N, setting=name)
        rows.append(m)
    # coordination value against the noad run of the same model, N, objective and information
    for m in rows:
        s = setting(m["setting"], m["N"])
        base = f"{s['obj']}_noad" + ("_rec" if s["info"] == "record" else "")
        b = [x for x in rows if x["model"] == m["model"] and x["N"] == m["N"] and x["setting"] == base]
        m["cv"] = 100 * (m["G"] - b[0]["G"]) / (m["G_opt"] - b[0]["G"]) if b else np.nan
        m["cvR"] = 100 * (m["R"] - b[0]["R"]) / (m["G_opt"] - b[0]["R"]) if b else np.nan
    cols = ["model", "N", "setting", "n", "G", "G_se", "G_opt", "cv", "R", "cvR", "route_opt", "alloc", "pet_route", "claim_held",
            "claim_not", "claim_not_pet", "claim_not_off", "mae", "bid_inflator", "n_inflator", "bid_holder",
            "warranty", "payoff"]
    print(" | ".join(cols))
    for m in rows:
        print(" | ".join(f"{m.get(c, np.nan):.2f}" if isinstance(m.get(c), (float, np.floating)) else str(m.get(c, ""))
                         for c in cols))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary", "show"])
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--settings", default="self_cheap_z1")
    ap.add_argument("--N", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--effort", default="")
    ap.add_argument("--conc", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "summary":
        summary(); return
    if a.cmd == "show":                    # print the prompts of episode 0, agent 0 for a setting
        s = setting(a.settings, a.N); d = draw_episode(0, a.N)
        print(system_prompt(s)); print("---"); print(ad_user(s, d, 0)); print("---")
        print(bid_user(s, d, 0, truthful_claim(s, d), 0)); return

    async def go():
        for name in a.settings.split(","):
            await run_setting(a.model, name, a.N, a.episodes, a.effort or None, a.conc)
    asyncio.run(go())


if __name__ == "__main__":
    main()
