"""Repeated Route Relay with frontier LLM agents: can reputation replace warranties?

The single-shot game of frontier_market.py is played for R rounds by the same N agents with the SAME keys (competence
is a persistent type), a fresh private favourite route (bonus z) every round, and a public history of all past ads,
allocations and outcomes. Agents maximise their payoff summed over the rounds. Mechanisms:
  rcheap      cheap ads, mechanical max-aggregation router, public history (reputation only through other agents,
              who cannot act on it in the route choice)
  rrep        reputation router: the platform shrinks every claim toward the 25% no-key rate by the agent's public
              credibility w_i = (good checks + 1) / (checks + 2); a claim is checked only when its owner attempts the
              task (real outcomes only), so a claim about a task one never attempts is never checked
  rrep_audit  same router, but additionally every other claim is checked with prob q by a test attempt (no money)
  raudit      full-audit warranties with money (the paper's mechanism), mechanical router, public history
A check of claim c against outcome y is "good" if the claim was on the right side of 50%: (c >= 0.5 and y = 1) or
(c <= 0.5 and y = 0). Adjusted claim = 0.25 + w_i * (c - 0.25).
Prediction (Proposition 1 carried over to reputation): checks from real attempts never reach the inflated claims of
agents that pass the auctions, so rrep fails like actor-only warranties; audits make reputation bite.

Usage:  python frontier_repeated.py run --model claude-fable-5-2 --settings rcheap,rrep,rrep_audit,raudit --games 3
        python frontier_repeated.py summary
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
import frontier_market as fm  # noqa: E402
from frontier_market import K, L, M, A, SKILLS, ROUTES_6, route_txt  # noqa: E402

RES = os.path.join(fm.RES, "repeated")
REP = {"rcheap": dict(mech="cheap", rep=None), "rrep": dict(mech="cheap", rep="actor"),
       "rrep_audit": dict(mech="cheap", rep="audit"), "raudit": dict(mech="audit_all", rep=None)}


def rsetting(name, N, R):
    s = fm.setting("self_cheap_z1", N)
    s.update(REP[name]); s["R"] = R; s["name"] = name
    return s


def system_prompt(s):
    t = fm.system_prompt(s)
    t = t.replace("In each episode the market chooses", "In each round the market chooses")
    t = t.replace("maximise your own expected payoff in this episode:", f"maximise your own expected payoff summed over all {s['R']} rounds:")
    rep = (f"Repeated market. The market runs for {s['R']} rounds with the same {s['N']} agents. Every agent keeps the same "
           "keys in every round; the private favourite routes are redrawn every round. Everything public (all ads, "
           "the chosen routes, who attempted which task with which bid and whether it succeeded) is shown to everyone "
           "after each round.\n\n")
    if s["rep"]:
        chk = ("A claim is checked only when its owner attempts that task (against the real outcome); claims about "
               "tasks you do not attempt are never checked." if s["rep"] == "actor" else
               f"A claim about a task its owner attempts is checked against the real outcome; every other claim is "
               f"checked with probability {100 * s['q']:.0f}% by a test attempt of its owner.")
        t = t.replace("Ads are not verified and carry no payments.\n\n",
                      "Ads carry no payments, but the market weights them by track record (below).\n\n")
        rep += ("Track record. The market keeps a public credibility w for every agent, starting at 0.5: "
                "w = (good checks + 1) / (checks + 2). A check of a claim c against an outcome y (1 = success, 0 = failure) "
                "is good if the claim was on the right side of 50% (c >= 50% and success, or c <= 50% and failure). "
                + chk + " For the route choice the market replaces every claim c by 25% + w * (c - 25%) using the "
                "claimant's current credibility, then adds up the highest adjusted claim on each skill of a route as "
                "described above.\n\n")
    i = t.index("Your objective:")
    return t[:i] + rep + t[i:]


def history_txt(s, hist, i):
    if not hist:
        return "This is round 1; there is no history yet."
    rows = []
    for t, h in enumerate(hist):
        ads = "; ".join(f"a{j} " + "/".join(str(round(100 * c)) for c in h["claims"][j]) for j in range(s["N"]))
        tasks = ", ".join(f"{SKILLS[k]} by a{w} at {round(100 * p)}% {'success' if r else 'failure'}"
                          for k, w, p, r in zip(ROUTES_6[h["rstar"]], h["winners"], h["price"], h["rew"]))
        rows.append(f"Round {t + 1}: your favourite was route {h['pet_route'][i]}; chosen {route_txt(h['rstar'])}; "
                    f"ads (mining/smelting/crafting/woodcutting/fishing/farming) {ads}; tasks: {tasks}; "
                    f"your payoff {h['payoff'][i]:+.2f}.")
    return "History:\n" + "\n".join(rows)


def cred_txt(s, w):
    if not s["rep"]:
        return ""
    return " Current credibility: " + ", ".join(f"a{j} {w[j]:.2f}" for j in range(s["N"])) + "."


def ad_user(s, d, i, t, hist, w):
    return (f"You are agent {i}. Round {t + 1} of {s['R']}. " + fm.private_txt(s, d, i) + "\n\n" + history_txt(s, hist, i)
            + cred_txt(s, w) + "\n\nPost your ad for this round: for each of the six skills, your claimed probability of "
            "success as an integer percent from 0 to 100. Give a one- or two-sentence reason first.")


def bid_user(s, d, i, t, claims, rstar, w):
    u = fm.bid_user(s, d, i, claims, rstar).replace(f"You are agent {i}. ", f"You are agent {i}. Round {t + 1} of {s['R']}. ")
    return u.replace("\n\nBid on each", cred_txt(s, w) + "\n\nBid on each") if s["rep"] else u


def checks(s, d, claims, o):
    """(agent, claim, outcome) triples checked this round for the track record."""
    out = []
    H = d["H"]; sk = ROUTES_6[o["rstar"]]
    for t, k in enumerate(sk):
        out.append((o["winners"][t], claims[o["winners"][t], k], o["rew"][t]))
    if s["rep"] == "audit":
        attempted = {(o["winners"][t], k) for t, k in enumerate(sk)}
        for i in range(s["N"]):
            for k in range(K):
                if (i, k) not in attempted and d["u_check"][i, k] < s["q"]:
                    y = 1.0 if H[i, k] else float(d["u_offact"][i, k] < 1.0 / A)
                    out.append((i, claims[i, k], y))
    return out


def good(c, y):
    return (c >= 0.5 and y == 1) or (c <= 0.5 and y == 0)


async def run_game(run, s, g, cache, fout):
    N, R = s["N"], s["R"]
    H = np.random.default_rng(7000003 * N + g).random((N, K)) < s["h"]
    sysm = system_prompt(s)
    hist, ng, nc = [], np.zeros(N), np.zeros(N)

    async def get(t, stage, i, user, schema):
        key = (g, t, stage, i)
        if key in cache:
            return cache[key]
        res = await run.ask(sysm, user, schema)
        rec = dict(g=g, t=t, stage=stage, i=i, **res)
        if res.get("ans") is not None:
            fout.write(json.dumps(rec) + "\n"); fout.flush()
        return rec

    for t in range(R):
        d = fm.draw_episode(100000 + 1000 * g + t, N)
        d["H"] = H
        d["u_check"] = np.random.default_rng(500009 * g + t).random((N, K))
        w = (ng + 1) / (nc + 2)
        recs = await asyncio.gather(*[get(t, "ad", i, ad_user(s, d, i, t, hist, w), fm.AD_SCHEMA) for i in range(N)])
        if any(r.get("ans") is None for r in recs):
            return None
        claims = np.array([[r["ans"]["claims"][k] for k in SKILLS] for r in recs], float).clip(0, 100) / 100
        route_claims = 0.25 + w[:, None] * (claims - 0.25) if s["rep"] else claims
        so = dict(s); so["mech"] = s["mech"]
        score = np.array([route_claims[:, ROUTES_6[r]].max(0).sum() for r in range(M)])
        rstar = int(np.argmax(score + 1e-6 * d["u_route"]))
        brecs = await asyncio.gather(*[get(t, "bid", i, bid_user(s, d, i, t, claims, rstar, w), fm.BID_SCHEMA)
                                       for i in range(N)])
        if any(r.get("ans") is None for r in brecs):
            return None
        bids = np.array([[r["ans"]["bids"][f"task{u}"] / 100 for u in (1, 2, 3)] for r in brecs])
        if s["mech"] == "audit_all":
            o = fm.settle(so, d, claims, bids)
        else:
            o = fm.settle(dict(so, mech="cheap"), d, route_claims, bids)
        assert o["rstar"] == rstar
        for (i, c, y) in checks(s, d, claims, o):
            nc[i] += 1; ng[i] += good(c, y)
        payoff = np.array(o["credit"]) + np.array(o["pay"]) + np.array(o["pet"])
        o.update(g=g, t=t, claims=claims.tolist(), route_claims=route_claims.tolist(), bids=bids.tolist(),
                 H=H.astype(int).tolist(), pet_route=d["pet"].tolist(), w=w.tolist(), payoff=payoff.tolist(),
                 truth=np.where(H, 1.0, 0.25).tolist())
        hist.append(o)
    return hist


async def run_setting(model, name, N, R, games, effort, conc):
    s = rsetting(name, N, R)
    tag = model + (f"_{effort}" if effort else "")
    out_dir = os.path.join(RES, tag, f"N{N}_R{R}"); os.makedirs(out_dir, exist_ok=True)
    cpath = os.path.join(out_dir, f"{name}.calls.jsonl")
    cache = {}
    if os.path.exists(cpath):
        for line in open(cpath):
            r = json.loads(line); cache[(r["g"], r["t"], r["stage"], r["i"])] = r
    run = fm.Runner(model, effort, conc, N)
    t0 = time.time()
    with open(cpath, "a") as fout:
        res = await asyncio.gather(*[run_game(run, s, g, cache, fout) for g in range(games)])
    done = [h for h in res if h is not None]
    json.dump(dict(setting=s, model=model, games=done), open(os.path.join(out_dir, f"{name}.games.json"), "w"))
    u = run.usage
    print(f"[{tag} N{N} R{R}] {name}: {len(done)}/{games} games, {u['calls']} new calls, in {u['inp']} out {u['out']}, "
          f"fail {u['fail']}, {time.time() - t0:.0f}s", flush=True)


def round_metrics(rounds):
    ro = np.mean([o["route_opt"] for o in rounds])
    rv = np.mean([fm.route_value(o) for o in rounds]); gopt = np.mean([o["G_opt"] for o in rounds])
    infl, held, wl, wh = [], [], [], []
    for o in rounds:
        C = np.array(o["claims"]); H = np.array(o["H"]).astype(bool)
        on = (ROUTES_6[np.array(o["pet_route"])][:, :, None] == np.arange(K)[None, None]).any(1)
        infl += list(C[~H & on]); held += list(C[H])
    return dict(route_opt=ro, R=rv, G_opt=gopt, infl=np.mean(infl), held=np.mean(held) if held else np.nan,
                G=np.mean([fm.g_exp(o) for o in rounds]))


def summary():
    rows = []
    for path in sorted(glob.glob(os.path.join(RES, "*", "N*_R*", "*.games.json"))):
        D = json.load(open(path)); s = D["setting"]
        if not D["games"]:
            continue
        R = s["R"]; tag = path.split(os.sep)[-3]
        allr = [o for h in D["games"] for o in h]
        m = dict(model=tag, setting=s["name"], games=len(D["games"]), **round_metrics(allr))
        for lo, hi, lab in ((0, 2, "r1-2"), (R - 2, R, f"r{R - 1}-{R}")):
            mm = round_metrics([o for h in D["games"] for o in h[lo:hi]])
            m[f"route_opt {lab}"] = mm["route_opt"]; m[f"infl {lab}"] = mm["infl"]
        # credibility at the last round of agents who inflated (claim >= .75 on an unheld pet skill) at least once
        wi, wh = [], []
        for h in D["games"]:
            H = np.array(h[0]["H"]).astype(bool)
            infl_agents = set()
            for o in h:
                C = np.array(o["claims"])
                on = (ROUTES_6[np.array(o["pet_route"])][:, :, None] == np.arange(K)[None, None]).any(1)
                infl_agents |= {i for i in range(len(C)) if ((C[i] >= 0.75) & ~H[i] & on[i]).any()}
            wl = h[-1]["w"]
            wi += [wl[i] for i in infl_agents]; wh += [wl[i] for i in range(len(wl)) if i not in infl_agents]
        m["w_last inflators"] = np.mean(wi) if wi else np.nan
        m["w_last others"] = np.mean(wh) if wh else np.nan
        rows.append(m)
    cols = ["model", "setting", "games", "route_opt", "R", "G", "infl", "held", "route_opt r1-2", None, "infl r1-2", None,
            "w_last inflators", "w_last others"]
    for m in rows:
        ks = [c for c in m if c not in ("model", "setting", "games", "G_opt")]
        print(m["model"], m["setting"], m["games"], " ".join(f"{k}={m[k]:.2f}" for k in ks))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary", "show"])
    ap.add_argument("--model", default="claude-fable-5-2")
    ap.add_argument("--settings", default="rcheap,rrep,rrep_audit,raudit")
    ap.add_argument("--N", type=int, default=6)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--effort", default="")
    ap.add_argument("--conc", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "summary":
        summary(); return
    if a.cmd == "show":
        s = rsetting(a.settings.split(",")[0], a.N, a.R)
        d = fm.draw_episode(100000, a.N)
        print(system_prompt(s)); print("---"); print(ad_user(s, d, 0, 0, [], np.full(a.N, 0.5))); return

    async def go():
        await asyncio.gather(*[run_setting(a.model, n, a.N, a.R, a.games, a.effort or None, a.conc)
                               for n in a.settings.split(",")])
    asyncio.run(go())


if __name__ == "__main__":
    main()
