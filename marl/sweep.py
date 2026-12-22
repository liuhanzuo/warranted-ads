"""Sweeps for Route Relay, run as sharded CPU jobs.

python sweep.py --sweep scaling --shard 0 --nshards 4 --procs 32
Each run writes results/<sweep>/<run_id>.json (cfg + learning curve). Existing files are skipped (resumable).
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

MECHS = {
    "noad": dict(mech="noad"),
    "oracle_route": dict(mech="oracle_route"),
    "cheap_team": dict(mech="cheap", lam_msg=1.0),
    "cheap_mix": dict(mech="cheap", lam_msg=0.5),
    "cheap_local": dict(mech="cheap", lam_msg=0.0),
    "warrant_actor": dict(mech="warrant_actor", lam_msg=0.0),
    "warrant_audit": dict(mech="warrant_audit", lam_msg=0.0, q=1.0),
    "audit_q0.2": dict(mech="warrant_audit", lam_msg=0.0, q=0.2),
    "dr": dict(mech="cheap", msg_signal="dr"),
    "team_cb": dict(mech="cheap", msg_signal="team_cb"),
    "team_audit": dict(mech="warrant_audit", q=0.2, msg_signal="team_warrant"),
    "audit_all": dict(mech="warrant_audit", lam_msg=0.0, q=0.2, audit_scope="all"),
}
# alternatives to warranties: no payment depends on the outcome of a claim (route_relay.py docstring)
ALT = {f"rep_{r}_r{R}": dict(mech="cheap", lam_msg=0.0, rep=r, rounds=R, q=0.2) for r in ("actor", "audit") for R in (8, 32)}
FEES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
ALT.update({f"fee{f}": dict(mech="cheap", lam_msg=0.0, fee=f) for f in FEES})
ALT.update({f"{g}_{sig}": dict(mech="cheap", lam_msg=lam, agg=g) for g in ("mean", "trim", "median")
            for sig, lam in (("local", 0.0), ("team", 1.0))})
BASE = dict(lam_bid=1.0, lam_act=0.0, B=512, eval_every=50)


def runs_for(sweep):
    out = []
    if sweep == "scaling":
        # lr-tuning + scaling: every mechanism, N, lr, seed
        for N, mech, lr, seed in itertools.product((3, 6, 12, 24), MECHS, (0.02, 0.05, 0.1, 0.2), range(3)):
            iters = 3000
            if mech == "dr" and N == 24:
                iters = 1500
            c = dict(BASE, N=N, lr=lr, seed=seed, iters=iters, **MECHS[mech])
            out.append((f"N{N}_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "main":
        # final comparison on fresh seeds (100..109); every method gets the best of 3 learning rates
        mechs = ["noad", "oracle_route", "cheap_team", "team_cb", "cheap_local", "dr", "warrant_actor",
                 "warrant_audit", "audit_q0.2"]
        for env, N, mech, lr, seed in itertools.product(("relay", "chain"), (3, 6, 12, 24), mechs,
                                                        (0.02, 0.05, 0.1), range(100, 110)):
            iters = 3000 if N <= 6 else 6000
            c = dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=iters, **MECHS[mech])
            out.append((f"{env}N{N}_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "ablation":
        # mechanism ablations at N=12 (relay unless stated), 5 seeds, lr 0.02 / 0.05
        for lr, seed in itertools.product((0.02, 0.05), range(200, 205)):
            b = dict(BASE, N=12, lr=lr, seed=seed, iters=6000, mech="warrant_audit", lam_msg=0.0)
            for kappa in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
                out.append((f"kappa{kappa}_warrant_audit_lr{lr}_s{seed}", dict(b, kappa=kappa, q=0.2)))
            for q in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
                out.append((f"q{q}_warrant_audit_lr{lr}_s{seed}", dict(b, q=q)))
            out.append((f"brier_warrant_audit_lr{lr}_s{seed}", dict(b, q=0.2, score="brier")))
            out.append((f"centered_warrant_audit_lr{lr}_s{seed}", dict(b, q=0.2)))
            out.append((f"chainPayAct_warrant_audit_lr{lr}_s{seed}", dict(b, env="chain", q=0.2, pay_in_action=True)))
            out.append((f"chainNoPayAct_warrant_audit_lr{lr}_s{seed}", dict(b, env="chain", q=0.2)))
        # explicit pet-route bias dose-response at N=6
        for z, mech, lr, seed in itertools.product((0.0, 0.25, 0.5, 1.0, 2.0), ("cheap_local", "warrant_actor", "audit_q0.2", "cheap_team"),
                                                   (0.05, 0.1), range(200, 205)):
            out.append((f"petz{z}_{mech}_lr{lr}_s{seed}", dict(BASE, N=6, lr=lr, seed=seed, iters=3000, pet_z=z, **MECHS[mech])))
    elif sweep == "localmkt":
        # fully local market: bids also trained on local credit (lam_bid=0); warranties on bids (bond) and ads
        for N, lr, seed in itertools.product((3, 6, 12), (0.02, 0.05, 0.1), range(300, 305)):
            iters = 3000 if N <= 6 else 6000
            b = dict(BASE, N=N, lr=lr, seed=seed, iters=iters, lam_bid=0.0)
            for bond in (0.0, 0.5, 1.0, 2.0, 4.0):
                for adname in ("cheap_local", "audit_q0.2"):
                    ad = dict(MECHS[adname])
                    out.append((f"N{N}bond{bond}_{adname}_lr{lr}_s{seed}", dict(b, bid_bond=bond, **ad)))
            out.append((f"N{N}bond2res0.4_audit_q0.2_lr{lr}_s{seed}", dict(b, bid_bond=2.0, reserve=0.4, **MECHS["audit_q0.2"])))
            # reference: MPT-style team-trained bids + team-trained ads
            out.append((f"N{N}teambids_cheap_team_lr{lr}_s{seed}", dict(b, lam_bid=1.0, **MECHS["cheap_team"])))
    elif sweep == "drift":
        # start from a pretrained-like honest population; does training keep the ads honest?
        mechs = ["cheap_team", "team_cb", "cheap_local", "dr", "warrant_actor", "audit_q0.2"]
        for env, N, z, mech, lr, seed in itertools.product(("relay", "chain"), (6, 12, 24), (0.0, 0.5), mechs,
                                                           (0.02, 0.05), range(400, 410)):
            if mech == "dr" and (N == 24 or z > 0):
                continue
            c = dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=3000, init="honest", pet_z=z, **MECHS[mech])
            out.append((f"{env}N{N}z{z}_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "pet":
        # decision-specific private benefit (observable pet route): actor-only vs audited warranties
        mechs = {"cheap_team": MECHS["cheap_team"], "cheap_local": MECHS["cheap_local"],
                 "warrant_actor": MECHS["warrant_actor"], "audit_q0.2": MECHS["audit_q0.2"],
                 "warrant_audit": MECHS["warrant_audit"]}
        for N, init, z, mech, lr, seed in itertools.product((6, 12), ("uniform", "honest"), (0.0, 0.25, 0.5, 1.0, 2.0),
                                                             mechs, (0.05, 0.1), range(500, 505)):
            iters = 3000 if N <= 6 else 6000
            c = dict(BASE, N=N, lr=lr, seed=seed, iters=iters, init=init, pet_z=z, **mechs[mech])
            out.append((f"N{N}{init}z{z}_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "main48":
        # extends "main" to N=48 (difference rewards omitted: 49x rollout cost); same seeds and lr grid
        mechs = ["noad", "oracle_route", "cheap_team", "team_cb", "cheap_local", "warrant_actor", "warrant_audit", "audit_q0.2"]
        for env, mech, lr, seed in itertools.product(("relay", "chain"), mechs, (0.02, 0.05, 0.1), range(100, 110)):
            c = dict(BASE, env=env, N=48, lr=lr, seed=seed, iters=6000, **MECHS[mech])
            out.append((f"{env}N48_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "shared":
        # parameter sharing across agents (one policy, as with a common base model): does it rescue team signals?
        mechs = ["noad", "oracle_route", "cheap_team", "team_cb", "cheap_local", "warrant_actor", "audit_q0.2"]
        for N, mech, lr, seed in itertools.product((6, 12, 24), mechs, (0.02, 0.05, 0.1), range(700, 705)):
            c = dict(BASE, env="relay", N=N, lr=lr, seed=seed, iters=3000 if N <= 6 else 6000, share_params=True, **MECHS[mech])
            out.append((f"sharedN{N}_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "teamaudit":
        # warranties as a learning signal for a cooperative designer: ad head trained on G + own warranty payments
        for env, N, lr, seed in itertools.product(("relay", "chain"), (6, 12, 24, 48), (0.02, 0.05, 0.1), range(100, 110)):
            c = dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=3000 if N <= 6 else 6000, **MECHS["team_audit"])
            out.append((f"{env}N{N}_team_audit_lr{lr}_s{seed}", c))
    elif sweep == "routes10":
        # generality: K=10 skills, 8 random routes of length 3 (irregular overlap; two skills on no route)
        mechs = ["noad", "oracle_route", "cheap_team", "team_cb", "cheap_local", "warrant_actor", "audit_q0.2", "team_audit"]
        for N, mech, lr, seed in itertools.product((6, 12, 24), mechs, (0.02, 0.05, 0.1), range(800, 805)):
            c = dict(BASE, env="relay", N=N, K=10, route_set="rand_10_8_3", lr=lr, seed=seed,
                     iters=3000 if N <= 6 else 6000, **MECHS[mech])
            out.append((f"r10N{N}_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "auditall":
        # decision-independent settlement (every claim scored; off-route claims by audit) in the main, drift,
        # pet and petkappa settings, with the same seeds / lr grids / names as those sweeps
        A = MECHS["audit_all"]
        for env, N, lr, seed in itertools.product(("relay", "chain"), (3, 6, 12, 24, 48), (0.02, 0.05, 0.1), range(100, 110)):
            out.append((f"{env}N{N}_audit_all_lr{lr}_s{seed}", dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=3000 if N <= 6 else 6000, **A)))
        for env, N, lr, seed in itertools.product(("relay", "chain"), (6, 12, 24), (0.02, 0.05), range(400, 410)):
            out.append((f"{env}N{N}z0.0_audit_all_lr{lr}_s{seed}", dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=3000, init="honest", **A)))
        for init, z, lr, seed in itertools.product(("uniform", "honest"), (0.0, 0.25, 0.5, 1.0, 2.0), (0.05, 0.1), range(500, 505)):
            out.append((f"N12{init}z{z}_audit_all_lr{lr}_s{seed}", dict(BASE, N=12, lr=lr, seed=seed, iters=6000, init=init, pet_z=z, **A)))
        for z, kappa, lr, seed in itertools.product((1.0, 2.0, 4.0), (0.5, 1.0, 2.0, 4.0, 8.0), (0.05, 0.1), range(600, 605)):
            out.append((f"N12z{z}k{kappa}_audit_all_lr{lr}_s{seed}", dict(BASE, N=12, lr=lr, seed=seed, iters=6000, pet_z=z, **dict(A, kappa=kappa))))
    elif sweep == "long48":
        # N=48 with a 3x longer budget: do audited ads converge, and do team signals stay at zero?
        mechs = ["noad", "oracle_route", "cheap_team", "team_cb", "warrant_actor", "audit_q0.2", "audit_all", "team_audit"]
        for env, mech, lr, seed in itertools.product(("relay", "chain"), mechs, (0.02, 0.05), range(100, 105)):
            out.append((f"{env}N48L_{mech}_lr{lr}_s{seed}", dict(BASE, env=env, N=48, lr=lr, seed=seed, iters=18000, eval_every=150, **MECHS[mech])))
    elif sweep == "petkappa":
        # full-audit theorem: the stake needed for truthfulness scales with the private benefit z
        for z, kappa, lr, seed in itertools.product((1.0, 2.0, 4.0), (0.5, 1.0, 2.0, 4.0, 8.0), (0.05, 0.1), range(600, 605)):
            c = dict(BASE, N=12, lr=lr, seed=seed, iters=6000, init="uniform", pet_z=z, **MECHS["audit_q0.2"])
            c["kappa"] = kappa
            out.append((f"N12z{z}k{kappa}_audit_q0.2_lr{lr}_s{seed}", c))
    elif sweep == "lowinit":
        # reviewer check of the vanishing-credit theorem's assumption: start every agent from low, uninformative claims (all 0.25)
        mechs = ["cheap_team", "team_cb", "dr", "cheap_local", "warrant_actor", "audit_q0.2", "audit_all"]
        for env, N, mech, lr, seed in itertools.product(("relay", "chain"), (12, 24, 48), mechs, (0.02, 0.05, 0.1),
                                                        range(100, 105)):
            if mech == "dr" and N == 48:
                continue
            c = dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=6000, init="low", **MECHS[mech])
            out.append((f"{env}N{N}low_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "brier":
        # reviewer check: is the actor-only failure caused by the centered score's subsidy? plain Brier, no c0
        for env, N, mech, lr, seed in itertools.product(("relay", "chain"), (24, 48), ("warrant_actor", "audit_q0.2"),
                                                        (0.02, 0.05, 0.1), range(100, 110)):
            c = dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=6000, score="brier", **MECHS[mech])
            out.append((f"{env}N{N}brier_{mech}_lr{lr}_s{seed}", c))
        for z, lr, seed in itertools.product((0.25, 1.0), (0.05, 0.1), range(500, 505)):
            c = dict(BASE, N=12, lr=lr, seed=seed, iters=6000, init="uniform", pet_z=z, score="brier", **MECHS["warrant_actor"])
            out.append((f"N12uniformz{z}brier_warrant_actor_lr{lr}_s{seed}", c))
    elif sweep == "petfine":
        # finer stake grid for the linear-scaling claim (full settlement, full-audit theorem), N=12, uniform start
        for z, r, lr, seed in itertools.product((0.5, 1.0, 2.0, 4.0, 8.0), (0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 2.0),
                                                (0.05, 0.1), range(600, 605)):
            c = dict(BASE, N=12, lr=lr, seed=seed, iters=6000, init="uniform", pet_z=z, **MECHS["audit_all"])
            c["kappa"] = z * r
            out.append((f"N12z{z}r{r}_audit_all_lr{lr}_s{seed}", c))
    elif sweep == "perclaim":
        # per-claim credit for warranted ad heads (each claim sees its own settlement); same seeds as `main`
        for env, N, mech, lr, seed in itertools.product(("relay", "chain"), (12, 24, 48),
                                                        ("warrant_actor", "audit_q0.2", "audit_all", "team_audit"),
                                                        (0.02, 0.05, 0.1), range(100, 110)):
            c = dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=6000, perclaim=True, **MECHS[mech])
            out.append((f"{env}N{N}pc_{mech}_lr{lr}_s{seed}", c))
    elif sweep == "altmain":
        # alternatives to warranties in the `main` setting (same seeds, lr grid, budgets): reputation router, paid ads,
        # robust aggregation (self-interested and team-trained ads)
        for env, N, mech, lr, seed in itertools.product(("relay", "chain"), (3, 6, 12, 24, 48), ALT, (0.02, 0.05, 0.1),
                                                        range(100, 110)):
            if mech == "fee1.0":
                continue
            out.append((f"{env}N{N}_{mech}_lr{lr}_s{seed}", dict(BASE, env=env, N=N, lr=lr, seed=seed,
                                                                 iters=3000 if N <= 6 else 6000, **ALT[mech])))
    elif sweep == "altpet":
        # the same alternatives in the `pet` setting (private route bonus z, N=12, same seeds / lr grid / budgets)
        for init, z, mech, lr, seed in itertools.product(("uniform", "honest"), (0.0, 0.25, 0.5, 1.0, 2.0), ALT, (0.05, 0.1),
                                                         range(500, 505)):
            if mech.endswith("_team") or mech == "fee0.001":
                continue
            out.append((f"N12{init}z{z}_{mech}_lr{lr}_s{seed}", dict(BASE, N=12, lr=lr, seed=seed, iters=6000, init=init,
                                                                    pet_z=z, **ALT[mech])))
    elif sweep == "altfee":
        # extends the paid-ads price grid where altmain / altpet picked its edge: lower prices at large N, higher ones at z >= .5
        for env, N, fee, lr, seed in itertools.product(("relay", "chain"), (24, 48), (0.0001, 0.0003), (0.02, 0.05, 0.1), range(100, 110)):
            out.append((f"{env}N{N}_fee{fee}_lr{lr}_s{seed}", dict(BASE, env=env, N=N, lr=lr, seed=seed, iters=6000, mech="cheap", fee=fee)))
        for init, z, fee, lr, seed in itertools.product(("uniform", "honest"), (0.5, 1.0, 2.0), (3.0, 10.0), (0.05, 0.1), range(500, 505)):
            out.append((f"N12{init}z{z}_fee{fee}_lr{lr}_s{seed}", dict(BASE, N=12, lr=lr, seed=seed, iters=6000, init=init, pet_z=z,
                                                                       mech="cheap", fee=fee)))
    elif sweep == "smoke":
        for mech in ("cheap_local", "warrant_audit"):
            out.append((f"smoke_{mech}", dict(BASE, N=3, iters=100, **MECHS[mech])))
    else:
        raise ValueError(sweep)
    return out


def run_one(args):
    run_id, c, outdir = args
    path = os.path.join(outdir, run_id + ".json")
    if os.path.exists(path):
        return run_id, "skip"
    from route_relay import Config, train
    t = time.time()
    try:
        train(Config(**c), log_path=path + ".tmp", verbose=False)
        os.replace(path + ".tmp", path)
        return run_id, f"ok {time.time() - t:.0f}s"
    except Exception as e:  # keep the sweep going, record the failure
        return run_id, f"FAIL {e!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    outdir = a.outdir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", a.sweep)
    os.makedirs(outdir, exist_ok=True)
    runs = runs_for(a.sweep)
    # heavy runs first so the pool tail is short; shard round-robin
    runs.sort(key=lambda r: -(r[1]["N"] * (r[1]["N"] + 1 if r[1].get("msg_signal") == "dr" else 1) * r[1]["iters"]))
    mine = [(rid, c, outdir) for j, (rid, c) in enumerate(runs) if j % a.nshards == a.shard]
    print(f"sweep={a.sweep} shard={a.shard}/{a.nshards} runs={len(mine)} procs={a.procs}", flush=True)
    with Pool(a.procs) as pool:
        for rid, status in pool.imap_unordered(run_one, mine):
            print(rid, status, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
