import json, sys, numpy as np
from route_relay import Config, train
base = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
confs = [("noad", dict(mech="noad")), ("oracle_route", dict(mech="oracle_route")),
         ("cheap_team", dict(mech="cheap", lam_msg=1.0)), ("cheap_local", dict(mech="cheap", lam_msg=0.0)),
         ("warrant_actor", dict(mech="warrant_actor")), ("warrant_audit", dict(mech="warrant_audit")),
         ("dr", dict(mech="cheap", msg_signal="dr")), ("audit_q0.2", dict(mech="warrant_audit", q=0.2))]
for name, c in confs:
    kw = dict(lam_bid=1.0, lam_act=0.0, iters=1000, eval_every=50); kw.update(base); kw.update(c)
    rows = []
    for seed in range(3):
        h = train(Config(seed=seed, **kw), verbose=False)
        rows.append(h)
    last = lambda key: np.mean([np.mean([e[key] for e in h[-5:]]) for h in rows])
    early = lambda key, i: np.mean([h[i][key] for h in rows])
    print(f"{name:14s} G={last('G'):.3f}/{last('G_opt'):.3f} G@it100={early('G',2):.3f} G@it300={early('G',6):.3f} "
          f"route_opt={last('route_opt'):.3f} alloc={last('alloc'):.3f} "
          f"claim(held/not)={last('claim_held') if 'claim_held' in rows[0][-1] else float('nan'):.2f}/"
          f"{last('claim_not_held') if 'claim_not_held' in rows[0][-1] else float('nan'):.2f} "
          f"attempts/ep={rows[0][-1]['attempts']/rows[0][-1]['episodes']:.1f}", flush=True)
