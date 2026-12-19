import json, sys, numpy as np
from route_relay import Config, train
base = json.loads(sys.argv[1]); confs = json.loads(sys.argv[2])
for name, c in confs:
    kw = dict(lam_act=0.0, iters=800, eval_every=50); kw.update(base); kw.update(c)
    rows = [train(Config(seed=s, **kw), verbose=False) for s in range(3)]
    last = lambda key: np.nanmean([np.mean([e.get(key, np.nan) for e in h[-5:]]) for h in rows])
    print(f"{name:22s} G={last('G'):.3f} route_opt={last('route_opt'):.3f} alloc={last('alloc'):.3f} "
          f"price={last('price'):.2f} claim(h/n)={last('claim_held'):.2f}/{last('claim_not_held'):.2f}", flush=True)
