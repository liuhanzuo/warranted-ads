"""E2 threshold checks: lambda* for M0 monopoly (analytic 0.164) and reserve r* (analytic (c/0.8 - a)/g)."""
import json
from e2_holdup import run

out = {"lam": [], "reserve": []}
for lam in [0.0, 0.1, 0.14, 0.16, 0.18, 0.2, 0.3]:
    r = run("M0_mono", lam); r["lam"] = lam; out["lam"].append(r)
    print(f"M0_mono lam={lam:.2f} effort={r['effort']:.2f} price={r['price']:.2f} G={r['G']:.3f}", flush=True)
for c in [0.15, 0.25, 0.35]:
    rstar = (c / 0.8 - 0.05) / 0.7
    for res in [0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]:
        r = run("M0_mono", 0.0, c=c, reserve=res); r.update({"c": c, "reserve": res, "rstar": rstar})
        out["reserve"].append(r)
        print(f"c={c:.2f} r*={rstar:.3f} reserve={res:.2f} effort={r['effort']:.2f} G={r['G']:.3f} (eff {r['G_eff']:.3f})", flush=True)
json.dump(out, open("results/e2_sweeps.json", "w"), indent=1)
