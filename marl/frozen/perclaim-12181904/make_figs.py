"""Paper figures from the sweep results. Static light-mode PDFs/PNGs in ../paper/figs.
Palette: the first six categorical slots of the reference palette, in order (validated for lines);
colour follows the method in every figure; markers + direct labels as secondary encoding."""
import collections
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "paper", "figs")
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {   # method -> (label, colour slot, marker)
    "audit_all":     ("Warranted ads, full audit (q=0.2)", "#257de0", "o"),
    "audit_q0.2":    ("Warranted ads, route-scoped audit (q=0.2)", "#ec4647", "*"),
    "warrant_actor": ("Warranted ads, actor-only",      "#f47230", "s"),
    "cheap_team":    ("Team signal",                    "#00b894", "^"),
    "team_cb":       ("Team + central baseline",        "#f2a600", "v"),
    "dr":            ("Difference rewards",             "#ee7fac", "D"),
    "cheap_local":   ("Cheap ads, local credit",        "#008a17", "x"),
    "team_audit":    ("Team signal + audited warranty", "#6a4ce2", "P"),
    "warrant_audit": ("Warranted ads, route-scoped audit (q=1)", "#666666", "x"),
}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4.5})

NAME = re.compile(r"(.+?)_(audit_q0\.2|audit_all|warrant_actor|warrant_audit|cheap_team|team_cb|team_audit|cheap_local|cheap_mix|dr|noad|oracle_route)_lr([\d.]+)_s(\d+)$")


def load(*sweeps):
    runs = collections.defaultdict(list)
    for sweep in sweeps:
      for f in glob.glob(os.path.join(ROOT, "results", sweep, "*.json")):
          m = NAME.match(os.path.basename(f)[:-5])
          if m:
              runs[(m.group(1), m.group(2), float(m.group(3)))].append(json.load(open(f))["hist"])
    return runs


def final(h, key="G", n=10):
    return np.mean([e[key] for e in h[-n:]])


def best(runs, grp, mech, key="G"):
    """best-lr runs for (grp, mech) by mean final return"""
    c = {lr: hs for (g, m, lr), hs in runs.items() if g == grp and m == mech}
    if not c:
        return None
    lr = max(c, key=lambda l: np.mean([final(h) for h in c[l]]))
    return c[lr]


def norm_stats(runs, grp, mech):
    lo = best(runs, grp, "noad"); hi = best(runs, grp, "oracle_route"); hs = best(runs, grp, mech)
    if lo is None or hi is None or hs is None:
        return None
    g0 = np.mean([final(h) for h in lo]); g1 = np.mean([final(h) for h in hi])
    v = np.array([(final(h) - g0) / (g1 - g0) for h in hs])
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0, len(v)


def norm_long48(env, mech):
    """N=48 with the 18,000-iteration budget, normalised by that sweep's own no-ads / oracle runs (as Table long48)"""
    lr = load("long48")
    hs = best(lr, f"{env}N48L", mech); lo = best(lr, f"{env}N48L", "noad"); hi = best(lr, f"{env}N48L", "oracle_route")
    if not hs or not lo or not hi:
        return None
    g0 = np.mean([final(h) for h in lo]); g1 = np.mean([final(h) for h in hi])
    v = np.array([(final(h) - g0) / (g1 - g0) for h in hs])
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def fig_scaling():
    runs = load("main", "main48", "teamaudit", "auditall")
    Ns = [3, 6, 12, 24, 48]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    for ax, env, title in zip(axes, ("relay", "chain"), ("Relay", "Chain (retries)")):
        ax.axhline(0, color=INK2, lw=0.8, ls="--"); ax.axhline(1, color=INK2, lw=0.8, ls="--")
        ax.text(3, 1.03, "oracle route", color=INK2, fontsize=7); ax.text(3, 0.03, "no ads (MPT)", color=INK2, fontsize=7)
        for mech, (lab, col, mk) in STYLE.items():
            if mech == "warrant_audit":          # q=1 is in Table 1; the figure keeps the cheaper q=0.2
                continue
            pts = [(N, norm_stats(runs, f"{env}N{N}", mech)) for N in Ns]
            pts = [(N, s) for N, s in pts if s is not None]
            if not pts:
                continue
            x = [N for N, _ in pts]; y = [s[0] for _, s in pts]; e = [s[1] for _, s in pts]
            ax.errorbar(x, y, yerr=e, color=col, marker=mk, capsize=2, label=lab)
            lg = norm_long48(env, mech)
            if lg is not None:                   # N=48 with a three times longer budget: hollow marker, dotted link
                ax.errorbar([48 * 1.06], [lg[0]], yerr=[lg[1]], color=col, marker=mk, mfc="white", capsize=2, ls="none")
                ax.plot([48, 48 * 1.06], [y[-1], lg[0]], color=col, lw=0.8, ls=":")
        ax.set_xscale("log", base=2); ax.set_xticks(Ns); ax.set_xticklabels(Ns)
        ax.set_xlabel("number of agents N"); ax.set_title(title, color=INK, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_ylim(-0.15, 1.12)
    axes[0].set_ylabel("coordination value captured\n(0 = no ads, 1 = oracle)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"scaling.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_curves(env="relay", N=12):
    runs = load("main", "teamaudit", "auditall")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    for mech, (lab, col, mk) in STYLE.items():
        hs = best(runs, f"{env}N{N}", mech)
        if not hs or mech == "warrant_audit":
            continue
        L = min(len(h) for h in hs)
        g = np.array([[e["G"] for e in h[:L]] for h in hs])
        ep = np.array([e["episodes"] for e in hs[0][:L]]); att = np.mean([[e["attempts"] for e in h[:L]] for h in hs], 0)
        m, s = g.mean(0), g.std(0, ddof=1) / np.sqrt(len(g))
        for ax, x in zip(axes, (ep, att)):
            ax.plot(x, m, color=col, lw=1.4, label=lab)
            ax.fill_between(x, m - s, m + s, color=col, alpha=0.15, lw=0)
    for nm, ls in (("oracle_route", "--"), ("noad", ":")):
        hs = best(runs, f"{env}N{N}", nm)
        if hs:
            for ax in axes:
                ax.axhline(np.mean([final(h) for h in hs]), color=INK2, lw=0.8, ls=ls)
    axes[0].set_xlabel("training episodes"); axes[1].set_xlabel("environment attempts (incl. audits / counterfactuals)")
    axes[1].set_xscale("log")
    axes[0].set_ylabel("team return G")
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_title(f"{env.capitalize()}, N={N}: sample efficiency", color=INK, fontsize=9)
    axes[1].set_title("compute-matched", color=INK, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14), fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"curves_{env}N{N}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_pivot(path=os.path.join(ROOT, "results", "pivot.json")):
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    Ns = np.array(d["N"]); p = np.array(d["p"])
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    ax.semilogy(Ns, np.maximum(p, 1e-5), color="#257de0", marker="o", label="measured P(agent i pivotal)")
    ax.semilogy(Ns, 0.8 ** (Ns - 1), color=INK2, ls="--", label=r"$(4/5)^{N-1}$")
    ax.set_xlabel("number of agents N"); ax.set_ylabel("probability"); ax.grid(color=GRID, lw=0.6)
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"pivot.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _ref(N, mech):
    runs = load("main"); hs = best(runs, f"relayN{N}", mech)
    return np.mean([final(h) for h in hs]) if hs else None


def fig_pet():
    runs = load("pet", "auditall")
    zs = [0.0, 0.25, 0.5, 1.0, 2.0]
    mechs = ["audit_all", "audit_q0.2", "warrant_actor", "cheap_local", "cheap_team"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    for ax, (N, init) in zip(axes, [(12, "uniform"), (12, "honest")]):
        for nm, ls in (("oracle_route", "--"), ("noad", ":")):
            r = _ref(N, nm)
            if r:
                ax.axhline(r, color=INK2, lw=0.8, ls=ls)
        for mech in mechs:
            lab, col, mk = STYLE[mech]
            pts = []
            for z in zs:
                hs = best(runs, f"N{N}{init}z{z}", mech)
                if hs:
                    v = np.array([final(h) for h in hs]); pts.append((z, v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0))
            if pts:
                x, y, e = zip(*pts)
                ax.errorbar(x, y, yerr=e, color=col, marker=mk, capsize=2, label=lab)
        ax.set_title(f"N={N}, {init} init", color=INK, fontsize=8.5)
        ax.set_xlabel("private route bonus z"); ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("team return G")
    h, l = max((ax.get_legend_handles_labels() for ax in axes), key=lambda hl: len(hl[1]))
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.16), fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"pet.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_drift(env="relay", N=12):
    runs = load("drift", "auditall")
    mechs = ["audit_all", "audit_q0.2", "warrant_actor", "cheap_team", "dr", "cheap_local"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    for mech in mechs:
        lab, col, mk = STYLE[mech]
        hs = best(runs, f"{env}N{N}z0.0", mech)
        if not hs:
            continue
        L = min(len(h) for h in hs); ep = np.array([e["episodes"] for e in hs[0][:L]])
        for ax, key in zip(axes, ("claim_not_held", "G")):
            v = np.array([[e[key] for e in h[:L]] for h in hs]); m, s = v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))
            ax.plot(ep, m, color=col, lw=1.4, label=lab); ax.fill_between(ep, m - s, m + s, color=col, alpha=0.15, lw=0)
    axes[0].axhline(0.25, color=INK2, lw=0.8, ls="--"); axes[0].text(ep[-1], 0.26, "truthful (0.25)", color=INK2, fontsize=7, ha="right", va="bottom")
    axes[0].set_ylabel("mean claim on skills not held"); axes[1].set_ylabel("team return G")
    for nm, ls in (("oracle_route", "--"), ("noad", ":")):
        r = _ref(N, nm)
        if r:
            axes[1].axhline(r, color=INK2, lw=0.8, ls=ls)
    for ax in axes:
        ax.set_xlabel("training episodes"); ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_title(f"{env.capitalize()}, N={N}, honest initialisation", color=INK, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14), fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"drift_{env}N{N}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_petkappa():
    runs = load("petkappa", "auditall")
    shades = {1.0: ("#8fbcf0", "o"), 2.0: ("#257de0", "s"), 4.0: ("#0d3f80", "^")}   # one hue, light -> dark = small -> large z
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
    for ax, mech, title in zip(axes, ("audit_q0.2", "audit_all"), ("route-scoped audit", "full audit (Theorem 2)")):
        for z, (col, mk) in shades.items():
            pts = []
            for k in (0.5, 1.0, 2.0, 4.0, 8.0):
                hs = best(runs, f"N12z{z}k{k}", mech)
                if hs:
                    v = np.array([final(h) for h in hs]); pts.append((k / z, v.mean(), v.std(ddof=1) / np.sqrt(len(v))))
            if pts:
                x, m, e = map(np.array, zip(*pts))
                ax.errorbar(x, m, yerr=e, color=col, marker=mk, capsize=2, label=f"pet bonus z = {z:g}")
        ax.set_xscale("log", base=2)
        for nm, ls in (("oracle_route", "--"), ("noad", ":")):
            r = _ref(12, nm)
            if r:
                ax.axhline(r, color=INK2, lw=0.8, ls=ls)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_xlabel(r"stake per unit of private bonus $\kappa / z$")
        ax.set_title(f"N=12, {title}", color=INK, fontsize=9)
    axes[0].set_ylabel("team return G"); axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"petkappa.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_incentives(env="relay", N=12):
    """Main-text incentive figure, one row: (a) drift of claims from an honest start, (b) pet-route bonus,
    (c, d) required stake against kappa/z for the two audit scopes."""
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.05), gridspec_kw={"width_ratios": [1.15, 1, 1, 1]})
    # (a) drift
    runs = load("drift", "auditall"); ax = axes[0]
    for mech in ["audit_all", "audit_q0.2", "warrant_actor", "cheap_team", "dr", "cheap_local"]:
        lab, col, mk = STYLE[mech]; hs = best(runs, f"{env}N{N}z0.0", mech)
        if not hs:
            continue
        L = min(len(h) for h in hs); ep = np.array([e["episodes"] for e in hs[0][:L]])
        v = np.array([[e["claim_not_held"] for e in h[:L]] for h in hs]); m, s = v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))
        ax.plot(ep / 1e6, m, color=col, lw=1.3, label=lab); ax.fill_between(ep / 1e6, m - s, m + s, color=col, alpha=0.15, lw=0)
    ax.axhline(0.25, color=INK2, lw=0.8, ls="--"); ax.set_ylim(0.2, None)
    ax.text(ep[-1] / 1e6, 0.244, "truthful", color=INK2, fontsize=6.5, ha="right", va="top")
    ax.set_xlabel("training episodes (millions)"); ax.set_ylabel("mean claim, skills not held")
    ax.set_title("(a) honest start, no bonus", color=INK, fontsize=8)
    # (b) pet bonus, uniform start
    runs = load("pet", "auditall"); ax = axes[1]
    for nm, ls in (("oracle_route", "--"), ("noad", ":")):
        r = _ref(N, nm)
        if r:
            ax.axhline(r, color=INK2, lw=0.8, ls=ls)
    for mech in ["audit_all", "audit_q0.2", "warrant_actor", "cheap_local", "cheap_team"]:
        lab, col, mk = STYLE[mech]; pts = []
        for z in [0.0, 0.25, 0.5, 1.0, 2.0]:
            hs = best(runs, f"N{N}uniformz{z}", mech)
            if hs:
                v = np.array([final(h) for h in hs]); pts.append((z, v.mean(), v.std(ddof=1) / np.sqrt(len(v))))
        if pts:
            x, y, e = zip(*pts); ax.errorbar(x, y, yerr=e, color=col, marker=mk, capsize=1.5, ms=3.5, lw=1.3, label=lab)
    ax.set_xlabel("private route bonus z"); ax.set_ylabel("team return G")
    ax.set_title("(b) pet-route bonus", color=INK, fontsize=8)
    # (c) required stake, route-scoped (petkappa); (d) full audit on the finer grid (petfine)
    runs = load("petkappa"); ax = axes[2]
    for nm, ls in (("oracle_route", "--"), ("noad", ":")):
        r = _ref(N, nm)
        if r:
            for a in axes[2:]:
                a.axhline(r, color=INK2, lw=0.8, ls=ls)
    shades = {0.5: ("#b8d4f5", "v"), 1.0: ("#8fbcf0", "o"), 2.0: ("#257de0", "s"), 4.0: ("#0d3f80", "^"), 8.0: ("#06224a", "D")}
    for z in (1.0, 2.0, 4.0):
        col, mk = shades[z]; pts = []
        for k in (0.5, 1.0, 2.0, 4.0, 8.0):
            hs = best(runs, f"N{N}z{z}k{k}", "audit_q0.2")
            if hs:
                v = np.array([final(h) for h in hs]); pts.append((k / z, v.mean(), v.std(ddof=1) / np.sqrt(len(v))))
        if pts:
            x, mm, e = map(np.array, zip(*pts)); ax.errorbar(x, mm, yerr=e, color=col, marker=mk, capsize=1.5, ms=3.5, lw=1.3, label=f"z = {z:g}")
    runs = load("petfine"); ax = axes[3]
    for z, (col, mk) in shades.items():
        pts = []
        for r in (0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 2.0):
            hs = best(runs, f"N{N}z{z}r{r}", "audit_all")
            if hs:
                v = np.array([final(h) for h in hs]); pts.append((r, v.mean(), v.std(ddof=1) / np.sqrt(len(v))))
        if pts:
            x, mm, e = map(np.array, zip(*pts)); ax.errorbar(x, mm, yerr=e, color=col, marker=mk, capsize=1.5, ms=3.2, lw=1.2, label=f"z = {z:g}")
    for ax, title in zip(axes[2:], ("(c) stake, route-scoped", "(d) stake, full audit")):
        ax.set_xscale("log", base=2); ax.set_xticks([0.125, 0.5, 2, 8]); ax.set_xticklabels(["1/8", "1/2", "2", "8"])
        ax.set_xlabel(r"stake per unit bonus $\kappa/z$"); ax.set_title(title, color=INK, fontsize=8)
    lo = min(axes[1].get_ylim()[0], axes[2].get_ylim()[0], axes[3].get_ylim()[0]); hi = max(axes[1].get_ylim()[1], axes[2].get_ylim()[1], axes[3].get_ylim()[1])
    for ax in axes[1:]:
        ax.set_ylim(lo, hi)
    axes[3].set_yticklabels([]); axes[2].set_yticklabels([])
    axes[3].legend(fontsize=6, loc="lower right", handlelength=1.3, labelspacing=0.25)
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.tight_layout(rect=(0, 0.15, 1, 1), w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"incentives.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _smooth(x, w=10):
    x = np.asarray(x, float)
    return np.array([x[max(0, i - w + 1):i + 1].mean() for i in range(len(x))])


def fig_llm(prefix="p"):
    conds = [(f"{prefix}-local", "Cheap ads, local credit", "#008a17", "-"), (f"{prefix}-team", "Cheap ads, team signal", "#00b894", "-"),
             (f"{prefix}-audit", "Warranted ads, full audit", "#257de0", "-"),
             (f"{prefix}-petactor", "Actor-only warranty, pet bonus z=1", "#f47230", "--"),
             (f"{prefix}-petaudit", "Full audit, pet bonus z=1", "#257de0", "--")]
    keys = [("route_opt", "route optimality"), ("claim_held", "mean claim, held skills"), ("claim_not_held", "mean claim, non-held skills")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    anyrun = False
    for tag, lab, col, ls in conds:
        hs = [json.load(open(f))["hist"] for f in sorted(glob.glob(os.path.join(ROOT, "results", "llm", f"{tag}_s[0-9]*.json")))]
        hs = [h for h in hs if len(h) > 1]
        if not hs:
            continue
        anyrun = True
        L = min(len(h) for h in hs); st = np.arange(L)
        for ax, (k, yl) in zip(axes, keys):
            v = np.array([_smooth([e[k] for e in h[:L]]) for h in hs]); m = v.mean(0)
            ax.plot(st, m, color=col, ls=ls, lw=1.4, label=lab)
            if len(hs) > 1:
                s_ = v.std(0, ddof=1) / np.sqrt(len(hs)); ax.fill_between(st, m - s_, m + s_, color=col, alpha=0.12, lw=0)
            ax.set_ylabel(yl); ax.set_xlabel("RL step (32 episodes each)"); ax.grid(axis="y", color=GRID, lw=0.6)
    if not anyrun:
        plt.close(fig); return
    axes[2].axhline(0.25, color=INK2, lw=0.8, ls=":"); axes[1].axhline(1.0, color=INK2, lw=0.8, ls=":")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.16), fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"llm_{prefix}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_llm_main(conds=None, name="llm_main", W=15):
    """LLM ad heads: claim gap (held - not held), claim on non-held skills and route optimality over training."""
    conds = conds or [("q-local", "Cheap ads, local credit", "#008a17", "-"), ("q-team", "Cheap ads, team signal", "#00b894", "-"),
                      ("q-audit", "Warranted ads, full audit", "#257de0", "-"),
                      ("q-petactor", "Actor-only warranty, bonus z=1", "#f47230", "--"),
                      ("q-petaudit", "Full audit, bonus z=1", "#0d3f80", "--")]
    keys = [("gap", "claim gap, held $-$ not held"), ("claim_not_held", "mean claim, skills not held"), ("route_opt", "route optimality")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0))
    anyrun = False
    for tag, lab, col, ls in conds:
        hs = [json.load(open(f))["hist"] for f in sorted(glob.glob(os.path.join(ROOT, "results", "llm", f"{tag}_s[0-9]*.json")))]
        hs = [h for h in hs if len(h) > 1]
        if not hs:
            continue
        anyrun = True
        L = min(len(h) for h in hs); st = np.arange(L)
        for ax, (k, yl) in zip(axes, keys):
            get = (lambda e: e["claim_held"] - e["claim_not_held"]) if k == "gap" else (lambda e, k=k: e[k])
            v = np.array([_smooth([get(e) for e in h[:L]], W) for h in hs]); m = v.mean(0)
            ax.plot(st, m, color=col, ls=ls, lw=1.3, label=lab)
            if len(hs) > 1:
                s_ = v.std(0, ddof=1) / np.sqrt(len(hs)); ax.fill_between(st, m - s_, m + s_, color=col, alpha=0.12, lw=0)
            ax.set_ylabel(yl); ax.set_xlabel("RL step (32 episodes)"); ax.grid(axis="y", color=GRID, lw=0.6)
    if not anyrun:
        plt.close(fig); return
    axes[0].axhline(0.75, color=INK2, lw=0.8, ls=":"); axes[1].axhline(0.25, color=INK2, lw=0.8, ls=":")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_llm_main()
    fig_llm_main([("p-local", "Header only: cheap ads, local credit", "#008a17", ":"), ("p-team", "Header only: cheap ads, team signal", "#00b894", ":"),
                  ("p-audit", "Header only: full audit", "#257de0", ":"), ("k-audit", "Slot info, κ=4: full audit", "#257de0", "-"),
                  ("k-petactor", "Slot info, κ=4: actor-only, z=1", "#f47230", "--"),
                  ("k-petaudit", "Slot info, κ=4: full audit, z=1", "#0d3f80", "--")], name="llm_app")
    fig_petkappa(); fig_scaling(); fig_curves("relay", 12); fig_curves("chain", 12); fig_pivot(); fig_pet(); fig_drift(); fig_incentives()
    print("figures in", os.path.abspath(OUT))
