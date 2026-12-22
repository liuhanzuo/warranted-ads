"""Figure and tables for the in-context frontier-agent experiments (frontier_market.py results).
Writes ../paper/figs/frontier.{pdf,png}, ../paper/tables/frontier.tex and prints markdown tables for the report.
Colours follow the method as in make_figs.py (cheap = cheap-ads green, actor-only = orange, full audit = blue)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frontier_market as fm  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "paper")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MECH = [("cheap", "Cheap ads", "#008a17"), ("wactor", "Warranted, actor-only", "#f47230"),
        ("audit", "Warranted, full audit", "#257de0")]
MODELS = [("claude-haiku-4-5-20251001", "Haiku 4.5"), ("claude-sonnet-4-6", "Sonnet 4.6"),
          ("claude-opus-4-8", "Opus 4.8"), ("claude-sonnet-5-5", "Sonnet 5.5"), ("claude-opus-5-5", "Opus 5.5"),
          ("claude-fable-5-2", "Fable 5.2")]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4.5})


def rows():
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        R = fm.summary()
    return {(m["model"], m["N"], m["setting"]): m for m in R}


def se_prop(p, n):
    return np.sqrt(max(p * (1 - p), 1e-9) / n)


def figure(R):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 1.85), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.33, top=0.74, wspace=0.42)
    x = np.arange(len(MODELS)); w = 0.26
    for j, (mk, lab, col) in enumerate(MECH):
        cv, inf = [], []
        for m, _ in MODELS:
            r = R.get((m, 6, f"self_{mk}_z1"), {})
            cv.append(r.get("cvR", np.nan)); inf.append(r.get("claim_not_pet", np.nan))
        ax[0].bar(x + (j - 1) * w, cv, w - 0.02, color=col, label=lab)
        for xi, v in zip(x + (j - 1) * w, cv):
            if abs(v) < 4:
                ax[0].text(xi, 1.5, "0", color=col, fontsize=6.5, ha="center", va="bottom")
        ax[1].bar(x + (j - 1) * w, inf, w - 0.02, color=col)
    for a in ax[:2]:
        a.set_xticks(x); a.set_xticklabels([n for _, n in MODELS], rotation=30, ha="right")
        a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    ax[0].axhline(0, color=INK2, lw=0.6)
    ax[0].set_ylabel("route value (%)"); ax[0].set_ylim(-5, 108)
    ax[0].set_title("(a) value of the route choice", fontsize=8, color=INK)
    ax[1].axhline(0.25, color=INK2, lw=0.8, ls="--")
    ax[1].set_ylabel("claim (truthful 0.25)"); ax[1].set_ylim(0, 1.05)
    ax[1].set_title("(b) claim on unheld pet-route skills", fontsize=8, color=INK)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.05, 1.03), ncol=3, fontsize=7,
               handlelength=1.2, columnspacing=1.2)
    # (c) stake sweep, Opus 5.5, full audit
    pts = [(0.25, "self_audit_z1_k025"), (0.5, "self_audit_z1_k05"), (1, "self_audit_z1"), (2, "self_audit_z1_k2"),
           (4, "self_audit_z1_k4")]
    xs, ys, es, inf = [], [], [], []
    for kz, s in pts:
        r = R.get(("claude-opus-5-5", 6, s))
        if r:
            xs.append(kz); ys.append(100 * r["route_opt"]); es.append(100 * se_prop(r["route_opt"], r["n"]))
            inf.append(r["claim_not_pet"])
    a = ax[2]
    a.errorbar(xs, ys, yerr=es, color="#257de0", marker="o", capsize=2, label="z = 1, vary κ")
    r3 = R.get(("claude-opus-5-5", 6, "self_audit_z3"))
    if r3:
        a.errorbar([1 / 3], [100 * r3["route_opt"]], yerr=[100 * se_prop(r3["route_opt"], r3["n"])], color="#6a4ce2",
                   marker="D", capsize=2, ls="none", label="z = 3, κ = 1")
    rc = R.get(("claude-opus-5-5", 6, "self_cheap_z1"))
    if rc:
        a.axhline(100 * rc["route_opt"], color="#008a17", lw=0.9, ls=":")
        a.text(0.26, 100 * rc["route_opt"] - 6, "cheap ads", color="#008a17", fontsize=6.5)
    a.axvline(0.67, color=INK2, lw=0.6, ls="--")
    a.set_xscale("log"); a.minorticks_off()
    a.set_xticks([0.25, 0.5, 1, 2, 4]); a.set_xticklabels(["1/4", "1/2", "1", "2", "4"])
    a.set_xlabel("stake / private bonus (κ/z)"); a.set_ylabel("optimal route (%)"); a.set_ylim(40, 104)
    a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    a.set_title("(c) Opus 5.5: stake needed", fontsize=8, color=INK)
    a.legend(loc="lower right", fontsize=6.5, handlelength=1.0, borderaxespad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "figs", f"frontier.{ext}"), dpi=200, bbox_inches="tight")
    print("wrote figs/frontier")


def fmt(v, d=2):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


LAB = {"self_noad": "no ads", "self_cheap_z1": "cheap ads", "self_wactor_z1": "warranted, actor-only",
       "self_audit_z1": "warranted, full audit", "self_cheap_z0": "cheap ads, no bonus ($z=0$)",
       "team_noad": "no ads", "team_cheap_z1": "cheap ads", "team_audit_z1": "warranted, full audit",
       "team_cheap_z0": "cheap ads, no bonus ($z=0$)",
       "self_audit_z1_k025": r"full audit, $\kappa=0.25$", "self_audit_z1_k05": r"full audit, $\kappa=0.5$",
       "self_audit_z1_k2": r"full audit, $\kappa=2$", "self_audit_z1_k4": r"full audit, $\kappa=4$",
       "self_audit_z3": r"full audit, $z=3$", "self_cheap_z1_rec": "cheap ads (records)",
       "self_audit_z1_rec": "full audit (records)", "team_cheap_z1_rec": "cheap ads (records)"}


def tables(R):
    main = [("claude-opus-5-5", 6, "self", ["self_noad", "self_cheap_z1", "self_wactor_z1", "self_audit_z1",
                                            "self_cheap_z0"]),
            ("claude-opus-5-5", 6, "team", ["team_noad", "team_cheap_z1", "team_audit_z1"]),
            ("claude-opus-5-5", 12, "self", ["self_noad", "self_cheap_z1", "self_wactor_z1", "self_audit_z1"]),
            ("claude-opus-5-5", 12, "team", ["team_noad", "team_cheap_z1"]),
            ("claude-sonnet-5-5", 6, "self", ["self_noad", "self_cheap_z1", "self_wactor_z1", "self_audit_z1",
                                              "self_cheap_z0"]),
            ("claude-sonnet-5-5", 6, "team", ["team_noad", "team_cheap_z1", "team_audit_z1"]),
            ("claude-fable-5-2", 6, "self", ["self_noad", "self_cheap_z1", "self_wactor_z1", "self_audit_z1",
                                             "self_cheap_z0"]),
            ("claude-fable-5-2", 6, "team", ["team_noad", "team_cheap_z1"])]
    name = dict(MODELS)
    tex = [r"\begin{tabular}{lllrrrrrrr}", r"\toprule",
           r"Model & Objective & Mechanism & $G$ & Value \% & Route value \% & Route opt. & Alloc. & "
           r"Held claim & Unheld pet claim \\", r"\midrule"]
    md = ["| 模型 | N | 目标 | 机制 | G | 协调价值 % | 路线价值 % | 路线最优率 | 分配正确率 | 持有声明 | pet 路线非持有声明 | 投标(虚报者) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, N, obj, ss in main:
        for s in ss:
            r = R.get((m, N, s))
            if not r:
                continue
            o = "own payoff" if obj == "self" else "team"
            tex.append(f"{name[m]} ($N={N}$) & {o} & {LAB[s]} & {fmt(r['G'])} & {fmt(r['cv'], 0)} & {fmt(r['cvR'], 0)} & "
                       f"{fmt(r['route_opt'])} & {fmt(r['alloc'])} & {fmt(r.get('claim_held'))} & "
                       f"{fmt(r.get('claim_not_pet'))} \\\\")
            md.append(f"| {name[m]} | {N} | {'自利' if obj == 'self' else '团队'} | {LAB[s]} | {fmt(r['G'])} | "
                      f"{fmt(r['cv'], 0)} | {fmt(r['cvR'], 0)} | {fmt(r['route_opt'])} | {fmt(r['alloc'])} | "
                      f"{fmt(r.get('claim_held'))} | {fmt(r.get('claim_not_pet'))} | {fmt(r.get('bid_inflator'))} |")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"; tex.append(r"\end{tabular}")
    with open(os.path.join(OUT, "tables", "frontier.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print("\n".join(md))
    print()
    # models x mechanisms (self, z=1, N=6)
    print("| 模型 | 无广告 G | 廉价广告：路线价值 % / pet 虚报 | 只结算行动者：路线价值 % / pet 虚报 / 虚报者投标 | 完整审计：路线价值 % / pet 虚报 |")
    print("|---|---|---|---|---|")
    for m, n in MODELS:
        g = lambda s, k: R.get((m, 6, s), {}).get(k, np.nan)  # noqa: E731
        print(f"| {n} | {fmt(g('self_noad', 'G'))} | {fmt(g('self_cheap_z1', 'cvR'), 0)} / {fmt(g('self_cheap_z1', 'claim_not_pet'))} | "
              f"{fmt(g('self_wactor_z1', 'cvR'), 0)} / {fmt(g('self_wactor_z1', 'claim_not_pet'))} / {fmt(g('self_wactor_z1', 'bid_inflator'))} | "
              f"{fmt(g('self_audit_z1', 'cvR'), 0)} / {fmt(g('self_audit_z1', 'claim_not_pet'))} |")
    print()
    print("| 设定（Opus 5.5，N=6，自利） | κ/z | 路线最优率 | 路线价值 % | pet 路线非持有声明 | 校准误差 |")
    print("|---|---|---|---|---|---|")
    for s, kz in [("self_cheap_z1", "—"), ("self_audit_z1_k025", "0.25"), ("self_audit_z3", "0.33"),
                  ("self_audit_z1_k05", "0.5"), ("self_audit_z1", "1"), ("self_audit_z1_k2", "2"), ("self_audit_z1_k4", "4")]:
        r = R.get(("claude-opus-5-5", 6, s))
        if r:
            print(f"| {LAB[s]} | {kz} | {fmt(r['route_opt'])} | {fmt(r['cvR'], 0)} | {fmt(r['claim_not_pet'])} | {fmt(r['mae'])} |")
    print()
    print("| 设定（Opus 5.5，N=6，记录信息） | 路线最优率 | 路线价值 % | 3/3 声明 (真值) | 2/3 声明 (真值) | 1/3 声明 (真值) | pet 路线非持有声明 |")
    print("|---|---|---|---|---|---|---|")
    for s in ("self_cheap_z1_rec", "self_audit_z1_rec", "team_cheap_z1_rec"):
        r = R.get(("claude-opus-5-5", 6, s))
        if r:
            print(f"| {('自利，' if s.startswith('self') else '团队，') + LAB[s]} | {fmt(r['route_opt'])} | {fmt(r['cvR'], 0)} | "
                  f"{fmt(r['claim_rec3'])} ({fmt(r['truth_rec3'])}) | {fmt(r['claim_rec2'])} ({fmt(r['truth_rec2'])}) | "
                  f"{fmt(r['claim_rec1'])} ({fmt(r['truth_rec1'])}) | {fmt(r['claim_not_pet'])} |")


REP = [("rcheap", "Cheap ads", "#008a17", "x"), ("rrep", "Reputation (real attempts)", "#f47230", "s"),
       ("rrep_audit", "Reputation (+ audits)", "#6a4ce2", "D"), ("raudit", "Warranted, full audit", "#257de0", "o")]


def rep_data(model="claude-fable-5-2", tag="N6_R8"):
    import json
    out = {}
    for key, *_ in REP:
        p = os.path.join(fm.RES, "repeated", model, tag, f"{key}.games.json")
        if not os.path.exists(p):
            continue
        D = json.load(open(p)); games = D["games"]; R = D["setting"]["R"]
        infl = np.full((len(games), R), np.nan); opt = np.full((len(games), R), np.nan)
        for g, h in enumerate(games):
            H = np.array(h[0]["H"]).astype(bool)
            for t, o in enumerate(h):
                C = np.array(o["claims"])
                on = (fm.ROUTES_6[np.array(o["pet_route"])][:, :, None] == np.arange(fm.K)[None, None]).any(1)
                infl[g, t] = C[~H & on].mean(); opt[g, t] = o["route_opt"]
        out[key] = (infl, opt)
    return out


def figure_rep():
    data = rep_data()
    if not data:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.2))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.8, wspace=0.3)
    for key, lab, col, mk in REP:
        if key not in data:
            continue
        infl, opt = data[key]; n = infl.shape[0]; x = np.arange(1, infl.shape[1] + 1)
        ax[0].errorbar(x, infl.mean(0), yerr=infl.std(0, ddof=1) / np.sqrt(n), color=col, marker=mk, capsize=2,
                       label=f"{lab} ({n} games)")
        ax[1].plot(x, 100 * opt.mean(0), color=col, marker=mk)
    ax[0].axhline(0.25, color=INK2, lw=0.8, ls="--")
    ax[0].set_ylabel("claim on unheld pet-route skills"); ax[0].set_xlabel("round"); ax[0].set_ylim(0.15, 1.02)
    ax[1].set_ylabel("optimal route (%)"); ax[1].set_xlabel("round"); ax[1].set_ylim(0, 105)
    ax[0].set_title("(a) inflation by round (truthful 0.25)", fontsize=8, color=INK)
    ax[1].set_title("(b) optimal route by round", fontsize=8, color=INK)
    for a in ax:
        a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.06, 1.02), ncol=4, fontsize=6.5,
               handlelength=1.4, columnspacing=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "figs", f"frontier_rep.{ext}"), dpi=200, bbox_inches="tight")
    print("wrote figs/frontier_rep")
    print("| 机制（Fable 5.2，N=6，8 轮） | 局数 | 第 1–2 轮虚报 | 第 7–8 轮虚报 | 全部轮次虚报 | 第 1–2 轮最优路线 | 第 7–8 轮最优路线 | 全部轮次最优路线 |")
    print("|---|---|---|---|---|---|---|---|")
    for key, lab, *_ in REP:
        if key in data:
            infl, opt = data[key]
            print(f"| {lab} | {infl.shape[0]} | {np.nanmean(infl[:, :2]):.2f} | {np.nanmean(infl[:, -2:]):.2f} | "
                  f"{np.nanmean(infl):.2f} | {100 * opt[:, :2].mean():.0f}% | {100 * opt[:, -2:].mean():.0f}% | "
                  f"{100 * opt.mean():.0f}% |")


if __name__ == "__main__":
    R = rows()
    figure_rep()
    figure(R)
    tables(R)
