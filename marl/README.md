# Warranted ads in market-based multi-agent credit assignment: code

| file | what it is |
|---|---|
| `route_relay.py` | Route Relay environment, the MPT-style market (share auctions, bucket brigade), ads/warranties, tabular REINFORCE trainer (`train(cfg)`) |
| `route_relay_v1.py` | earlier version, kept only for the regression check (`pay_in_action=True`, no pet bit) |
| `sweep.py` | all sweeps (`scaling`, `main`, `main48`, `long48`, `teamaudit`, `auditall`, `routes10`, `shared`, `drift`, `pet`, `petkappa`, `localmkt`, `ablation`, `lowinit`, `brier`, `petfine`, `perclaim`, `smoke`); sharded and resumable |
| `submit.sh <sweep> <nshards> [cpus]` | freezes the code into `frozen/<sweep>-<time>/` and submits CPU jobs `rr-<sweep>-<i>`; results go to `results/<sweep>/` |
| `llm_relay2.py` | LLM ad heads used in the paper: one LoRA adapter per agent on Qwen2.5-0.5B-Instruct filling a fixed template with one of five words per skill; REINFORCE with per-claim settlement credit + exact KL; bids and actions stay tabular |
| `llm_relay.py` | free-text pilot (unstable, reported in the appendix) |
| `llm_summary.py [prefixes]` | summary of LLM runs (step 0 vs last 50 steps), writes `paper/tables/llm.tex` |
| `llm_submit.sh <tag> <seed> '<json>'` | one CPU job per LLM run (`SCRIPT=llm_relay2.py` to pick the script); output `results/llm/<tag>_s<seed>.json` |
| `theory_checks.py` | numerical checks in Appendix A: pivotality (`results/pivot.json`), warranty payments under truthful play (`results/warranty_check.json`), best deviations at a truthful profile (`results/deviation_check.json`, `paper/tables/deviation.tex`) |
| `analyze.py <results dir>` | quick text summary (best lr per method) |
| `paper_numbers.py` | every number and LaTeX table in the paper -> `../paper/numbers.json`, `../paper/tables/*.tex` |
| `make_figs.py` | all paper figures -> `../paper/figs/` |

Reproduce (CPU jobs on the platform; ~1 h wall clock for all tabular sweeps with 8+4+3+2 jobs of 32 cores):

```bash
./submit.sh main 8 32 && ./submit.sh main48 4 32 && ./submit.sh drift 3 32 && ./submit.sh pet 2 32
./submit.sh petkappa 2 32 && ./submit.sh localmkt 2 32 && ./submit.sh ablation 2 32
./submit.sh teamaudit 3 32 && ./submit.sh auditall 6 32 && ./submit.sh routes10 3 32 && ./submit.sh shared 3 32
./submit.sh long48 5 32     # N=48 with a 3x budget (several hours)
./submit.sh lowinit 8 32 && ./submit.sh brier 4 32 && ./submit.sh petfine 4 32   # low-init start, plain Brier, stake x bonus grid
./submit.sh perclaim 12 32   # warranted ad heads with per-claim credit (cfg.perclaim=True), same seeds as main
/home/desynchronize_agent/p0_sim/.venv/bin/python theory_checks.py
# LLM (CPU only, 300 steps, ~45-110 s/step depending on node load). Tags (seeds 0-3 unless noted):
#   p-{local,team,audit,petactor,petaudit}   private holdings only in the prompt header, kappa=1
#   q-{local,team,audit,petactor,petaudit}   + holding shown next to each slot ("crafting (key: yes):"), kappa=1
#   k-{audit,petactor,petaudit}              as q-*, kappa=4 (cheap-ad conditions are unaffected by kappa)
#   qs-audit (seeds 0-2)                     as q-audit but sequence-level credit ("perclaim": false): every slot gets the summed settlement
#   s-{local,audit}-lr5e-5 (seed 0)          early pilot: header only, sequence-level, route-scoped audit (superseded by qs-audit)
# e.g. B='"lam_msg":0.0,"init":"honest","device":"cpu","steps":300,"slot_info":true,"perclaim":true,"kappa":4.0'
#      SCRIPT=llm_relay2.py ./llm_submit.sh k-audit 0 "{\"mech\":\"warrant_audit\",\"audit_scope\":\"all\",$B}"
# Summary over the last 50 steps + paper/tables/llm.tex:  python llm_summary.py q k
/home/desynchronize_agent/p0_sim/.venv/bin/python paper_numbers.py && /home/desynchronize_agent/p0_sim/.venv/bin/python make_figs.py
```

Selection protocol: per (setting, method), the learning rate with the best mean final return over seeds; final =
mean of the last 10 evaluations; ± = s.e. over seeds. `main` uses fresh seeds 100–109 (the `scaling` sweep, seeds
0–2, was used to pick the lr grid).

Known caveat: `drift` was frozen before the pet bit was added to the ad-head state, so its `z0.5` runs have an
unobservable pet route; the paper uses only its `z0.0` runs. `pet` and `petkappa` use the observable pet route.

Settlement scopes: `mech="warrant_audit"` with `audit_scope="route"` (default; claims on the chosen route only) or
`audit_scope="all"` (every claim settled in expectation each episode; the variant covered by the full-audit theorem, Theorem 1 in the paper).
Archived failed LLM pilots: `results/llm_freetext_pilot/` (free text), `results/llm_lr2e-4_collapsed/` (lr 2e-4).
