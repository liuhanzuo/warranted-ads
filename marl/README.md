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
| `llm_mpt.py` | **full-LLM market, MPT-style training**: one base model (Qwen2.5 0.5B/1.5B/3B-Instruct or Qwen3-8B, non-thinking) with ONE shared LoRA writes the ads, places the bids and picks the actions for all N agents; the market is `route_relay.simulate`; actions trained on local bucket-brigade credit, bids on team return (as in MPT), ads per mechanism; `info="key"` states the keys in the prompt, `info="record"` only the record in 3 past attempts per skill (truthful claim needs inference); record prompts share a cached KV prefix |
| `llm_mpt_queue.py` | GPU job queue for shared machines without a scheduler: `make` (dai matrix: Qwen2.5 0.5B/1.5B/3B, keys), `make_local8b` / `make_local8b_rec` (Qwen3-8B, keys / records), `work <gpu> <class>` (one worker per job slot; waits for free GPU memory; locks; one retry) |
| `llm_mpt_summary.py [dir]`, `llm_mpt_tables.py` | per-group summary of llm_mpt runs (final evaluation, coordination value against the trained no-ad MPT run of the same model and N) and the report tables |
| `frontier_market.py` | **in-context frontier agents** (no training): Claude models play Route Relay through an Anthropic-compatible API; each agent is one structured-JSON call for its ad and one for its bids, attempts are simulated; settings = objective (self/team) x mechanism (noad/cheap/warrant_actor/audit_all) x pet bonus z x stake kappa x info (key/record); common random numbers across settings and models; every answer cached in `results/frontier/<model>/N<N>/<setting>.calls.jsonl` |
| `frontier_repeated.py` | repeated version (R rounds, persistent keys, public history): `rcheap`, `rrep` (reputation router, checks only on real attempts), `rrep_audit` (+ audit checks, no money), `raudit` (full-audit warranties); results in `results/frontier/repeated/` |
| `frontier_figs.py` | frontier figure (`paper/figs/frontier.pdf`), `paper/tables/frontier.tex` and the report tables |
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

Full-LLM market runs (GPU; `results/llm_mpt/` from the dai-gpu-b cluster, `results/llm_mpt8b/` from a B300):

```bash
# smoke test
python llm_mpt.py --json '{"steps": 3, "final_eval": 1, "B": 16, "N": 6, "mech": "warrant_audit", "audit_scope": "all", "model": "<Qwen2.5-0.5B-Instruct>"}'
# env needed offline: HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO (transformers 5 otherwise fetches hub kernels)
python llm_mpt_queue.py make && python llm_mpt_queue.py work 0 big          # dai: 1.5B N in {6,12,24}, 0.5B/3B N=12
WADS_JOBS=jobs_local8b.json WADS_RES=results/llm_mpt8b WADS_MODEL8B=<Qwen3-8B> python llm_mpt_queue.py make_local8b_rec
WADS_JOBS=jobs_local8b.json WADS_RES=results/llm_mpt8b python llm_mpt_queue.py work 0 b300   # several workers per B300
python llm_mpt_tables.py
```
Tags: `q15_N12_audit_all_s0` = Qwen2.5-1.5B, keys, N=12, full audit, seed 0; `q8_*` = Qwen3-8B with keys (zero-shot
honest; seed-0 controls only); `q8r_N12_z1_*` = Qwen3-8B with records, private route bonus z=1. Runs in
`results/llm_mpt8b_invalid_baseline/` (not in git) used a per-prompt ad baseline that is zero for record prompts (all
distinct) and are excluded; record runs now use a per-(slot, record, pet-route) baseline (`ad_baseline="slot"`).


## Frontier agents in context

```bash
# key: one line in $XG_KEY_FILE (default /scratch/wads/.xg_key, chmod 600, never committed); relay: $XG_BASE_URL
python frontier_market.py show --settings self_audit_z1          # print the prompts of one setting
python frontier_market.py run --model claude-opus-5-5 --N 6 --episodes 24 \
    --settings self_noad,self_cheap_z1,self_wactor_z1,self_audit_z1,self_cheap_z0,team_noad,team_cheap_z1,team_audit_z1
python frontier_market.py summary                                 # all models / settings
python frontier_figs.py                                           # figure + tables
```
Setting names: `<self|team>_<noad|cheap|wactor|audit>[_z0|_z1|_z3][_k025|_k05|_k2|_k4][_rec]`.
Run so far (17,952 calls): Opus 5.5 (N=6 full grid, kappa and z sweeps, records; N=12 core), Sonnet 5.5 (N=6 grid),
Fable 5.2 (N=6 core + z=3; repeated games, 6 x 8 rounds per mechanism), Opus 4.8, Sonnet 4.6, Haiku 4.5 (N=6 core).
`python frontier_repeated.py run --model claude-fable-5-2 --settings rcheap,rrep,rrep_audit,raudit --games 6 --R 8`.
Results and discussion: `docs/research_report.md` section 8.
