# SEARCH_LOG — InsightPro ideate run 2026-12-18 (segmentation / positioning × MPT)

Run folder: `/home/desynchronize_agent/insightpro_runs/2026-12-18-segmentation`.

Records kept in the folder:
- Raw timestamped query log: `query_notes.txt`, which includes every failure.
- Reading receipts written by `web_search.py fetch`: `reading_receipts.jsonl`, with the SHA-256 hash and character range of each read.
- Raw arXiv search pages: `arxiv_html/`.
- Helper scripts: `scripts/` (`ws.sh` wraps `web_search.py` and logs each query; `axh.sh` runs arXiv HTML search; `s2.sh` queries Semantic Scholar; `build_ideas.py` builds IDEAS.json).

Background material read before searching: the MPT paper (local full text, `/scratch/arxiv_2610.22322/paper.txt`: Sec. 1–5, App. A, B.1, D) and its code (`auction.py`, `engine.py`, `chain_base.py`, `counterfactual_driver.py`, `counterfactual_collector.py`).

Code facts used in the idea:
- rent = 0.05, charged only to the winner;
- level 0 means pass, and when everyone passes the turn reopens at the 0.2 floor;
- the turn is settled by revenue share with `seg_scale`;
- `cf_max_pairs = 4`: the earliest contested turns per iteration are used for bid training;
- `cf_k = 6` resamples and `cf_p = 4` branch turns (the paper says 3 resamples and "until the episode terminates").

## 0. Tool status and failures (recorded honestly)

| Source | Status during the run |
|---|---|
| arXiv API (`export.arxiv.org`, via web_search.py) | **HTTP 429** on every attempt (04:36–04:37 UTC). Substitute: arXiv's own search page (`arxiv.org/search`, curl, sorted newest first or by relevance). It worked except for two 429s at 04:39. |
| OpenAlex (web_search.py and curl) | **HTTP 429 throughout.** Headers at 04:59 UTC: `x-ratelimit-remaining: 0`, `retry-after: 52219` (the shared IP's daily quota was exhausted). **Unavailable for the whole run**, including all `citing` lookups, which use OpenAlex and then Semantic Scholar. |
| Semantic Scholar (curl, and as the citing fallback) | **HTTP 429** on all attempts (04:37, 04:59, 05:06). |
| Crossref | OK; used for title and metadata lookups. |
| DataCite | OK but returned 0–1 useful hits. |
| Built-in WebSearch tool | OK; 11 queries, logged below. |
| PDF reading | `pdftotext` is not installed, so PDFs could not be read. Used arXiv HTML or abstract pages instead (the Chang et al. 2020 PDF was not readable; abstract only). |
| InsightPro API | OK throughout (`insightpro.py`). |

Consequences:
- **No citation-forward check** could be done for MPT (2610.22322), EoM (2606.02859) or DTE (2302.01180). It was replaced by arXiv keyword searches sorted by date, which found no follow-ups. This is *not* evidence that none exist.
- Journal and economics literature indexed mainly in OpenAlex or Semantic Scholar is a remaining gap. It was partly covered by Crossref title lookups and built-in web search.

## 1. Domain selection (InsightPro)

- `insightpro.py stats`: 856 domains, 53,301 insights, 51,858 problems, 256,227 papers.
- `domains "market-based post-training of decentralized LLM agent swarms with auctions and bids; emergent division of labor and specialization from a generalist initialization; incentive alignment in mixed-motive multi-agent reinforcement learning"` returned: coop-marl (1.000), learning-auctions-pricing (0.971), agentic-rl (0.865), latent-model-generalization (0.849), rlvr-reasoning (0.814), constrained-learning (0.805), multi-agent-coordination (0.793), cooperation-norms (0.790).
- `domains "emergent role specialization and behavioral diversity among homogeneous agents sharing parameters; agents avoiding competition by finding niches"` returned: coop-marl, cooperation-norms, multi-agent-coordination, llm-strategic-negotiation, agentic-rl, human-intent-inference-assist, learning-auctions-pricing, latent-model-generalization.
- `names` lookups for mechanism, role, diversity, market and expert found: sparse-mixture-of-experts, population-policy-search, stable-matching-and-learning, marketing-copy-generation (not relevant) and others.
- **Main domain: `coop-marl`.** It is the top hit in both queries, and it holds the division-of-labor problem P0058 (35 papers) and the specialization insight I0066 (37 papers).
- **Cross-domain sources:**
  - `learning-auctions-pricing`: pacing, Fisher markets, karma;
  - `multi-agent-coordination`: fixed roles in LLM multi-agent systems; Economy of Minds;
  - `sparse-mixture-of-experts`: load balancing vs specialization;
  - `cooperation-norms`: checked; only LLM economic-simulation specialization, of weak relevance.

## 2. Opening survey (web search 1 of 3; before InsightPro)

| # | Source | Sort | Query | Result |
|---|---|---|---|---|
| O1 | arXiv API | date | `abs:"emergent specialization" AND abs:"language model"` | 429 |
| O2 | arXiv API | date | `abs:"division of labor" AND abs:agents AND abs:"reinforcement learning"` | 429 |
| O3 | OpenAlex | relevance | emergent specialization division of labor multi-agent reinforcement learning | 429 |
| O4 | DataCite | relevance | emergent division of labor LLM agents reinforcement learning | 1 irrelevant hit |
| O5 | Semantic Scholar (curl) | relevance, 2025–2026 | emergent role specialization multi-agent LLM reinforcement learning | 429 |
| O6 | WebSearch | engine | emergent role specialization multi-agent LLM reinforcement learning arXiv 2026 | LangMARL 2604.00722; Stronger-MAS 2510.11062; Dr. MAS 2602.08847; ExRole 2608.11949; MoRSE 2608.09251; TERIM 2612.00471; survey 2605.14892; R3DM 2505.24265 |
| O7 | WebSearch | engine | auction-based task allocation LLM agents learned bidding specialization 2026 | Agora 2607.09600 (calibrated auction, no RL); MarketBench 2604.23897; learned-bidding CBBA for robots 2605.21932 |
| O8 | arXiv HTML | **newest first** | emergent specialization LLM agents reinforcement learning | 26 hits, mostly off-topic; nothing on auction swarms |
| O9 | arXiv HTML | **newest first** | "division of labor" LLM agents | Theory of Scene 2609.32939 (symmetry trap); role-integrity papers 2611.27139, 2611.04321; TerraLingua 2603.16910 |
| O10 | arXiv HTML | **newest first** | "economy of minds" | EoM 2606.02859 (v2, 13 Oct 2026) |
| O11 | arXiv HTML | newest first | **survey** multi-agent reinforcement learning large language models training | Surveys on agentic reasoning 2601.12538 and RL for large models 2508.08189; no survey specific to market-based MAS |
| O12 | WebSearch | engine | "symmetry breaking" homogeneous LLM agents specialization niche MARL | Theory of Scene; PA-MAGRPO 2608.01425; LoopBench 2512.13713; 2605.06825; 2610.18538 |
| O13 | WebSearch | engine | Economy of Minds auction LLM agents … Hayek | EoM paper and code |

**What the survey showed:**
- *Strongest recent methods.* MPT (Oct 2026), which jointly trains actions and bids, and EoM (June/Oct 2026), which uses auctions with prompt evolution and population selection. In LLM multi-agent RL more broadly: per-agent normalization (Dr. MAS), agent-level credit (LangMARL), per-agent adapters (PA-MAGRPO), and mixture-of-role experts (MoRSE).
- *Open problems under discussion.* Symmetry traps among homogeneous LLM agents (Theory of Scene); role integrity; reward rising while cooperation decouples, with one agent doing everything (PA-MAGRPO); credit assignment.
- *Claimed solved.* "Spontaneous functional specialization" via agent-level language credit is attributed to LangMARL by the built-in WebSearch summary of its HTML. The abstract I read with the reading tool claims only better sample efficiency, interpretability and generalization, so this claim is unverified. A training-free symmetry breaker based on public roles is claimed by Theory of Scene. Neither concerns auction-allocated swarms trained from one generalist.

## 3. InsightPro exploration (API queries and reading depth)

| Query / call | Returned (used) | Read depth |
|---|---|---|
| `domain coop-marl` | Top insights I0199, I0057, I0026, I0142, **I0066**, I0004, I0094, I0103; problems P0010, P0036, P0081 … | Domain page |
| `semantic "agents trained from identical initialization fail to specialize…" --domain coop-marl --kind problem` | **coop-marl-P0058** (35 papers), P0074, P0071, P0156, P0130 … | List |
| `entry coop-marl-P0058` | Full entry plus 5 of 35 member evidences (m94482, m81712, m171627, m181161, m183719) | Entry in full |
| `entry coop-marl-I0066` | Full entry plus 5 members (ROMA, EOI, RODE, Rochico, LDSA) | Entry in full |
| `semantic "competing agents differentiate…congestion pricing…" --kind insight` | learning-auctions-pricing I0120, I0004, I0142, I0380, I0152, I0286, I0385 … | List only (weak) |
| `semantic "budget-constrained bidders use pacing multipliers…Fisher market" --domain learning-auctions-pricing` | **I0247**, I0409, **I0302**, I0257, I0007, I0142, I0394, **I0046** | List, then entries |
| `entry` I0247, I0302, I0046 | Full entries plus members (96538, 84240; 302317; 309943, 141531, …) | Entries in full |
| `semantic "learning budget-constrained bidders with pacing converge…"` | I0394, P0360, P0104, P0106, I0257, **P0322**, I0247, P0347 | List |
| `entry` P0322, I0359; `search karma` | **learning-auctions-pricing-I0359** (karma pacing) | Entries in full |
| `names expert`; `semantic` on MoE load balancing (all domains, then `--domain sparse-mixture-of-experts`) | **sparse-mixture-of-experts-P0124**, P0043, P0041, I0161, I0134, P0064 … | List |
| `semantic "LLM multi-agent systems rely on hand-designed fixed roles…" --domain multi-agent-coordination` | P0011, **P0130**, I0044, I0095, **P0101** (49 papers), I0145, I0007, P0164, P0037 | List |
| `semantic "agents compete in auctions for the right to act…" --domain multi-agent-coordination` | **I0159** / P0155 (GT-PMARL) and others | List, then entry I0159 |
| `semantic "jointly training multiple LLM agents with RL produces role specialization…"` | coop-marl-I0182, multi-agent-coordination-I0030, I0132, I0145, coop-marl-I0082, **coop-marl-I0167**, … | List |
| `entry coop-marl-I0167` | DTE, member m457464 | Entry in full |
| `semantic "emergent specialization and trade among learning agents in economic simulation…"` | cooperation-norms-I0094 (LLM MMO simulation, role specialization), I0073, I0103, I0001, learning-auctions-pricing-P0132 … | List |
| `semantic "niching and fitness sharing…"`, `search "fitness sharing"` | No relevant entries; the library seems not to cover classifier-system and niching literature | List |
| `semantic "proportional fairness scheduling…"` | fair-division entries only | List |
| `paper` 2610.22322 | **404: MPT is not in the library** | — |
| `paper` 2606.02859, 2302.01180, 2106.02195, 2003.08039 | 《202368》 EoM; 《457464》 DTE; 《171627》 CDS; 《94482》 ROMA | Paper cards |
| `papers` 241525, 96538, 302317, 81811; `paper` 456204 | GT-PMARL; FPPE inference; Fisher taxes; EOI; karma pacing | Paper cards |

Notes on reading depth:
- For each entry, only the member evidences shown (5 per entry) were read, not every supporting paper.
- The paper cards are InsightPro summaries. Full texts were read only where listed in Section 4 and in previous_work.

Entries chosen:
- **Problem:** coop-marl-P0058 (core); multi-agent-coordination-P0101 and P0130 (secondary); sparse-mixture-of-experts-P0124 (cross-domain caution).
- **Insights:** learning-auctions-pricing-I0247, I0359 and I0302; coop-marl-I0167 and I0066; multi-agent-coordination-I0159.

## 4. Web cross-check after InsightPro (web search 2 of 3)

### 4a. Item-by-item comparison (summarized here; full version in `novelty_check.library_web_crosscheck` of IDEAS.json)

- **coop-marl-P0058.** The library frames the obstacle as shared feedback and shared gradients.
  - Web, still unsolved for LLM agents: PA-MAGRPO 2608.01425 (2 Aug 2026; one agent runs the task while its partner idles); lazy agents 2511.02303 (Nov 2025).
  - Web, partial progress: DISCO 2609.36770 (29 Sep 2026; specialization emerges when every agent trains on all data).
  - Web, counter-hypothesis: EoM App. G (13 Oct 2026; the generalist does not monopolize among specialists under prompt evolution).
  - Decision: re-targeted the obstacle to winner-trains coupling, the missing individual capacity constraint, and the niche paradox. Added prediction P1.
- **multi-agent-coordination-P0101.** Confirmed: MPT still uses hand-coded role verbs, and AgentLance 2608.23867 (24 Aug 2026) and Gemp et al. 2610.22201 (15 Oct 2026) route among given agents.
- **sparse-mixture-of-experts-P0124.** Confirmed by arXiv search listings: Hi-MoE 2605.08292 (May 2026), "strong load balancing can suppress expert specialization"; 2505.22323, "aux loss → expert overlap"; DBES 2605.18498, "conflating load balancing with functional specialization"; MoE balancing as feedback control 2611.09252 (Nov 2026), count-based.
  - Decision: use contest-weighted rather than count-based pricing, and add a functional metric.
- **coop-marl-I0066.** Sharpened by Mieczkowski et al. 2503.15703 (Mar 2025; specialization pays with parallelizability), 2602.08272 (Feb 2026; MARL helps when subtasks are independent) and DISCO (random routing performs worse than a solo agent).
  - Decision: add a capacity-matched random-allocation control and a decomposability failure condition.
- **coop-marl-I0167 (DTE).** Abstract read (2302.01180). The citing lookup failed (429), and an arXiv keyword search found no follow-ups.
  - Decision: price occupation softly and only when it is contested, instead of excluding hard.
- **learning-auctions-pricing-I0247.** Conitzer et al. 1811.07166 (abstract): first-price pacing equilibria are unique and monotone, can be computed with the Eisenberg–Gale program, and leave bidders small regret. Gaitonde et al. 2205.08674 (abstract): pacing dynamics reach at least half of the optimal liquid welfare without convergence. 2610.36666 (27 Oct 2026, search listing): simultaneous no-regret is impossible for pacing bidders in repeated second-price auctions. 2103.08529 (abstract): proportional response converges in Fisher markets, while gradient ascent can be chaotic.
  - Decision: first-price-style paced clearing with a platform-side, price-following update, a clip guardrail R, and a λ-instability failure condition.
- **learning-auctions-pricing-I0359.** 2403.04057 (abstract; AAMAS 2025) agrees with the library entry.
  - Decision: adopt it, and flag that its guarantees assume stationary competing bids.
- **learning-auctions-pricing-I0302.** 2210.02586 (abstract) agrees: taxes and subsidies can be computed online, but some constraints give few guarantees about who gains.
  - Decision: present λ as a published tax/subsidy rule and add a welfare-side-effect risk.
- **multi-agent-coordination-I0159 (GT-PMARL).** Crossref confirms ACL Findings 2026; the full text was not read. Cited as a centralized analog.
- **《202368》 EoM.** App. G read in full (HTML chars 112317–121317). Treated as the counter-hypothesis.

### 4b. Direction, mechanism and baseline searches (at least 3 groups, at least 2 sources; actually ~25 queries over arXiv HTML, Crossref and WebSearch)

| # | Source | Sort | Query | Relevant result and decision |
|---|---|---|---|---|
| C1 | arXiv HTML | date | "division of labor" OR specialization "multi-agent" LLM reinforcement learning | Loose query (403 hits). TERIM 2612.00471, DecArena 2611.15521, PROVE 2611.34215 (collusion in verification); none on auction swarms |
| C2 | arXiv HTML | date | self-orchestration bidding agents | MPT 2610.22322; **Markets, Not Planners 2608.23867** (read: abstract plus Sec. 1, 4.2, 4.3) |
| C3 | arXiv HTML | date | "market-based" LLM agents specialization | COALESCE 2506.01900 (outsourcing economics), not relevant |
| C4 | arXiv HTML | relevance | "pacing" "multi-agent reinforcement learning" specialization | 0 hits |
| C5 | arXiv HTML | date | "pacing equilibrium" learning agents | 2610.36666 (impossibility of no-regret for pacing bidders) |
| C6 | arXiv HTML | date | "load balancing" "expert specialization" mixture-of-experts | Hi-MoE 2605.08292; 2505.22323; DBES 2605.18498; Myth of expert specialization 2604.09780 (listings) |
| C7 | arXiv HTML; OpenAlex; Crossref | relevance | "response threshold" "division of labor"; response threshold reinforcement … | arXiv: 2308.07122, 1511.04769. OpenAlex: 429. Crossref: Theraulaz et al. 1998 (10.1098/rspb.1998.0299); Bonabeau 1996 fixed-threshold model; wasp-like agents (10.1023/b:agnt.0000018807.12771.60); Gorelick et al. 2004 DOL index (10.1086/424968). All metadata only |
| C8 | arXiv HTML; fetch | relevance | Decentralized RL: Global Decision-Making via Local Economic Transactions | Chang et al. 2007.02382 (abstract read; PDF unreadable) |
| C9 | arXiv HTML | date | "comparative advantage" multi-agent reinforcement learning specialization | Only 2602.08272 (abstract read) |
| C10 | arXiv HTML | date | budget-constrained auction LLM agents division of labor | 0 hits |
| C11 | citing (OpenAlex→S2) | — | 2606.02859; 2302.01180; 2610.22322 | All failed (429) |
| C12 | arXiv HTML | date | "bucket brigade" agents; Hayek auction LLM agents; "market-based post-training" | Only classifier-system papers, EoM and MPT themselves; no follow-ups found |
| C13 | arXiv HTML | date / relevance | karma auctions artificial currency; karma mechanism …; "Fisher market" MARL; "proportional fair" agent selection | Only 2403.04057; others 0 hits |
| C14 | Crossref | relevance | conscience in competitive learning; Price Equilibrium Routing; Rosen 1983; GT-PMARL | DeSieno 1988 (10.1109/icnn.1988.23839); PER (10.1007/978-981-95-4972-6_1, 27 Nov 2025); Rosen 1983 (10.1086/298003); GT-PMARL (10.18653/v1/2026.findings-acl.1920). Metadata only |
| C15 | WebSearch | engine | MoE routing as market equilibrium / Fisher market / auction | PER (utilization prices for MoE; snippet); **MoB 2512.10969** (read: abstract and Sec. 2–3); Expert Choice; MoE routing testbed 2604.07030 |
| C16 | WebSearch | engine | emergent division of labor identical LLM agents RL monopoly one agent takes all turns | PA-MAGRPO 2608.01425 (abstract read); Emergent Relational Order 2606.23764 (abstract read); **Mieczkowski 2503.15703** (abstract read); LIO |
| C17 | WebSearch | engine | budget pacing multipliers induce specialization comparative advantage … | Pacing literature (1706.07151, 2205.08674, 2609.34515, 2604.08517); **no paper links pacing to emergent specialization** |
| C18 | WebSearch | engine | ABM learning-by-doing comparative advantage emergent specialization | **DISCO 2609.36770** (read: abstract, intro, Sec. 4.3–4.6); **Cooperative agents specialize more but explore less 2612.07273** (abstract read); phase-transition model cond-mat/0212218 (snippet) |
| C19 | WebSearch | engine | multi-agent LLM post-training auction "right to act" budget/pacing/karma | **Gemp et al. 2610.22201** (read: abstract, Sec. 1, Sec. 2–2.1); DALA 2511.13193 (abstract read; budget-constrained VCG auction for speaking rights) |

**Decisions after the cross-check:**
- *Narrowed:* the claim is not "first emergent specialization". DISCO, MoB and role-emergence MARL already show emergent specialization, and DISCO already uses the NMI and entropy metrics.
- *Changed:* the core became the allocation rule (contest-weighted karma pacing) plus contestability probes, aimed at the winner-trains, single-body auction setting, with measurement as support.
- *Dropped as core:* second-price revenue share (Gemp et al. already benchmark 1st-price, 2nd-price and credit-conserving Vickrey protocols); difference-reward credit (well known); public-role cheap talk (Theory of Scene escapes the symmetry trap only with a designed reasoning schema over given roles, so roles are still not learned).
- *Kept as baselines:* count-based balancing; EOI/CDS diversity rewards.

## 5. Candidates and decisions

| Candidate | Status | Reason |
|---|---|---|
| A. Second-price (runner-up) revenue share so that profit is proportional to differentiation | Dropped | Does not stop monopoly by an absolutely stronger agent; alters MPT's credit semantics; protocol comparisons already exist in Gemp et al. |
| B. Difference-reward action credit (counterfactual surplus) | Dropped | Difference rewards and COMA are known; weakens learning in contested states |
| C. Count-based load balancing (bias, aux loss, conscience, utilization prices) | Baseline | MoE evidence that it suppresses specialization (P0124 and web) |
| D. Public positioning statements plus identity/diversity rewards | Ablation only | Theory of Scene; EOI/CDS exist |
| **E. KPCM: contest-weighted karma pacing + stratified contestability probes + measurement (Ricardian gain, deregulation test)** | **Top1** | Acts on all three obstacles; reuses MPT's machinery; falsifiable, with controls |

## 6. Final search before finalizing (web search 3 of 3)

**Core contribution being checked:** in auction-based post-training, where allocation decides training data, pricing only *contested* occupation with a conserved, redistributed currency and platform-side pacing turns absolute-advantage allocation into comparative-advantage segmentation of identical generalists, and counterfactual entry probes at uncontested turns keep niches contestable and bid learning supplied.

| # | Source | Sort | Query | Candidates (read depth) | Judgment |
|---|---|---|---|---|---|
| F1 | arXiv HTML | **newest first** | contestable markets learning agents | 2611.14974; **2103.08529** (abstract read); 1307.2569 | No contestability mechanism for learning swarms. 2103.08529 supports a price-following update |
| F2 | arXiv HTML | newest first | rich-get-richer specialization auction agents | 0 | No hits (not evidence) |
| F3 | arXiv HTML + Crossref | newest first / relevance | "competitive exclusion" learning agents; niche differentiation competitive exclusion … *(ecology phrasing)* | arXiv 0 (an OR variant returned off-topic Dec 2026 papers); Crossref ecology and labour titles only | No equivalent mechanism under ecology terms |
| F4 | arXiv HTML | newest first | mixture of experts auction routing; auction routing experts specialization winner trains *(MoE phrasing)* | **MoB 2512.10969** | Closest MoE-side mechanism; no budgets, sequential credit or monopoly analysis |
| F5 | arXiv HTML | newest first | auxiliary-loss-free load balancing bias; price-based load balancing experts dual variable specialization *(MoE phrasing)* | 2408.15664; 2611.09252 (Nov 2026); 2604.23036 (listing abstracts) | Count/utilization-based control exists; KPCM's contest weighting and karma redistribution not found |
| F6 | WebSearch | engine | "proportional fair" scheduling … comparative advantage … "multiuser diversity" agents *(wireless phrasing)* | Wireless PF papers only | Same "relative to own baseline" rule exists in wireless; no use for learning-agent specialization found |
| F7 | WebSearch + arXiv HTML | engine / relevance | LLM agent swarm market contested turns counterfactual probe entrant incumbent lock-in; Strategic Collusion of LLM Agents Market Division *(antitrust phrasing)* | ReflexiveMarket 2612.19908 (snippet); 2610.37448; **2410.00031** (listing abstract) | No entrant-probe mechanism; collusive market division by LLM agents is documented, supporting the probe rationale |
| F8 | arXiv HTML | newest first | emergent specialization identical agents; "lazy agent" multi-agent LLM RL | 2612.07273, DISCO, 2606.23764, **2511.02303** (abstract read) | Confirms failure modes and measurement prior art; no pricing or contestability mechanism |
| F9 | arXiv HTML | newest first | proportional response dynamics agents learning allocation; karma agents reinforcement learning | 0 | No hits (not evidence) |
| F10 | OpenAlex; Semantic Scholar; DataCite | relevance | karma pacing auction specialization agents; auction budget pacing emergent specialization MARL; auction division of labor learning agents | OpenAlex **429**; S2 **429**; DataCite 0 | **Not checked:** OpenAlex and S2 were unavailable, so Crossref, DataCite and built-in WebSearch were used as substitutes |

Also re-read in the final phase with the reading tool: the abstracts of DTE (2302.01180), MPT (2610.22322) and Theory of Scene (2609.32939).

**Library vs web, side by side.**
- *Closest via InsightPro:* 《202368》 EoM (auction economy of LLM agents; generalist does not monopolize) and 《457464》 DTE (niches by exclusion); mechanism sources 《96538》, 《456204》 and 《302317》.
- *Closest via public search:* MPT itself (not in the library), Gemp et al. 2610.22201, MoB 2512.10969 and DISCO 2609.36770.
- The two do not point to the same papers. **The work outside the library is closer** to the core contribution: MPT is the base, Gemp et al. cover self-interested sequential auctions and monopsony, MoB covers auction routing with winner-only training, and DISCO covers identical-agent specialization and its metrics.

**Novelty verdict.** The individual components are known: pacing, karma, count-based balancing, auction routing with winner-only training, NMI/entropy specialization metrics, and response-threshold specialization. The combination that forms the core contribution was not found as already done: contest-weighted karma pacing for comparative-advantage segmentation of co-learning LLM agents in a single-body auction swarm, plus entry probes at uncontested turns, plus the Ricardian-gain and deregulation evaluation. The overlap is stated in IDEAS.json `novelty_check`.

## 7. Risks not ruled out

1. OpenAlex and Semantic Scholar were unavailable for the whole run, so no citation-forward checks were possible. Economics and OR journal work, for example on budgets inducing specialization or on learning-by-doing with markets, may contain close results.
2. MPT came out in Oct 2026; very recent follow-ups may not yet be found by arXiv keyword search.
3. The premise may fail: identical generalists might specialize spontaneously, as EoM App. G's dilution argument suggests.
4. Pacing and karma guarantees assume stationary values; under co-learning, λ may oscillate.
5. At unit concurrency, specialists bring no execution benefit, so any gain must come from learning and may be small or due to capacity alone. The random-allocation control addresses this.
6. Monopsony shading in uncontested niches can starve upstream credit; a settlement fix is not yet specified.
7. Specialization can reduce exploration (2612.07273).
8. Several key sources were read only at abstract depth (FPPE, karma, Gaitonde et al., parallelizability, PA-MAGRPO, lazy agents, Learning in Markets, LangMARL, DALA). PER, aux-loss-free balancing, the MoE specialization papers and the response-threshold papers were seen only as snippets or metadata.
