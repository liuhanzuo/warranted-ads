# SEARCH_LOG — InsightPro ideate run, 2026-12-18 (ads-as-disclosure x MPT)

Run folder: `/home/desynchronize_agent/insightpro_runs/2026-12-18-ads-disclosure`
Tools (a tiny CPU-only Monte-Carlo check `scripts/dr_variance_check.py` was also run, see §5): `web_search.py` (search / citing / fetch, with `INSIGHTPRO_READING_OUT` set to this folder; receipts in `reading_receipts.jsonl`, request log in `web_requests.jsonl`, raw JSON in `raw/`), `insightpro.py`, the environment's own WebSearch tool, and two small helper wrappers in `scripts/`:
- `scripts/axs.sh` reads the arXiv HTML search page (`arxiv.org/search/?...&order=-announced_date_first` = newest first) through `web_search.py fetch`. I wrote it because the arXiv API (`export.arxiv.org`) returned HTTP 429 for this machine for the whole run.
- `scripts/axfull.sh` reads arXiv's full-text search (`search.arxiv.org`, sorted by date). I used it to find later papers citing a given title, because the `citing` command (OpenAlex, then Semantic Scholar) returned 429 every time.
- `scripts/retry_queue.sh` retried queued arXiv-API and OpenAlex queries in the background with backoff (`q1.tsv`/`q1_out.txt`, `q2.tsv`/`q2_out.txt`).

Background material (read-only, local): MPT paper text `/scratch/arxiv_2610.22322/paper.txt` (read in full: §1–5 and App. D, plus the bidding prompts in App. B). MPT code: `src/economy_engine/auction.py` (whole file), `engine.py` (lines 1–200), `chain_base.py` (lines 85–135 and 250–300), `counterfactual_driver.py` (lines 1–120 and 300–331). I checked these facts in the code: rent 0.05 is charged only to the winner; bid level 0 means pass; when every agent passes, the turn reopens at the 0.2 floor; bid rows are trained only through counterfactual preference pairs in the bid phase (4 act : 1 bid); branches are scored on state deltas after a short horizon (`p` turns).

## Tool failures and rate limits (recorded honestly)
- **arXiv API (`export.arxiv.org`)**: the first two queries of the run (O1, O2) succeeded. Every later call returned HTTP 429: manual calls during the opening survey and step 4, and background-queue attempts from 04:37 onward, 5 tries per query with backoff (`q1_out.txt`). Workaround: the arXiv HTML search and full-text search pages worked throughout and are logged as source "arXiv (HTML search)". **Recovery:** the last queued query succeeded at 05:11 (`q1_out.txt`), and the API then answered the manual final-search re-run queries in §5 (some 429s remained, handled by waiting).
- **OpenAlex**: HTTP 429 on every attempt: two manual calls in the opening survey, one manual call in the final search, and background-queue attempts from 04:45 onward (`q1_out.txt`, `q2_out.txt`). **No OpenAlex result was obtained in this run** (the `q2` queue finished at 05:30: all 15 OpenAlex attempts, 3 queries x 5 tries, returned 429). I made up for it with Crossref, DataCite, arXiv HTML and WebSearch. This is a gap: no OpenAlex coverage of journals or other disciplines.
- **Semantic Scholar** (curl to the public graph API, and as the fallback inside `citing`): HTTP 429.
- **`citing`** for 2101.10276 and 2602.14076 failed (OpenAlex 429 and S2 429). Substitute: `search.arxiv.org` full-text search for the exact title. This only covers citing papers on arXiv.
- **SSRN** fetch (10.2139/ssrn.6884058) returned 403; I read the abstract through the Crossref API instead.
- **PDF reading**: `pdftotext` is not installed, so I read every full text from arXiv HTML pages.
- No search with no hits is treated as evidence of novelty.

---

## 1. Opening survey (web search 1 of 3, before InsightPro)

| # | Source | Sort | Query | Result / notes |
|---|---|---|---|---|
| O1 | arXiv API | date | `cheap talk LLM agents` | 12 hits. 2609.16270 (cheap talk stabilises LLM strategic play), 2607.26120 (Werewolf: objective misalignment is invisible in public cheap talk), 2607.05132 (*When Agents Lie*: private intent / announcement / action; models read announcements as binding or as cheap talk), 2606.07790 (Byzantine cheap talk), 2604.09917 (*Explanatory Equilibrium*: probabilistic audits of reasoning artefacts), 2604.04782 (*Cheap Talk, Empty Promise*: about 56.6% deviation from announcements), 2602.00970 (MixTalk: verifiable vs unverifiable claims), 2510.20963 (debate reduces to a cheap-talk game), 2510.05748 |
| O2 | arXiv API | date | `auction multi-agent LLM coordination` | 4 hits. 2606.02859 *Economy of Minds* (auctions, payments, "without explicit ... communication protocols"), 2610.41044, 2510.04303 (collusion audit including first-price auctions) |
| O3 | OpenAlex | relevance | `cheap talk emergent communication mixed-motive reinforcement learning` | **HTTP 429** (retried in background; never succeeded) |
| O4 | Crossref | relevance | `cheap talk communication reinforcement learning agents` | Hu & Ouyang 2026 SSRN 6884058 *When Talk is not Cheap: Communication and Agency Problems in LLM Agents* (abstract via Crossref API: requiring a verbal promise raises cooperation 13–17 pp; LLM principals over-trust); 10.1086/684197 (2015) |
| O5 | arXiv API / arXiv HTML / S2 | date | `survey LLM multi-agent communication` | **429** on all three |
| O6 | Crossref | relevance | `survey large language model multi-agent systems communication` | weak hits (book chapters, a 2024 survey) |
| O7 | DataCite | relevance | `cheap talk multi-agent reinforcement learning` | 2303.10733 *Cheap Talk Discovery and Utilization in MARL*; 1804.03980 *Emergent Communication through Negotiation* |
| O8 | WebSearch | — | `survey LLM multi-agent systems communication mechanism design incentives 2026 arXiv` | 2601.15047 *Game-Theoretic Lens on LLM-based MAS* (survey; lists incentive-compatible communication protocols as an open direction); 2502.14321 *Beyond Self-Talk* (communication-centric survey, v3 May 2026); 2605.14892; 2612.11426 |
| O9 | WebSearch | — | `LLM agents pre-auction announcements bidding cheap talk mechanism design arXiv` | 2603.17733 *Pre-auction strategic communication* (theory); 2605.10059 *TruthMarketTwin* (announcements vs escrow-backed warrants, e-commerce); 2511.13193 DALA (auction for speaking rights); InfoBid 2503.22726; 2507.01413 |
| O10 | WebSearch | — | `"market-based post-training" OR "Economy of Minds" ... follow-up 2026` | MPT 2610.22322; EoM 2606.02859; **2610.22201** *Decentralized LLM Workflows via Sequential Auctions* (self-interested bidders, bid shading, credit-conserving Vickrey) |
| O11 | WebSearch | — | `benchmark mixed-motive LLM agents communication incentives cooperation 2026` | CoopEval 2604.15267 (contracting and mediation work best); M3-Bench 2601.08462 (commitment–action consistency) |

**Frontier picture.**
1. Auction-based self-orchestration of LLM agents is a 2026 line of work: EoM (frozen weights, evolution), then MPT (weights trained, bids as revenue shares, counterfactual bid preferences), then sequential-auction workflows (self-interested bidders, shading). **None of them gives agents a pre-auction communication channel.**
2. LLM cheap-talk work is mostly *evaluation*. It finds that announcements stabilise play but are broken often, that models disagree on whether announcements bind, and that misalignment is hidden in public talk.
3. Mechanism-side fixes that are appearing: warrants and escrow (TruthMarketTwin), probabilistic audits of reasoning artefacts (Explanatory Equilibrium), contracting and mediation (CoopEval).
4. Recent work claims to have solved, or substantially advanced, cooperative credit assignment for multi-agent LLM RL (MPT, and later CCPO/COSAC, see §3). It does not claim to have solved incentive-compatible communication under mixed motives.

---

## 2. InsightPro exploration (API; actual queries)

Domain search:
- `domains "decentralized LLM agents bid in auctions for the right to act; pre-auction cheap talk announcements, credit assignment and incentive alignment in mixed-motive multi-agent post-training"` returned learning-auctions-pricing (1.000), pretraining-objectives (0.759), **multi-agent-coordination (0.739)**, cooperation-norms (0.628), rlvr-reasoning, agentic-rl, preference-reward-alignment, coop-marl.
- `domains "agents send non-binding messages about intentions before acting; strategic information transmission, persuasion and truthful disclosure in learning agents"` returned llm-strategic-negotiation, stackelberg-commitment-design, emergent-communication, conversational-agent-ux, misinformation-detection, intent-inference, ...
- `names` for mechanism / communication / forecasting / game.

**Choice of main domain: `multi-agent-coordination`** (LLM multi-agent collaboration and failure attribution). Reason: the system in question (MPT) is LLM multi-agent post-training, and its central open problem, credit assignment in multi-agent LLM RL (P0146), is the problem the bid-as-credit design targets. The top-ranked domain, learning-auctions-pricing, is about ad and resource auction theory and serves as a cross-domain source. I also used stackelberg-commitment-design (truthful elicitation, verification), emergent-communication (communication under conflicting interests), llm-strategic-negotiation and cooperation-norms as cross-domain sources.

Entry-level queries (reading depth: entry text plus up to 5 member-evidence items each, unless noted):
- `domain multi-agent-coordination` (top 8 insights + top 8 problems read).
- `semantic "self-interested agents misreport ... non-binding messages ..." --kind problem` returned **emergent-communication-P0008** (6 papers), stackelberg-commitment-design-P0100, partial-feedback-bandits-P0371, ...
- `semantic "proper scoring rules for conditional predictions that influence which action is taken ..."` returned **stackelberg-commitment-design-I0043** (7), causal-effect-estimation-I0282, ...
- `entries emergent-communication --kind insight/problem` (all 5 insights and 6 problems read in full).
- `semantic ... --domain learning-auctions-pricing` returned I0376, I0403, P0217, **I0414** (reverse second price, pay marginal over runner-up).
- `semantic "sender makes claims that can be verified ex post ..." --domain stackelberg-commitment-design` returned I0164 (mediated cheap talk), P0135, **I0072** (26 papers; spot checks and peer prediction), **P0217** (competence over-reporting, limited verification).
- `semantic ... --domain multi-agent-coordination` (unreliable claims) returned P0134 (message trust), P0109, P0080, P0172.
- `semantic "LLM agents break public announcements ..."` returned **llm-strategic-negotiation-I0048** (CTRL-D counterfactual payoffs).
- `semantic "agents announce intended actions ... intention sharing"` returned multi-agent-coordination-I0095, coop-marl-I0178 (attacks on incentive channels), multi-agent-coordination-I0167.
- `semantic "... outcome-conditional contracts ..." --domain cooperation-norms` returned P0090, P0033 (25), I0044, **I0112** (CoopEval / ALIGN / Shapley-Coop).
- Lexical `search "bucket brigade"`, `"decision market"`, `"classifier system"` gave no relevant matches. The library does not contain EoM, MPT, decision markets or XCS.
- Core-contribution semantic check (step 6.1): `semantic "agents publicly forecast the value of their own action before an auction; forecasts scored ... losing agents ... restoring the environment ..."` returned only distant entries (agent-env-benchmark-I0189, learning-auctions-pricing-P0103, conformal-prediction-I0157 IPW correction). **No library entry implements the mechanism.**

Full entry reads (`entry`): multi-agent-coordination-P0146; emergent-communication-P0008, -I0037; stackelberg-commitment-design-I0072, -I0043, -P0217; learning-auctions-pricing-I0414; llm-strategic-negotiation-I0048; cooperation-norms-I0112.
Paper records read (`papers`; structured card only, not full text): 247186 (Cao et al. 2018), 223027 (adversarial communication 2020), 451796 (Noukhovitch et al. 2021), 458550 (Meir et al. 2026), 205969 (Test-Time Compute Games 2026), 235421 (CTRL-D 2025), 189137 (Shapley-Coop 2025).

Candidates I explored and their fate:
- **C1 (chosen)**: counterfactually-audited warranted announcements (CAWA), plus a pivot baseline.
- **C2**: declared-dependency credit routing. The "why" part of an ad would name the upstream contributor, and the bucket-brigade share would go to that agent (a multi-touch attribution analogue). Dropped: the winner is indifferent to who receives its share, so the incentive story is weak, and checking dependency claims needs ablation counterfactuals of past actions.
- **C3**: information design by the platform (Bayesian persuasion through the ledger). Dropped: it conflicts with the "platform makes no decisions" constraint and is not about the agents' own ads.
- **C4**: costly ads (money-burning signal, Milgrom–Roberts). Dropped: the MPT bid already is a costly signal, burning credit wastes learning signal, and warranties dominate it.

---

## 3. Web cross-check after InsightPro (web search 2 of 3), including direction searches

### 3a. Item-by-item checks
| Item | Source / sort | Query or action | Found | Effect |
|---|---|---|---|---|
| P0146 (core problem) | arXiv HTML, date | `multi-agent LLM reinforcement learning credit assignment` (82 hits) | newest are mostly single-agent multi-turn credit (2612.28717, 2610.29427, 2610.25384, ...) | progress is in cooperative or single-agent settings |
| P0146 | arXiv HTML, date | `counterfactual credit assignment multi-agent LLM` (8 hits) | 2603.21563 CCPO/SEPO (counterfactual removal; self/peer-evaluated credit), 2604.17693 COSAC (SeqAU, aristocrat utility), 2609.30734, 2605.14483 COLLATOR, 2612.28717 | all assume a shared reward and trusted signals. Changed: the credit component targets mixed motives, and COSAC/CCPO become baselines at λ=1 |
| P0008 | arXiv HTML, date | `cheap talk reinforcement learning self-interested` | only 1804.03980 | — |
| P0008 | arXiv HTML, date | `LLM agents honest communication training`; `LLM agents truthful communication incentives reinforcement learning` | no relevant hits / no results | not evidence of novelty |
| I0037 + paper 451796 | arXiv full text (search.arxiv.org), date | `"Emergent Communication under Competition"` (24 citing docs) | **2602.12035 Calvano et al. 2026** (RL senders under misalignment generate *informative cycles*, not babbling); 2511.19405 (Advantage Alignment for LLMs; RL LLMs become opportunistic); 2406.18872 (LM self-play in DoND) | qualifies I0037. Changed: H1 now tests babbling/manipulation against informative cycles |
| paper 247186 | arXiv full text, date | `"Emergent Communication through Negotiation"` (100 citing; top 10 titles scanned) | 2609.35402, 2602.11583 (Five Ws survey), ... | no LLM-market follow-up found |
| I0072 / P0217 (spot checks) | reading tool | 2602.14076 abstract + HTML 0–5000 | minimal verification with dominant-strategy truthfulness and no penalty for truthful reporters; noisy verification via proper scoring | adopt the no-penalty requirement, giving the skill-score normalisation |
| I0072 | `citing 2602.14076` | — | **429** (OpenAlex, S2); full-text search found 0 citing arXiv docs | — |
| I0043 (proper scoring) | Crossref API | 10.1145/2556271 abstract (Chen, Kash, Ruberry, Shnayder 2014) | strictly proper decision making needs a **completely mixed** decision strategy | key obstacle |
| I0043 | arXiv HTML, date | `"decision scoring rule"`; `"decision markets"`; `"eliciting predictions" decision` | 2212.00271 Wang & Pfeiffer (decision scoring rules in multi-agent learning; a deterministic rule leads to manipulation); 2303.10857 proxy forecasting (deterministic rule via proxies); 2603.28705; 2611.41843; 2103.10011 | Changed: move the randomisation from the *allocation* to the *audit* (restorable branches) |
| I0414 | WebSearch + arXiv abs | 2610.22201, 2610.20587 | credit-conserving Vickrey; first-price PoA in agentic markets | pivot uses warranted forecasts, not bids |
| I0048 | arXiv HTML, date (final search) | — | 2610.01514 counterfactual audits of LLM self-reports | counterfactual branch is used as an audit, not as a detector |
| I0112 | arXiv HTML, relevance | `formal contracting multi-agent reinforcement learning` | 2208.10469 *Formal Contracts Mitigate Social Dilemmas in MARL* | warranty = ledger-enforced outcome-contingent contract |
| MPT neighbours | arXiv full text, date | `"Learning Self-Orchestration in Decentralized Agent Swarms"`, `"Economy of Minds"`, `"market-based post-training"` | MPT: 1 citer (2611.30185, reward hacking spread); EoM: 25 (2610.22201, 2610.20587, 2610.16621 AgentCue, 2612.26870 ReValue, ...) | **no follow-up adds announcements** |

### 3b. Direction searches (similar mechanisms, combinations, strongest baselines)
| # | Source | Sort | Query | Relevant findings |
|---|---|---|---|---|
| D1 | arXiv HTML | date | `cheap talk auction` | 2606.01250 (cheap talk in bilateral trade), 2603.17733 (pre-auction communication), theory only |
| D2 | arXiv HTML | date | `proper scoring rule multi-agent reinforcement learning` | 2610.22684 AlphaBet (proper scoring as RL reward for LLM forecasters), 2610.18614 (agent learns to predict its own failure) |
| D3 | arXiv HTML | date | `announcement bidding LLM agents` | no results |
| D4 | WebSearch | — | `Parker Van Alstyne audited advertising auction warrant truthful claims 2026` | **2607.16586 Audited Auctions** (audit-and-penalty internalises ad externalities), **2612.12337 PCCA** (claims verified independently of bids; *random audits of accepted claims*), Nichols et al. 2026 (voluntary warrants) |
| D5 | WebSearch | — | `MARL agents announce forecasts scored by proper scoring rule before bidding auction allocation counterfactual verification` | no paper with the whole setup; 2212.00271, 2303.10857 closest |
| D6 | arXiv HTML | date | `self-reported confidence routing LLM agents`; `LLM agents bid confidence task allocation` | no results |
| D7 | Crossref | relevance | `Classifier fitness based on accuracy` | Wilson 1995 XCS (10.1162/evco.1995.3.2.149): accuracy-based classifier fitness in the bucket-brigade lineage (non-strategic) |

Reading-tool fetches for this step (see `reading_receipts.jsonl`): abstracts of 2605.10059, 2612.12337, 2607.16586, 2212.00271, 2303.10857, 2602.14076, 2610.22201, 2511.13193, 2602.02751 (SALE: plans as bids, central cost-value scorer), 2604.09917, 2602.12035, 2511.19405, 2406.18872, 2611.30185, 2610.20587, 2610.16621, 2612.26870, 2603.21563, 2604.17693, 2605.03310. Partial full text: 2605.10059 HTML chars 3243–9243 (intro: warrant evidence base); 2612.12337 HTML 531–7531 (abstract, intro, related work); 2212.00271 HTML 0–5000 and 15000–27000 (§3.3 decision scoring = proper score / Φ_A, full support needed); MPT 2610.22322 HTML 0–3000 and 9000–18000 (§2.1–2.3).

**Decision after step 4.** Continue with C1, narrowed. (i) The novelty cannot be "warrants for agent claims": TruthMarketTwin, PCCA and Audited Auctions already do that, and they audit accepted claims. (ii) It also cannot be "decision scoring in multi-agent learning": Wang & Pfeiffer already do that, using a stochastic decision rule. The remaining increment is: (a) audit randomisation over non-winning announcements, through restorable counterfactual branches that MPT already pays for, keeps forecasts proper under a deterministic, ad-influenced auction; (b) a diagnosis of the MPT-specific manipulation channel ("shill" inflation by the previous actor, who earns a share of the next winner's bid), which winner-only audits cannot catch; (c) use of the audited forecasts as an unbiased opportunity-cost baseline in the bucket-brigade credit.

---

## 4. Final search before finalizing (web search 3 of 3), first pass

Core contribution searched (6.1): *a counterfactually-audited warranty for pre-auction announcements in revenue-share LLM agent markets. Every announcement is a forecast of the announcer's own conditional value. The winner's forecast is resolved on the realised path. A report-independent random non-winner is resolved on a restored branch and scored with inverse-audit-propensity weighting. This keeps forecasts strictly proper even though they influence allocation, blocks the "shill" channel created by bid-as-credit, and supplies an unbiased opportunity-cost baseline for credit assignment.*

| # | Source | Sort | Query | Candidates read (abstract unless noted) | Judgment |
|---|---|---|---|---|---|
| F1 | arXiv HTML | **date** | `audit proper scoring rule agents` | **2610.01514** *How the Audit Rule Shapes Faithful Factor Explanations in LLMs* (Oct 2026; read abstract + HTML intro chars 2469–8469); 2608.20938 | **Closest technique outside the library.** Counterfactual audits of LLM self-reports scored by a proper score (CBS). Report-dependent auditing creates a suppression incentive; report-independent audits, or a floor, fix it. Single model explaining its own input factors: no market, no allocation, no multi-agent training. I adopt its lesson (uniform, report-independent audit choice) |
| F2 | WebSearch | — | `decision market incentive compatible deterministic decision rule by simulating unchosen actions counterfactual resolution randomized verification` | Chen et al. WINE 2011 / TEAC 2014; Othman & Sandholm 2010; 2303.10857; 2212.00271; *Manipulation in Conditional Decision Markets* (2017) | no work resolves unchosen-action forecasts by simulation and randomised audit; the standard fixes are stochastic decision rules or proxies (neighbouring-field phrasing: decision markets / forecasting) |
| F3 | WebSearch | — | `LLM agents trained with reinforcement learning to make honest public announcements before auction bidding warranty penalty multi-agent` | 2605.10059; **2607.28330** CARP (reputation penalties for LLM merchant agents, Jul 2026); **2512.00513** (approximate VCG plus immediate penalty with RL prosumers); InfoBid 2503.22726 | warrant and penalty mechanisms exist for agent markets, but prompted or in single-shot trades; no counterfactual audits of losers and no bid-as-credit |
| F4 | Crossref | relevance | `informational role of warranties private disclosure product quality`; `price and advertising signals of product quality`; `Optimal Allocation with Costly Verification` | Grossman 1981 (10.1086/466995); *Comparing Quality Signals: Are Warranties Better than Advertisements* (SSRN 320860, 2002); Milgrom & Roberts 1986 (10.1086/261408); Ben-Porath, Dekel & Lipman 2014 (10.1257/aer.104.12.3779) | economics and marketing describe the same mechanism (warranties as credible disclosure; allocation with costly verification of claims), but for winners or sellers whose outcomes are observed; none can verify losers' counterfactual claims |
| F5 | DataCite | relevance | `allocation costly verification evidence mechanism design` | noise only | no relevant hit (recorded, not evidence) |
| F6 | arXiv HTML | relevance | `market-based task allocation robots strategic misreporting`; `multi-robot auction untruthful bids`; `auction task allocation robots trust` | no results ×3 | robotics MRTA phrasing gave nothing; not evidence of novelty |
| F7 | arXiv HTML + Crossref | relevance | `accuracy-based classifier system prediction`; `Toward a model of intelligence as an economy of agents` | Wilson 1995 XCS; Baum 1999 (10.1023/a:1007593124513) | in the bucket-brigade lineage, prediction accuracy is already used as fitness (XCS), but the agents are non-strategic and fitness feeds evolution, not incentives. Cited as prior |
| F8 | arXiv HTML | **date** | `shill bidding learning agents`; `pre-play communication auction learning`; `cheap talk credit assignment`; `LLM agents auction communication channel` | no results ×4 | not evidence; the shill channel in revenue-share markets was not found described anywhere |
| F9 | arXiv HTML | **date** | `decision market LLM` (318 hits; newest scanned); `warranted claims agents` (21 hits; newest scanned) | nothing relevant (trading agents, evidence transport) | — |
| F10 | OpenAlex | relevance | `decision scoring rules decision markets incentive compatibility`; `warranty signaling verifiable claims audit penalty auction`; `cheap talk learning agents auction bidding communication` (background queue `q2.tsv`) | **HTTP 429 on every attempt** (see `q2_out.txt`) | **OpenAlex not covered.** Crossref and DataCite were used as the non-arXiv sources |

**Library vs. outside, side by side.** InsightPro's closest items are 《458550》 Meir et al. 2026 (truthful competence reporting with minimal verification), the members of stackelberg-commitment-design-I0043 (forecast competitions, proper scoring), and 《247186》/《451796》 (cheap talk fails or degrades under conflicting interests). They are the same *kind* of work as the outside findings (elicitation with verification; cheap talk under misalignment), but none of them is set in an allocation market. **The outside work is closer to the core contribution**: 2610.01514 (counterfactual audits plus a proper score plus report-independent auditing for LLM self-reports), 2212.00271 / Chen et al. 2014 (decision scoring needs full-support decisions), 2612.12337 / 2607.16586 / 2605.10059 (warrants and audits of accepted claims in ad and agent markets), and MPT (the base mechanism, with no communication).

**Novelty verdict (first pass; SUPERSEDED by §5 — the arXiv API re-run found APSM 2610.33728, which already covers ingredient (2)).** No prior work found combines all of the following: (1) public pre-auction announcements in a bid-as-credit LLM market; (2) audit randomisation over *non-winning* announcements via restorable branches with inverse-propensity proper scoring (a deterministic allocation kept proper); (3) a diagnosis of the predecessor "shill" channel; (4) audited forecasts used as an opportunity-cost baseline in post-training. Each ingredient has close precedents. The properness argument is an elementary law-of-total-expectation step that resembles Chen et al.'s inverse-probability decision scoring and 2610.01514's report-independent audits. The paper's weight must therefore come from the market-specific diagnosis, the integration with MPT's branches, and the experiments. **Risks I could not rule out**: concurrent preprints indexed only in OpenAlex or Semantic Scholar (both unavailable); workshop papers on LLM agent markets with announcements; economics working papers on verification of losing bids.

---

## 5. Final search, continued: overlap found, core revised, final search re-run

### 5a. Overlap found (arXiv API, after it recovered)
| # | Source | Sort | Query | Candidates | Judgment |
|---|---|---|---|---|---|
| F11 | arXiv API | date | `abs:"proper scoring" AND abs:audit` | **2610.33728 APSM** *Strategic Calibration in LLM Multi-Agent Systems: Audited Pivot Scoring for Truthful Elicitation* (Zhou, Zhang, Xu, Wu, **24 Oct 2026**; read abstract plus HTML chars 0–14000 and 13500–25500); 2610.01514; others irrelevant | **Overlap with the first-pass core.** The platform runs a Top-K selection by reported confidence and compensates the selection benefit G; every candidate, including unselected ones, is audited by report-independent Bernoulli(ε) with IPW; Clarke pivot; normalized Brier score; theorem: strict expected truthfulness; audit variance O(1/ε) noted. Outcomes are static verifiable labels (AgentWebBench, database diagnosis); inference time with an agent-local utility calculator; no RL training, no counterfactual environment, no bid market |
| F12 | arXiv API | date | `abs:"cheap talk" AND abs:auction`; `abs:announcements AND abs:LLM AND abs:bidding`; `abs:"decision scoring" OR abs:"decision market"`; `abs:"counterfactual" AND abs:"proper scoring" AND abs:agents` | 2606.01250, 2603.17733, 1407.5373 (theory); 2607.09921 (irrelevant); 2610.01514 | nothing beyond APSM |

**Decision (protocol 6.4).** Drop "IPW audits + pivot + proper score under allocation dependence" as a claimed contribution; adopt it and credit APSM. Revised core: **ads as elicited control variates.** Warranted forecasts enter learning and settlement only as control variates: DR counterfactual margins for bid learning on all contested turns with π-fraction branching, own-forecast action baselines, and a DR pivot charge. Supporting pieces:
- a variance identity: warranty loss = excess learning-signal variance × (1 − π)/π;
- a matched-budget dominance condition;
- counterfactual-branch audits in a decentralized bid-as-credit market;
- the shill diagnosis.

Borrowed from the library for this step: off-policy-evaluation-I0002 (DR / control variates) and conformal-prediction-I0157 (《204743》, IPW/DR under prediction-driven selection).

### 5b. Re-run of the final search for the revised core
Revised core searched: *strategic agents' incentivized (properly scored, counterfactually audited) forecasts used as the outcome model / control variate in doubly robust counterfactual credit and bid learning for market-based multi-agent LLM post-training; a variance identity linking warranty loss to learning-signal variance; fewer counterfactual branches.*

| # | Source | Sort | Query | Candidates read | Judgment |
|---|---|---|---|---|---|
| R1 | arXiv full text (search.arxiv.org) | date | `"Audited Pivot Scoring"` | only APSM itself | no follow-ups or citers yet |
| R2 | arXiv API | date | `abs:"strategic calibration" OR abs:"audited pivot"`; `abs:"counterfactual" AND abs:bids AND abs:"preference"` | APSM + irrelevant; 0 | — |
| R3 | arXiv API / Crossref / arXiv HTML | date / relevance | `abs:"market-based reinforcement learning" OR abs:"Hayek machine"` (0); Crossref *Market-Based Reinforcement Learning in Partially Observable Worlds* (2001, 10.1007/3-540-44668-0_120); `"Hayek machine"` (no results); `abs:"bucket brigade"` (QRAM, robotics 2608.27085) | classic market-RL lineage, non-strategic | prior lineage only |
| R4 | arXiv API | date | `abs:"value estimates" AND abs:"multi-agent" AND abs:"self-report"` (0); `abs:"amortized" AND abs:"counterfactual" AND abs:"multi-agent"` (2609.35267, irrelevant) | — | not evidence of novelty |
| R5 | WebSearch | — | `multi-agent LLM agents self-reported value forecasts replace counterfactual rollouts ... audited forecasts` | CCPO/SEPO 2603.21563 (self/peer assessments replace counterfactual calls, cooperative); **C3 2603.06859** (abstract: learned critic 0.29 vs executed counterfactuals 0.69 rank correlation); 2602.13262 (LLM judge amortizing counterfactuals, proposal only); TWICE 2610.31544; survey 2604.09459 | none uses strategic, incentivized forecasts; C3 is recorded as a **risk** (forecast accuracy) |
| R6 | arXiv API | date | `abs:"doubly robust" AND abs:"credit assignment"` (2611.30951, sepsis); `"doubly robust" AND "multi-agent" AND counterfactual` (0); `"doubly robust" AND "strategic" AND "forecasts"` (0); `"doubly robust" AND "multi-agent reinforcement learning"` (0); `"control variate" AND "multi-agent" AND "policy gradient"` (0) | — | 0-hit queries are not evidence |
| R7 | arXiv API | date | `abs:"doubly robust" AND abs:"LLM" AND abs:"reinforcement learning"` | 2611.30951, 2608.11787 (irrelevant) | — |
| R8 | arXiv API | date / relevance | `abs:"proper scoring" AND abs:"control variate"` (0); `abs:"elicitation" AND abs:"doubly robust"` (0); `abs:"control variate" AND abs:incentive` (0); `abs:"control variates" AND abs:elicitation` (0); `abs:"doubly robust" AND abs:"mechanism design"` (0); `abs:"doubly robust" AND abs:"truthful"` (19; newest scanned: CUPA 2612.16098, others irrelevant) | — | the "elicited control variate" combination was not found; 0 hits are not evidence |
| R9 | arXiv API | date | `abs:"prediction-powered" AND abs:incentive` / `abs:strategic` / `abs:"scoring rule"`; `abs:"active statistical inference"` | 2603.27414 MultiPPI (non-strategic); **2603.27049** *Overcoming the Incentive Collapse Paradox* (ICML 2026; abstract read: sentinel auditing for unobserved human effort + incentive-aware active statistical inference) | neighbour: incentives + IPW inference, but for effort, not forecasts as control variates; no market or RL |
| R10 | WebSearch | — | `incentive compatible predictions as control variates doubly robust estimator strategic forecasters proper scoring rule variance reduction` | Witkowski et al. forecasting competitions (2101.01816, Mgmt Sci 10.1287/mnsc.2022.4410); performative scoring 2510.21335, 2207.02847 (snippets only) | no combination found; performative-prediction risk noted (failure condition 5) |
| R11 | WebSearch | — | `LLM agents self-reported value predictions reduce counterfactual rollouts multi-agent credit assignment doubly robust incentive 2026` | **2606.05263 PCCC-RL** (ACML 2026; abstract: predicts each action's credit, replays a random subset, corrects with recorded selection probabilities; single agent, learned predictor); **2604.22785** Marginal-Contribution PG (abstract plus snippet: winner-take-all routing biased; contribution signals; DR form with known propensities); 2606.05263 / 2612.09361 / 2612.07560 noted | **closest on the estimator side**: DR / IPW-corrected predicted credit already exists for non-strategic predictors. Changed: the claim is narrowed to *strategic, incentivized* predictors plus the alignment identity; PCCC-RL-style DR and a platform critic become baselines (A6, A7) |
| R12 | arXiv full text | date | `"Calibrated Counterfactual Replay"` (1 hit: itself); `"Marginal-Contribution Policy Gradients"` (3 hits: itself, C3, **2612.10834 CoMO**) | CoMO (abstract: counterfactual message rewards for communication in swarms, cooperative) | communication credit in cooperative swarms; baseline A8 |
| R13 | InsightPro semantic | — | `self-interested agents report predictions used as the outcome model in a doubly robust estimator; proper scoring rule makes truthful report variance-minimizing control variate; random audits with IPW` | conformal-prediction-I0118, I0060, I0116, I0097, I0144 (prediction-powered / AIPW with non-strategic predictors); stackelberg-commitment-design-P0039 (self-interested forecasters, missing outcomes) | the library holds both halves, not the combination |
| R14 | OpenAlex (background queue) | relevance | 3 queries in `q2.tsv` | **429 on every attempt** | not covered |
| R15 | Crossref (last item of the `q2` queue, 05:30) | relevance | `counterfactual audit proper scoring rule self-report agents` | 12 hits, all irrelevant (generic proper-scoring papers; SSRN 6537180 on AI agents and counterfactual reproducibility audits) | no overlap among Crossref hits |

**Sanity check of the revised claims (not literature evidence).** `scripts/dr_variance_check.py` (pure Python, seconds) confirms Var(m + (z/π)(Y − m)) = σ²/π + ((1 − π)/π)(m − μ)²: simulated 0.1593 / 0.431 / 0.0602 vs predicted 0.16 / 0.43 / 0.06. It also confirms the matched-budget dominance condition d² < Var(Δ) + σ_w² in three cases (DR better at d = 0 and d = 0.3; worse at d = 0.5).

### 5c. Library vs. outside (revised)
- **Closest outside the library:** APSM 2610.33728 (24 Oct 2026) for the elicitation layer; PCCC-RL 2606.05263 and 2604.22785 for DR / IPW-corrected predicted credit; MPT for the setting. Outside work is closer than anything in the library.
- **Closest inside the library:** stackelberg-commitment-design-P0039 / I0043 / I0072 and 《458550》 (strategic forecasting and verification without allocation-coupled counterfactuals); conformal-prediction-I0116 / I0118 / I0157 and off-policy-evaluation-I0002 (DR with non-strategic predictors).
- **Consistency:** the library and the web agree on the halves; neither side has the combination.

### 5d. Novelty verdict (final)
**Partially new.**
- Already done (credited): the elicitation core (IPW-audited proper scoring + pivot under allocation dependence; APSM) and DR correction of predicted credit with random replay (PCCC-RL; 2604.22785).
- Not found in any source I could reach: the specific combination of
  - (i) strategic agents' warranted forecasts as DR control variates for bid and credit learning in multi-agent LLM post-training;
  - (ii) the variance identity making the warranty a Pigouvian charge on learning-signal variance;
  - (iii) counterfactual-branch audits of losing announcements in a decentralized bid-as-credit market;
  - (iv) the predecessor shill channel.
- Each proposition is elementary; value depends on experiments H3–H6 and H1/H2.

**Unresolved risks:**
- concurrent preprints indexed only in OpenAlex or Semantic Scholar (both unavailable all run);
- citers of APSM / PCCC-RL not on arXiv;
- PDFs not readable (no pdftotext), so APSM's appendix and 2604.22785's DR appendix were not read in full.
