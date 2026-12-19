# SEARCH_LOG — InsightPro ideate run 2026-12-18 (reviews / peer prediction / prediction markets x MPT bidding)

Run folder: `/home/desynchronize_agent/insightpro_runs/2026-12-18-reviews-prediction`
Raw outputs of every query are in `raw/` (file name given per query); reading receipts written by
`web_search.py fetch` are in `reading_receipts.jsonl` / `reading_cache/`; helper scripts in `scripts/`
(`q.sh` wraps `web_search.py`; `arxivweb.py` queries the arXiv web search page because the arXiv API was rate-limited;
`abs.sh` fetches arXiv abstract pages through `web_search.py fetch` so that a reading receipt is recorded).

Background material read before the protocol (read-only, provided by the user): MPT paper text
`/scratch/arxiv_2610.22322/paper.txt` (read in full: §1–5, Appendix A pseudo-code, B.1.6, D limitations) and MPT code
(`src/economy_engine/auction.py`, `engine.py`, `counterfactual_driver.py`, parts of `chain_base.py`,
`scripts/train_mc_mpt.sh` header). Code facts used later: rent 0.05 charged only to the turn winner; all-pass turns
reopen at the 0.2 floor; the counterfactual phase works on up to 4 contested turns per episode, resamples the winner's
bid answer (script comment: up to 6 times; paper: up to 3), restores the snapshot onto two spare slots and runs each
branch for 4 more turns; "Bid iterations carry no policy-gradient rows" (script comment).

## Tool failures and rate limits (honest record)

| Source | What happened | Effect |
|---|---|---|
| arXiv API (`export.arxiv.org`, via `web_search.py --source arxiv`) | HTTP 429 on every attempt (3 attempts at the start of the run) | Replaced by the arXiv web search page (`arxiv.org/search`, `order=-announced_date_first` = newest first) through `scripts/arxivweb.py`; this page also returned 429 twice (os8/os9) and worked otherwise. |
| OpenAlex (`web_search.py --source openalex`, `citing`) | HTTP 429 on all attempts (opening survey x3, cross-check x1, final search x1); a direct curl in the final search returned 429 with `reason: daily_budget`, `retryAfter: 51839` s | **OpenAlex was not available in this run.** Compensated with Crossref, DataCite, Semantic Scholar (through `citing`), and the environment's WebSearch tool. Not treated as "no overlap". |
| Semantic Scholar (`citing` fallback and direct curl) | Intermittent 429. Successful: citing 2601.20299, 2212.00271, 2510.21335; S2 metadata for XCS. Failed: citing 2306.04305 (x2), 2101.01816 (x3), 2510.08529 (x1) | Forward-citation checks of ELF (2101.01816), self-resolving markets (2306.04305) and CoMAS (2510.08529) are **incomplete**; replaced by arXiv newest-first searches on their key claims and WebSearch. |
| MIT Press DOI page for XCS (Wilson 1995) | HTTP 403; S2 abstract elided by publisher | XCS described from Crossref metadata + a secondary WebSearch summary only (not read in the primary source). |
| DataCite | Worked but returned mostly irrelevant Zenodo/OSF records | Logged; no conclusion drawn from absence of hits. |

## 1. Domain selection (InsightPro, before the deep dive)

- `insightpro.py stats` → 856 domains, 53,301 insights, 51,858 problems, 256,227 papers.
- `insightpro.py domains "<decentralized LLM agent swarm ... sealed-bid auctions; bids are revenue shares for bucket-brigade credit ...; use peer prediction, proper scoring rules and prediction markets as training signals for bids instead of counterfactual rollouts, in mixed-motive settings without verifiable rewards>"` (raw/ip_domains_q1.txt) → top: learning-auctions-pricing (1.000), rlvr-reasoning (0.770), cooperation-norms (0.650), preference-reward-alignment (0.649), coop-marl (0.644), agentic-rl (0.619).
- `insightpro.py domains "peer prediction and proper scoring rules for eliciting truthful reports and reviews without ground truth; prediction markets and information aggregation"` (raw/ip_domains_q2.txt) → top: stackelberg-commitment-design (1.005; "truthful information elicitation and crowdsourcing incentives"), misinformation-detection, computational-argument-nlp, ml-metascience-reproducibility.
- `insightpro.py names` for mechanism / elicitation / crowdsourc / multi-agent / llm-agent / forecast (raw/ip_names.txt) → multi-agent-coordination ("LLM multi-agent collaboration and failure attribution"), crowd-truth-inference-allocation, event-forecasting, etc.

**Choice.** Main domain = **learning-auctions-pricing** (rank 1 by meaning; it contains the problem that matches the
crux of MPT bid learning: bids decide who gets feedback, learning-auctions-pricing-P0127). Cross-domain sources:
**multi-agent-coordination** (LLM multi-agent RL credit, P0146; CoMAS etc.), **stackelberg-commitment-design**
(proper scoring, forecasting competitions, peer prediction, prediction markets), plus single insights from
human-ai-decision-reliance, conformal-prediction and adversarial-online-learning. Reason: the user's question is a
mechanism-design question about *bids* in a learning market; the obstacle (winner-only feedback) is an auction-learning
problem, the remedies come from information elicitation, and the application is LLM multi-agent post-training.

## 2. Opening survey (web search 1 of 3)

| # | Source | Sort | Query | Result (raw file) |
|---|---|---|---|---|
| OS1 | arXiv API | newest | `"peer prediction" language models` | **429 failure** (raw/os1_arxiv_peerpred_date.txt) |
| OS2 | OpenAlex | relevance | `peer prediction information elicitation without verification large language models` | **429 failure** |
| OS2b | Crossref | relevance | `peer prediction large language models information elicitation` | 12 hits, mostly noise; relevant: "Incentivizing Truthful Language Models via Peer Elicitation Games" (NeurIPS 2025) (raw/os2_crossref_peerpred.json) |
| OS3 | Semantic Scholar (curl) | relevance | `peer prediction multi-agent LLM reward` | **429 failure** |
| OS4 | DataCite | relevance | `peer prediction language model agents` | 261 total, top 12 irrelevant (raw/os4_datacite_peerpred.json) |
| OS5 | arXiv web search | **newest** | abstract: `"peer prediction"` | 25 shown. Relevant: 2612.14735 Governing AI Agent Swarms via Cost-Aware Multi-Task Peer Prediction (9 Dec 2026); 2611.08366 Ordinal Agreement; 2608.25267 BTS-based RL against sycophancy; 2608.16838 Sample Complexity of Peer Prediction; 2604.13356 Peer-Predictive Self-Training; 2601.20299 Truthfulness Despite Weak Supervision (raw/os5_arxivweb_peerpred_date.html) |
| OS6 | arXiv web search | **newest** | abstract: `"prediction market" "language model" agents` | 18 total. Relevant: 2612.26870 ReValue (16 Dec 2026, training-free betting aggregation); 2604.20050 Information Aggregation with AI Agents; 2407.07845 Natural Language Mechanisms via Self-Resolution (raw/os6_...) |
| OS7 | arXiv web search | newest | abstract: `"multi-agent" "peer evaluation" reinforcement learning language` | 1: 2603.21563 CCPO/SEPO |
| OS8/9 | arXiv web search | newest | `auction "LLM agents" bids`; `"peer review" OR "mutual evaluation" ... multi-agent LLM reinforcement` | **429 failure** |
| OS10 | WebSearch tool | engine | `arXiv 2026 peer prediction reward LLM multi-agent without verifiable rewards` | 2612.14735, 2601.20299, Co-RL 2608.17253, 2610.17893 |
| OS11 | WebSearch tool | engine | `arXiv prediction market LLM agents proper scoring rule reinforcement learning training signal 2026` | AlphaBet 2610.22684, FutureWorld 2604.26733, 2606.26583 monoculture, forecasting survey 2608.23058 |
| OS12 (survey) | WebSearch tool | engine | `survey 2026 multi-agent reinforcement learning LLM credit assignment post-training` | **Surveys**: 2605.02801 (RL for LLM-MAS through orchestration traces), 2604.09459 (credit assignment in RL for LLMs, 47 methods); methods COSAC 2604.17693, CCPO 2603.21563, TWICE 2610.31544, 2612.09361 |
| OS13 | WebSearch tool | engine | `LLM agents auction bidding self-organization market mechanism arXiv 2026 "Economy of Minds" OR "strategy auctions"` | 2610.22201 Decentralized LLM Workflows via Sequential Auctions (Google DeepMind, 15 Oct 2026); 2608.23867 AgentLance (Markets, Not Planners); MPT 2610.22322 |

Abstracts read through `web_search.py fetch` in this phase: 2612.26870, 2612.14735, 2601.20299, 2604.13356,
2610.22201, 2608.23867, 2407.07845.

**Frontier summary.** (i) Strongest recent methods: peer-prediction rewards for single-model truthfulness
(2601.20299, ICLR 2026), BTS-as-GRPO-reward (2608.25267); market/auction orchestration of LLM agents (MPT; Gemp et al.
2610.22201 with trainable bidding networks over frozen LLMs; AgentLance VCG + reputation; Economy of Minds with frozen
weights); proper-scoring RL for single-agent forecasting (AlphaBet). (ii) Open problems under discussion: LLM crowds
are monocultural (ρ = 0.70, 2606.26583), so peer/market aggregation loses independence; peer prediction showed no
clear advantage over raw agreement for LLM swarm payments (2612.14735); multi-agent credit assignment is an active
front with many rollout-based estimators. (iii) Claimed solved: training-free answer aggregation by betting markets
(ReValue); peer-prediction rewards for truthfulness of a single model. None of the surveyed work trains *participation
bids* of an auction-orchestrated LLM swarm from forecasts or reviews.

## 3. InsightPro exploration (API queries and reading depth)

| Query | Result / entries read |
|---|---|
| `domain multi-agent-coordination` (raw/ip_domain_mac.txt) | top insights/problems; P0146, P0101, P0027, P0001 |
| `semantic "credit assignment for training multiple LLM agents needs counterfactual rollouts..." --kind problem` in multi-agent-coordination, coop-marl, agentic-rl (raw/ip_sem_problems_credit.txt) | multi-agent-coordination-P0146 (15 papers), P0037, P0061; agentic-rl-P0040, P0051 |
| `entry multi-agent-coordination-P0146` + `papers` of all 15 supporting papers (raw/ip_entry_mac_P0146.txt, raw/ip_papers_P0146.txt) | full entry with 5 member evidences; paper cards for HieraMAS 99961, CoLLM 100445, TeamTR 103147, COPPER 180940, SiriuS 190338, Dr. MAS 201673, 202753, Graph-GRPO 240615, CoMAS 254575, AgentFlow 255178, Dr. MAMR 255522, Stronger-MAS 258573, 427558, SAT 458509, 458897 (structured cards only) |
| `semantic "peer prediction mechanisms elicit truthful reports..." --domain stackelberg-commitment-design` (raw/ip_sem_scd_peerpred.txt) | P0106 (24 papers), P0135, I0229, I0072 (26 papers), P0102, P0039, P0100, I0043, P0144, I0238 |
| `entry stackelberg-commitment-design-I0043`, `entry ...-P0039` (raw/ip_entry_scd_I0043_P0039.txt) | full entries, 5 member evidences each |
| `papers 356763 413385 420501 408221 415268 186694` (raw/ip_papers_P0039.txt) | cards: imprecise forecasts, arbitrage-free contract functions, collusion arbitrage, **Proper Proxy Scoring Rules (408221)**, **Incentive-Compatible Forecasting Competitions / ELF (415268)**, **Conditional Forecasts and Proper Scoring Rules for Performative Predictions (186694)** |
| `semantic "decision markets: conditional forecasts ..."`; `search "decision market"` (raw/ip_sem_decision_markets.txt) | library has no decision-market entry; nearest: human-ai-decision-reliance-I0227 (random exploration + importance weighting), learning-auctions-pricing-I0397 |
| `semantic "language models trained ... peer prediction ..."`; `search "peer prediction"` (raw/ip_sem_llm_peerpred.txt) | adversarial-online-learning-I0117, cooperation-norms-I0003/P0004, stackelberg-commitment-design-P0087/I0063 |
| `paper 2601.20299` → 255562 (raw/ip_paper_255562.txt) | card read (domain weak-to-strong) |
| `paper` by arXiv id 2610.22322, 2610.22201, 2608.23867 | **not in library (404)**; 2510.21335 → 186694; 2101.01816 → 415268 |
| `semantic "agents bid in auctions for the right to act ..."` (raw/ip_sem_market_agents.txt) | learning-auctions-pricing-I0403, I0376, I0414, I0065; cooperation-norms-I0105 |
| `semantic "agent predicts its own probability of eventual task success ..." --domain agentic-rl`; `semantic "counterfactual baseline ..." --domain coop-marl` (raw/ip_sem_agentic_valuepred.txt, raw/ip_sem_coopmarl_cf.txt) | agentic-rl-I0088, I0084, P0040; coop-marl-I0182 |
| `entry human-ai-decision-reliance-I0227`, `entry adversarial-online-learning-I0117`, `entry stackelberg-commitment-design-I0229` (raw/ip_entries_borrow.txt) | full entries |
| `papers 408177 451815 205331 214490 254575` (raw/ip_papers_borrow.txt) | cards: Crowdsourced Outcome Determination in Prediction Markets, Timely Information from Prediction Markets, Strategic Decision Support for AI Agents, Online Learning Using Only Peer Prediction, CoMAS |
| `semantic "learning to bid with censored or winner-only feedback" --domain learning-auctions-pricing` (raw/ip_sem_lap_censored.txt) | **learning-auctions-pricing-P0127 (24 papers)**, P0101, I0131 (17 papers), P0250 |
| `entry learning-auctions-pricing-P0127`, `entry ...-I0131` (raw/ip_entry_lap_P0127.txt, raw/ip_entry_lap_I0131.txt) | full entries, 5 member evidences each |
| `semantic "each agent reports a calibrated forecast of the value of letting it act ..."` (raw/ip_sem_final_closest.txt) | stackelberg-commitment-design-I0043, I0089, **conformal-prediction-I0157** (IPW / doubly-robust calibration under adaptive logs), llm-uncertainty-calibration-I0028 |
| `entry conformal-prediction-I0157` (raw/ip_entry_cp_I0157.txt) | full entry (paper 204743) |

Reading depth: InsightPro entries and paper cards only (structured summaries). Full texts of library papers were not
read unless listed in §4/§5 under web reading.

Candidate problems considered: learning-auctions-pricing-P0127 (chosen core), multi-agent-coordination-P0146 (chosen
secondary), stackelberg-commitment-design-P0039 (obstacle when forecasts decide selection), stackelberg-commitment-design-P0106
(obstacle in the unverifiable mode), agentic-rl-P0040 (too generic, rejected), multi-agent-coordination-P0101 (orchestration
structure search; MPT already addresses it through bidding, rejected as core).

## 4. Web cross-check after InsightPro (web search 2 of 3)

### 4.1 Item-by-item checks

| Library item | Web queries (source, sort) | What the web shows (date) | Agree? | Change made |
|---|---|---|---|---|
| **learning-auctions-pricing-P0127** (bids decide feedback visibility) | arXiv web newest `"censored feedback" OR "one-sided feedback" auction bidding` (raw/cx_arxiv_censored_bidding_date) — broad, only routing-auction paper 2612.08681 relevant; WebSearch OS13; fetch 2610.22201 HTML 0–14k | Gemp et al. 2610.22201 (15 Oct 2026) learn bids from realised profits with PPO/Thompson sampling, frozen LLMs; MPT (Oct 2026) instead buys counterfactual branches and lists restore dependence as limitation D(2); RoboAware 2610.11480 (Oct 2026) also uses state-locked counterfactual branching. | Yes: still open for trainable LLM swarms without restore | Framed MPT's branches as a simulator-based answer to winner-only feedback; looked for audit/exploration/forecast alternatives. |
| **multi-agent-coordination-P0146** | WebSearch survey OS12; abstracts COSAC 2604.17693, CCPO 2603.21563, TWICE 2610.31544, CoMO 2612.10834, C3 2603.06859, Marginal-Contribution PG 2604.22785 | Action-level credit is advancing fast with rollout-free or cheaper estimators (COSAC fictitious continuations; CoMO reuses GRPO rollouts; TWICE couples noise). **C3 reports a learned critic reaches only 0.29 rank correlation vs 0.69 for 4 counterfactual continuations.** None treats participation/bid learning in an auction. | Partly (problem active, partly addressed for action credit) | Narrowed the claim to *bid* learning; keep MPT's action credit unchanged; added adaptive audits because C3 shows learned predictions can be much worse than executed counterfactuals. |
| **stackelberg-commitment-design-I0043** (proper scoring; ELF randomized selection; proxy scoring) | citing 2101.01816 (S2/OpenAlex) **failed x3 (429)**; arXiv newest `"forecasting competition" incentive truthful` (raw/cx_arxiv_forecasting_competition_date) → 2409.19477 (hedging in traditional competitions); arXiv newest `"proper scoring" "multi-agent" language` → **APSM 2610.33728 (24 Oct 2026)**; fetch APSM HTML 0–18k and 35.7k–42.7k | APSM: LLM agents inflate confidence when it decides Top-K allocation; compensation + IPW sparse audits + Clarke pivot + strict score restore truthfulness; transfer variance 15.4x/30.1x at ε = 0.1; limits: fixed content, myopic agents, no strategic generation, no collusion. | Yes, and extended to LLMs | Decided to *decouple* forecasts from allocation (removes the manipulation channel rather than compensating it); kept IPW audits; flagged variance. |
| **human-ai-decision-reliance-I0227** (random exploration + importance weighting for counterfactual feedback) | fetch abstract 2606.12587; WebSearch FS11 summary of 2510.21335 | SOS (Jun 2026) confirms; 2510.21335: IPW-weighted score is performatively proper only under full support. | Yes, with positivity condition | Require ρ > 0 (audits) or ε > 0 (exploration) for every agent; IPW-weighted isotonic recalibration. |
| **conformal-prediction-I0157** (IPW/DR calibration under adaptive logs) | covered by the same web reading (2510.21335, APSM eq. 7) | consistent | Yes | Use IPW (and optional DR) recalibration maps ĉ_i. |
| **stackelberg-commitment-design-I0072 / P0106** (peer prediction without ground truth) | arXiv newest `"peer prediction"` (OS5), `"peer prediction" reinforcement` (FS5); abstracts 2612.14735, 2608.25267, 2608.16838, 2606.26583, 2611.08366; S2 citing 2601.20299 → 2610.11177, 2610.01514 | Qualified: PP rewards work for single-model truthfulness (2601.20299; BTS 2608.25267), but in LLM swarms PP gave no clear accuracy advantage over raw agreement and agents merged distinct answers (2612.14735, Dec 2026); DPO monoculture ρ = 0.70 (2606.26583); DMI needs ≥4–5 samples for unbiased estimation (2608.16838). | Partly | Peer prediction demoted to a *fallback settlement layer* (unverifiable mode) with recusal, median of K reviewers and ground-truth spot checks; main claims tested in verifiable mode. |
| **stackelberg-commitment-design-I0229** (prediction-market manipulation, conflicted arbiters; 408177) | arXiv newest `"self-resolving"`; fetch 2306.04305 HTML 0–13k; WebSearch self-resolving follow-ups; citing 2306.04305 **failed (429)** | Self-resolving markets (EC'25 version) pay cross-entropy vs a final reference agent with random stopping; truthful PBE but uninformative equilibria exist; no LLM application found. | Yes | Reviewer = recused, randomly drawn, better-informed (sees full transcript) reference; spot checks to break uninformative equilibria. |
| **adversarial-online-learning-I0117** (calibrated peer predictions as surrogate losses) | same as above | consistent; condition "peer calibration" rarely checkable | Yes (weak) | Used only as justification for proxy settlement. |
| Neighbour **255562** (2601.20299) | S2 citing (2 later papers: 2610.11177 mechanism/information design in AI-agent environments; 2610.01514 audit rules for faithful explanations) | No overturn; scope = single-answer truthfulness | — | Cited as neighbour; not our contribution. |
| Neighbour **254575** CoMAS | citing **failed (429)**; WebSearch OS10 (Co-RL 2608.17253 peer majority-vote reward); SEPO in 2603.21563 (verifier-anchored self/peer evaluations) | peer critiques as rewards are established | — | We do not claim peer-review rewards as new. |
| Neighbour **186694** (performative conditional forecasts) | S2 citing → 2602.04402 Performative Learning Theory | consistent | Yes | Forecasts conditioned on actor identity; forecasts never shown to others in-episode. |

### 4.2 Direction searches and extra query groups (≥3 groups, ≥2 sources)

| # | Source | Sort | Query | Relevant finds |
|---|---|---|---|---|
| CX1 | arXiv web | newest | abstract `"decision market"` | **2212.00271 Decision Market Based Learning for Multi-agent Contextual Bandit Problems (2022)**; **2303.10857 Proxy Forecasting to Avoid Stochastic Decision Rules (2023)**; **1106.2489 Boutilier, scoring rules for self-interested experts** |
| CX2 | arXiv web | newest | `"decision scoring rule" OR "decision scoring rules"` | 2212.00271, 2603.28705 |
| CX3 | arXiv web | newest | `"self-resolving"` | 2306.04305; 2601.14047 |
| CX4 | arXiv web | newest | `"bucket brigade"` | no LLM follow-up of MPT (quantum RAM noise) |
| CX5 | arXiv web | newest | `"proper scoring" "multi-agent" language` | **APSM 2610.33728** |
| CX6 | arXiv web | newest / all fields | `"market-based post-training"`; `"market-based post-training" OR "self-orchestration" agent swarm` | only MPT itself; 2612.10834 CoMO; 2612.14735 |
| CX7 | arXiv web | relevance | Chang et al. title words → 0; fetched abstract 2007.02382 directly | Chang et al. 2020 Vickrey society |
| CX8 | arXiv web | relevance | `"economy of minds"` | 2606.02859 (abstract read) |
| CX9 | arXiv web | newest | `"conditional forecasts" language model` | nothing relevant |
| CX10 | arXiv web | newest | `bid forecast calibrated agents auction "language model" credit` → 0; `"counterfactual rollouts" multi-agent bidding OR auction` → 6, none relevant | — |
| CX11 | arXiv web | newest | `agents rate each other rewards multi-agent LLM reinforcement learning collusion` → 2611.34215 PROVE; `"who should act" OR "speaker selection" ...` → broad, nothing on learned participation bids | — |
| CX12 | WebSearch | engine | `LLM agents report probability of success to win turn allocation, trained with proper scoring rule, multi-agent RL 2026` | APSM; GARL 2606.05002 (win probabilities as inputs, not trained reports) |
| CX13 | WebSearch | engine | `"decision market" OR "decision markets" multi-agent reinforcement learning agents learn conditional predictions randomized decision rule` | Wang & Pfeiffer line (2212.00271, 2303.10857, Massey thesis); all bandit-style, single-step |
| CX14 | Crossref | relevance | `decision markets multi-agent learning scoring rules conditional forecasts`; `prediction market credit assignment reinforcement learning agents` | 186694's NeurIPS DOI; nothing on market-based credit for LLM swarms |
| CX15 | S2 citing | newest | 2212.00271 → only 2303.10857 | decision-market learning line has no LLM follow-up |
| CX16 | arXiv abstracts read | — | 2604.17693, 2603.21563, 2610.31544, 2606.12587, 2612.10834, 2610.11480, 2611.08366, 2106.03007 | see 4.1 |

Full-text ranges read with `web_search.py fetch` in this phase: APSM 2610.33728 (chars 0–18,000 and 35,731–42,731:
method, sparse-audit equations, sparse-audit trade-off, related work, limitations); 2610.22201 (0–14,000: abstract,
introduction, §2.1–2.2); 2212.00271 (0–12,000: abstract, introduction, related work §2.1–2.3 start); 2306.04305
(0–13,000: abstract, introduction, contributions, related work start).

**Decision after 4.** Continue but narrow: the novelty cannot be "IPW-proper scoring of LLM agents' confidence"
(APSM, Oct 2026) nor "decision markets for multi-agent learning" (Wang & Pfeiffer 2022) nor "bids as Q-values"
(Chang et al. 2020; Gemp et al. 2026). The remaining gap is the *training-time* use of settled conditional forecasts as
amortized counterfactuals for **participation-bid learning in a sequential, revenue-share LLM market (MPT)**, with
forecasts decoupled from allocation, adaptive audits where forecasts are uncertain, and a review-settled mode for
unverifiable tasks. C3's critic result (0.29 vs 0.69) is recorded as the main empirical risk.

## 5. Final search before finalizing (web search 3 of 3)

Core contribution searched for: *conditional "if I act" value forecasts attached to sealed bids, settled by
inverse-propensity-weighted strictly proper scores against factual outcomes, sparse counterfactual audits / exploration,
or recused peer reviews, and used to label participation-bid preferences in place of per-turn counterfactual rollouts.*

| # | Source | Sort | Query (construction searched) | Candidates found → judgement |
|---|---|---|---|---|
| FS1 | arXiv web | newest | `"inverse propensity" "scoring rule"` | 0 hits |
| FS1b | arXiv web | newest | `audits truthful elicitation "proper scoring" agents allocation` | only APSM 2610.33728 → closest outside work; inference-time elicitation, not bid training |
| FS2 | arXiv web | newest | `agents bid "value estimates" auction "reinforcement learning" society` | 0 hits |
| FS2b | arXiv web | newest | `society of agents auction bids "credit assignment" reinforcement` | 0 hits |
| FS3 | arXiv web | newest | `auction "credit assignment" "reinforcement learning" agents` | 1809.03152 (ad impression allocation MARL) → not relevant |
| FS4 | arXiv web | newest | `counterfactual value model replaces rollouts "multi-agent" language model credit` → 0; `"counterfactual branching" value` | RoboAware 2610.11480 (state-locked counterfactual branching to learn a responsibility coordinator) → uses restores, confirms the gap |
| FS5 | arXiv web | newest | `"peer prediction" reinforcement` | 2611.08366, 2106.03007 Truthful Self-Play (PP as imaginary reward in MARL communication) → neighbouring, not bids |
| FS6 (neighbour field: learning classifier systems) | Crossref | relevance | `classifier fitness based on accuracy XCS prediction bucket brigade` | **XCS, Wilson 1995** (each classifier keeps a payoff prediction, fitness = prediction accuracy); "Counter Example for Q-Bucket-Brigade Under Prediction Problem" (2007) → old analogue of "accuracy-scored predictions instead of strength", non-strategic, no IPW, no LLMs |
| FS7 (neighbour field: decision analysis / economics) | Crossref | relevance | `eliciting forecasts self-interested experts scoring rules decision makers compensation` | Boutilier 2012 (compensation rules) → theory for experts with a stake in the decision |
| FS8 | OpenAlex | relevance | `decision markets conditional forecasts stochastic decision rule learning agents` | **failed: 429, daily budget exhausted (retryAfter 51,839 s)** — not available; compensated with FS6, FS7, FS9–FS12 |
| FS9 | DataCite | relevance | `decision market reinforcement learning` | nothing relevant |
| FS10 | DataCite | relevance | `proper scoring rule language model agents allocation` | nothing relevant |
| FS11 | WebSearch | engine | `agents self-report conditional value forecasts settled by inverse propensity weighted proper scoring to replace counterfactual rollouts in multi-agent LLM training` | APSM; 2604.22785 (winner-take-all reward biased; IPW under routing); 2510.21335; C3 2603.06859; **2610.18614 (outcome-grounded calibration of an agent's step confidence with proper scores; AUROC 0.68–0.85, ECE 0.42→<0.12, within-task discrimination hard)**; 2605.24756 Trajectory Proper Score → no item combines all three pieces |
| FS12 (neighbour field: economics of mind) | WebSearch | engine | `Hayek machine artificial economy agents bids predictions accuracy credit assignment learning classifier systems economics of mind proper scoring` | Baum & Durdanovic 2000; Kwee et al. 2001; 2503.05828 survey (mentions BRIA, Logical Induction); Economy of Minds → none trains bids from scored forecasts |
| FS13 | WebSearch | engine | XCS description query | secondary summary of Wilson 1995 confirmed |

Abstracts read in this phase: 2610.11480, 2611.08366, 2106.03007, 2604.22785, 2610.18614, 2503.05828, 2605.24756,
2603.06859.

**Library vs outside, side by side.** Closest inside InsightPro: 415268 ELF (randomized selection keeps forecasters
truthful), 186694 (IPW / conditioning restores properness under performativity), 255562 (peer-prediction rewards for
LLM training), 254575 CoMAS (peer critiques as rewards). Closest outside: **APSM 2610.33728** (IPW sparse-audit proper
scoring for LLM agents whose confidence decides allocation), **Wang & Pfeiffer 2212.00271** (decision markets as a
multi-agent learning mechanism, bandits), **Chang et al. 2007.02382 / Gemp et al. 2610.22201** (bids as Q-value
estimates in sequential auctions), **MPT 2610.22322** (the base method), **2610.18614** (training verbalized
outcome-probability with proper scores). They point to the same family of ideas, and the work outside the library is
closer than anything inside it (none of the outside works is in InsightPro).

**Verdict.** No found work trains participation bids of an auction-orchestrated LLM swarm from settled conditional
forecasts or reviews; the closest pieces exist separately. Novelty is that of a new combination with a specific
operational claim (rollout budget per contested turn from 1 to ρ, restore-free and verifier-free modes), not a new
elicitation theorem. Risks not ruled out: forecasts too weak to rank agents within a state (C3, 2610.18614);
IPW variance (APSM); monoculture of reviewers (2606.26583, 2612.14735); OpenAlex unavailable and several citation
lookups failed, so later work citing ELF, self-resolving markets or CoMAS may have been missed.

## 6. Candidates explored and decisions

| Candidate | Status | Reason |
|---|---|---|
| C1 "Bets, not branches": settled conditional forecasts + adaptive audits label bid preferences; review settlement for unverifiable tasks | **Chosen (Top1)** | Directly removes MPT limitations D(1)/D(2); grounded in P0127 + decision-market/IPW insights; closest work (APSM, decision-market learning) differs in training, sequential setting and use. |
| C2 Peer-predicted agent reviews as action/bid rewards (CoMAS + peer prediction) | Folded in as the unverifiable settlement layer only | CoMAS, SEPO, Co-RL, BTS-RL already use peer signals as rewards; 2612.14735 finds no clear PP advantage for LLM swarms; monoculture. |
| C3 Forecast-as-bid (allocate by forecast, Vickrey/ELF style) | Rejected as main; kept as ablation | Chang et al./Gemp et al. already make bids value estimates; APSM shows inflation under forecast-driven allocation; would discard MPT's revenue-share economy. |
| C4 Self-resolving bucket brigade (random stopping, final agent as reference replaces terminal reward) | Folded into C1's review layer | Theory already exists (Srinivasan et al.); uninformative equilibria; not enough alone for a paper. |

## 7. Risks not ruled out by search
- Forecast quality at 2–8B scale for *within-state comparisons between agents* (C3 critic 0.29; 2610.18614 within-task discrimination hard).
- Variance of IPW settlement at low audit rates (APSM 15–30x at ε = 0.1).
- Reviewer collusion / uninformative equilibria among same-base-model agents.
- Compute share of MPT's counterfactual phase is not reported in the paper; the efficiency gain may be smaller than hoped.
- Possible unseen follow-ups (OpenAlex unavailable; ELF, self-resolving, CoMAS citations not retrieved).
