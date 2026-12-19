# SEARCH_LOG: InsightPro ideate run 2026-12-18-bundling

Run folder: `/home/desynchronize_agent/insightpro_runs/2026-12-18-bundling`
Date: 2026-12-18. Protocol: InsightPro single-agent research prompt (web-search draft v3), single agent, no sub-agents.
Research question: crossing marketing strategy (focus: **bundling / package deals / combinatorial auctions**) with the bidding mechanism of MPT (arXiv 2610.22322), in a semi-decentralised, mixed-motive setting.

Raw outputs: `raw/*.json` (web_search.py, Crossref, OpenReview), `raw/html/*.html` (arXiv HTML search pages), `raw/queue_*.log` (query queues with timestamps and retry records), `ip/*.txt|json` (InsightPro API outputs), `reading_receipts.jsonl` + `reading_cache/` (bounded reads by `web_search.py fetch`), helper scripts in `scripts/`.

Background material read locally before any search (allowed read-only inputs, not web sources): MPT paper text `/scratch/arxiv_2610.22322/paper.txt` (sections 1-5, App. A, B.1, C, D read in full) and code `src/economy_engine/auction.py`, `src/economy_engine/engine.py` (read in full), `counterfactual_driver.py` (first ~220 lines), `chain_base.py` (grep for rent/levels/seg_scale), `counterfactual_collector.py` (grep: `cf_p` default 4). Facts used later: bid levels {0,0.2,0.4,0.6,0.8}, level 0 = pass, all-pass turns reopened at 0.2 (synthetic, excluded from contested pairs), rent 0.05 charged only to winners, `seg_scale` multiplies each reward by the number of turns since the previous reward event, counterfactual branches run p=4 turns; a code comment in `engine.py` records that when both winners and losers paid rent "grabbing a useless turn beat standing aside by +0.005 and ten iterations of REINFORCE duly bid it up" (an observed turn-grabbing incentive that the rent rule was changed to suppress). Case studies (App. C) show top-level ties (e.g. deep-research decision 2: Searcher 0.8 vs Opener 0.8) broken uniformly at random.

## 0. Tool and source status (honest record)

| Source | Status during this run | What I did |
|---|---|---|
| arXiv export API (`web_search.py --source arxiv`) | 04:34 two queries returned "0 papers" (`abs:"combinatorial auction" AND abs:"language model"`; `combinatorial auction LLM agents`); from 04:35 every call returned HTTP 429 | Switched to the public arXiv HTML search `https://arxiv.org/search/?query=...&searchtype=abstract&order=-announced_date_first` (script `scripts/axh.sh`, results parsed from saved HTML in `raw/html/`). The two "0" results are not treated as evidence of absence. One transient HTML 429 at 04:40-04:42 was retried with backoff (`raw/queue_q_opening.log`). |
| OpenAlex (`--source openalex`, and `citing`) | HTTP 429 on every attempt (04:36-04:52). Response headers at 04:51:55: `retry-after: 52685`, `x-ratelimit-remaining: 0`, `x-ratelimit-remaining-usd: 0` (daily credit exhausted for this IP, shared with other concurrent runs) | **OpenAlex was unavailable for the whole run.** Queued OpenAlex queries (os2, os9, os10, fs_oa1) are recorded as failed in `raw/queue_q_open_oa.log` / `raw/queue_q_final_ax.log`. Substituted with Crossref, OpenReview API and arXiv HTML search. |
| Semantic Scholar Graph API (curl) | HTTP 429 at 04:36, 04:52, 05:00 | Not used. Consequently `web_search.py citing` (OpenAlex then S2) failed for EoM 2606.02859 (`raw/cc10_citing_eom.json`). Forward-citation checks were replaced by newest-first arXiv searches of the key claims and OpenReview searches, as the protocol allows. **No true citation-graph lookup could be done in this run.** |
| DBLP search API | returned a bot-check HTML page | Not used. |
| OpenReview API v2 `notes/search` | worked | Used for venue papers, ICLR 2027 submissions, workshop papers (`scripts/orv.sh`). |
| Crossref | worked | Used for economics/LCS/robotics literature. |
| DataCite | worked, irrelevant hits | One query only. |
| `web_search.py fetch` on arxiv.org/abs and arxiv.org/html | worked | All reads are in `reading_receipts.jsonl` with hashes and char ranges. `pdftotext` is not installed, so PDFs were not read; HTML versions were used. |

## 1. Opening survey (web search 1 of 3, before calling InsightPro)

All rows: source, sort, query, relevant results (date | id | title), what I took from them.

| # | Source / sort | Query | Result count and relevant hits |
|---|---|---|---|
| OS-1a | arXiv API, date | `abs:"combinatorial auction" AND abs:"language model"` | "0 papers" (unreliable: API started 429 one minute later) |
| OS-1b | arXiv API, date | `combinatorial auction LLM agents` | "0 papers" (same caveat) |
| OS-1 | arXiv HTML, newest first | `auction LLM agents` | 51. Relevant: 2607.09600 Agora (confidence-calibrated auction over reasoning steps); 2606.02859 Economy of Minds (EoM); 2610.19316 STAR truthful topology-aware routing in graph workflows (couples routing of dependent tasks for context reuse); 2609.40070 Inference Auctions; 2612.08633 Talk Is Not Coordination (LLM collusion detectors vs causal control); 2611.07667 empirical information design for LLM economies; 2610.41044 auction-consensus LLM teams; 2605.14537 / 2604.23897 LLM bidding benchmarks |
| OS-2 | arXiv HTML, newest first | `"credit assignment" multi-agent LLM reinforcement learning` | 76. Relevant: 2605.14483 COLLATOR/LEMON (counterfactual credit for orchestration specs); 2605.26646 UnityMAS-O; 2612.28717 early-turn credit failure; many single-agent turn-level credit methods (TCPO, SHARPO, TRCA) |
| OS-3 | Crossref, relevance | `combinatorial auction multi-agent reinforcement learning` | 10.1145/3670865.3673644 Understanding ICA designs via MARL (2024); auction-based MARL for scheduling/energy (DARO, P2P trading) |
| OS-3b | arXiv HTML, newest first | `"combinatorial auction" reinforcement learning` | 4: 2610.30667 FastCombo (DRL price policies for ICAs, Oct 2026); 2407.08022 DRL for sequential CAs; 2402.19420; 2509.10983 |
| OS-4 | Semantic Scholar | `combinatorial auction language model agents` | HTTP 429, no result |
| OS-5 | DataCite | `package bidding multi-agent task allocation` | 1 irrelevant record |
| OS-6 | arXiv HTML, newest first (survey) | `survey LLM multi-agent systems orchestration` | 15 surveys: 2612.17804 deployment-pattern taxonomy; 2601.01743 AI agent systems; 2508.01186 agent workflow survey; 2506.04565 compound AI systems survey |
| OS-7 | arXiv HTML, newest first | `bundle bidding agents learning` | 2: 2605.21932 CBBA (consensus-based *bundle* algorithm) with RL-learned bidding for multi-robot task allocation; 2611.00165 bid-and-bundle posterior sampling for online retail |
| OS-8 | arXiv HTML, newest first | `"bucket brigade" credit assignment` | 0 |
| OS-11 | Crossref (survey) | `survey large language model based multi-agent systems collaboration` | generic; nothing on markets |
| OS-12 | Crossref | `sequential single-item auctions bundles multi-robot task allocation` | SSI auction literature 2006-2013 (Koenig et al. line: "Improving Sequential Single-Item Auctions", sequential single-cluster auctions) |
| OS-13 | arXiv HTML, newest first (survey) | `survey multi-agent reinforcement learning large language models` | 32: 2602.11583 Five Ws of multi-agent communication (MARL to LLMs); 2601.12538 agentic reasoning survey incl. collective agents; 2503.13415 multi-agent cooperative decision-making survey; 2504.14520 meta-thinking via MARL survey |
| OS-14 | arXiv HTML, newest first (survey) | `survey agent economy mechanism design AI agents` | 0 |
| OS-15 | arXiv HTML, newest first | `self-orchestration agent swarms bidding` | only MPT 2610.22322 (no follow-up found) |
| OS-16 | arXiv HTML, newest first | `"economy of minds"` | 0 (phrase is in the title, abstract search) |
| OS-OA | OpenAlex | `combinatorial auction multi-agent reinforcement learning`; `survey large language model agents mechanism design economics`; `bucket brigade Hayek machine economy of agents credit assignment` | all HTTP 429 (see section 0) |

Sources covered: arXiv (HTML search; 11 newest-first groups), Crossref (3), DataCite (1); OpenAlex and S2 failed. Survey groups: OS-6, OS-11, OS-13, OS-14.

Opening-survey notes:
- Strongest recent methods in this niche: MPT (learned single-turn bids, revenue-share bucket brigade, counterfactual Bradley-Terry bid training; Oct 2026); EoM (fixed bids, wealth/bankruptcy evolution, frozen weights; Jun/Oct 2026); SALE strategy auctions (plan-level bids routing whole tasks; ICML 2026); Agora (auction over reasoning steps with calibrated confidence); STAR (strategy-proof routing that couples dependent tasks in graph workflows); counterfactual credit methods for LLM teams (LEMON/COLLATOR, RoleFlow SECPO, C3, COSAC; 2026).
- Open problems under discussion: credit for sequential LLM teams, stopping decisions (2605.02801 says no RL method for the stop decision in its pool), collusion/cartels among LLM agents (2612.08633), information disclosure in LLM economies (2611.07667).
- Claimed solved / advanced: learned per-turn self-orchestration beats fixed orchestration and GoA/AgentNet (MPT Table 2); counterfactual continuation credit can be exact when the trace is the state (C3, found later in step 4).
- Gap noticed: no work in the survey expressed bids over *multi-turn or multi-agent bundles* inside an LLM agent market; CBBA bundles (robotics) and SALE plans (whole-task routing) are the nearest.

## 2. InsightPro exploration (step 3)

Client: `insightpro.py` (bundled). All outputs saved in `ip/`.

Domain search:
- `domains "LLM agents bid in auctions for the right to act; bids determine credit assignment along the chain of actions; package bids on multi-step joint plans across agents; multi-agent reinforcement learning post-training with mixed motives and incentive alignment"` -> 1 learning-auctions-pricing (1.000), 2 multi-agent-coordination (0.825), 3 agentic-rl (0.804), 4 rlvr-reasoning, 5 cooperation-norms (0.734), 6 coop-marl (0.681), 7 latent-model-generalization, 8 llm-long-horizon-task-planning (`ip/domains_q1.txt`).
- `domains "combinatorial auctions and package bidding with complementarities, bundling, exposure problem, winner determination, VCG payments, incentive compatibility"` -> learning-auctions-pricing, game-equilibrium-computation, online-resource-allocation, combinatorial-search-solvers, item-relation-composition, stackelberg-commitment-design ... (`ip/domains_q2.txt`).
- `domains "credit assignment and counterfactual reasoning in cooperative MARL, difference rewards, coalition formation, temporally extended macro-actions"` -> coop-marl, rlvr-reasoning, hierarchical-goal-rl, agentic-rl, reward-shaping-credit ... (`ip/domains_q3.txt`).
- `names auction mechanism` -> learning-auctions-pricing only.

Domain details read: `domain multi-agent-coordination`, `domain coop-marl`, `domain learning-auctions-pricing` (top-8 insights and problems each).

**Choice of main domain: multi-agent-coordination** (LLM multi-agent collaboration). Reason: the object of study is a swarm of LLM agents post-trained by RL (MPT and its precursor EoM, paper 202368, are classified in this domain by the library); its problems P0037 (role hand-offs / joint actions) and P0146 (RL credit for LLM multi-agent training with sequential turn-taking) are exactly the bottlenecks bundling targets. Cross-domain sources: coop-marl (P0059 compatible joint behaviour; I0142 counterfactual/coalition rewards; I0257 + P0051 macro-actions and commitment vs switching), learning-auctions-pricing (I0042 ML-powered combinatorial auctions; P0312 sequential procurement with complementarities; I0414 runner-up-based payments; I0403 LLM agents' budgeted plan bids; I0242 buyer coalitions), cooperation-norms (P0090 compensation among self-interested LLM agents; I0112 contracts/compensation; P0108 credible commitments to joint plans; I0053 mediators with join/exit counterfactuals).

Semantic / lexical searches (all logged in `ip/`):
- `semantic "combinatorial auction with complementary items ... exposure problem ..." --domain learning-auctions-pricing` -> P0312 (sequential procurement with complementarities, paper 376967), I0154, P0032, P0344 ...
- `semantic "agents bid for the right to act; auction-based turn allocation and economic credit assignment among LLM agents"` -> learning-auctions-pricing I0376, I0403 (LLM multi-agent budgeted bids, paper 206142), I0414 (reverse second-price, paper 205969), cooperation-norms I0105 ...
- `semantic "decentralized RL where primitives bid in a Vickrey auction ..."` -> only auction-theory entries (P0328, I0388, ...); Chang et al. 2020 is **not** in the library (`paper 2007.02382` -> 404).
- `semantic "mixed-motive MARL with binding contracts ..."` -> cooperation-norms I0041, I0037, I0030 ...; `paper 2208.10469` -> 457073 (Formal Contracts, in library).
- `semantic "counterfactual difference rewards that charge each agent its externality ..."` -> multi-agent-coordination I0030, I0072; cooperation-norms P0090 (Shapley-Coop, paper 189137), I0044 (Shapley allocation for self-interested vehicles); multi-agent-coordination P0072.
- `semantic "an agent's action only pays off if a complementary action by another agent follows ..." --domain multi-agent-coordination|coop-marl --kind problem` -> MAC P0070, P0109, P0037, P0072; coop-marl P0059 (27 papers), P0024, P0178.
- `semantic "temporally extended macro-actions or options ..."` -> coop-marl P0054, P0051, I0257.
- `semantic "charging each winner the externality ... VCG"` -> learning-auctions-pricing I0093, I0414; fair-division entries.
- `search` (BM25): "combinatorial auction" -> learning-auctions-pricing I0042, P0046, P0208, I0394, I0088; "bundle"/"package"/"exposure problem" -> nothing relevant; "macro-action" -> coop-marl P0054 etc.; "Shapley-Coop" -> cooperation-norms P0090, I0112; "Vickrey society", "bucket brigade", "Hayek", "economic transactions" -> no hits.
- Paper lookups: `paper 2606.02859` -> 202368 EoM (in library, domain multi-agent-coordination); 2610.22322 (MPT), 2007.02382 (Chang et al.), 2607.09600 (Agora), 2610.19316 (STAR) -> not in library.

Entries read in full (`entry <id>`, files `ip/entry_*.txt`): multi-agent-coordination-P0037, -P0146, -P0072, -P0139; coop-marl-P0059, -I0142, -P0051, -I0257; cooperation-norms-P0090, -I0112, -P0108, -I0053; learning-auctions-pricing-I0403, -I0414, -P0312, -I0042, -P0046, -P0208, -I0394, -I0088, -I0242.
Paper records read (`papers ...`): 202368, 457073, 189137, 98545, 103118, 453113, 206142, 376967, 205969, 213884, 457027, 95272 (thesis/insight/works-when/fails-when fields only; a paper id in an entry is not a claim that I read the paper).

Problems selected: **multi-agent-coordination-P0037** (core: member capabilities do not become group performance because role hand-offs and joint actions are not coordinated), with **multi-agent-coordination-P0146** (credit in LLM multi-agent RL with sequential turn-taking), **coop-marl-P0059** (independent per-step choices cannot produce compatible joint behaviour; independent sampling lacks action correlation) and **cooperation-norms-P0090** (self-interested LLM agents: local rewards ignore collective externalities) as the cross-domain statements of the same obstacle.
Insights selected: learning-auctions-pricing-I0042 and -P0312 (expressiveness of package prices; complementarity/exposure), coop-marl-I0142 (counterfactual/coalition rewards), multi-agent-coordination-I0072 (replace/remove counterfactuals), coop-marl-I0257 + P0051 (macro-action boundaries; commit vs switch), cooperation-norms-I0112 (contracts need enforcement), learning-auctions-pricing-I0414 (pay relative to the runner-up / counterfactual alternative).

## 3. Web cross-check after InsightPro (web search 2 of 3)

### 3a. Item-by-item comparison (library vs web)

| Item | Library says | Web finding (source, date) | Agree? | Change made |
|---|---|---|---|---|
| Core problem multi-agent-coordination-P0037 (+ coop-marl-P0059) | strong local capabilities do not guarantee correct hand-offs/joint actions; independent per-step choices miscoordinate | MPT (arXiv 2610.22322, Oct 2026; read sections 2.1-2.3 via fetch) advances this with learned per-turn bids but bids are single-turn, ties at 0.8 are broken at random (App. C), and code shows a turn-grabbing incentive patched by rent; EoM (2606.02859 v2 Oct 2026, read 2.2 and App. C.4-C.5) proves brigade payments equal ordered marginal contributions only if the next bid prices the continuation value, and states that colluding agents change the unit of selection to a cartel that "may persist or even form a monopoly"; COSAC (2604.17693, Nov 2026, read intro) solves credit only for fixed-order teams; AgentLance (2608.23867, Aug 2026, read sec. 3) handles complex tasks by a manager subcontracting at task level | Agree: still open for decentralised *learned* turn allocation with complementarities | Narrowed the problem to "complementarity across turns/agents under single-turn learned bids, and unpriced coalitions" |
| multi-agent-coordination-P0146 | team contributions hard to separate in LLM MA-RL with sequential turn-taking | Strong 2026 progress: C3 (CoRR 2026, OpenReview TQCGY0uFIm abstract) exact counterfactual continuation credit when the trace is the state; COSAC SeqAU; LEMON/COLLATOR (2605.14483); RoleFlow SECPO (2610.30429); Counterfactual Supervision (ICLR 2027 submission QzGGstYqbH) | Partially outdated: per-turn credit estimators now exist | I do **not** claim a new per-turn credit estimator; action credit stays MPT's bucket brigade; counterfactual branching is used only at package level |
| cooperation-norms-P0090 | local rewards ignore externalities; marginal contributions hard to compute | Shapley-Coop (2506.07388, read abstract + intro via fetch): prompt-level Shapley pricing and negotiation, no weight training; AgentLance: VCG-style second-score payments for task bids with private costs | Agree; still open for learned agents and turn-level complementarities | Use measured counterfactual returns rather than LLM-estimated Shapley values |
| Insight coop-marl-I0142 (counterfactual / coalition rewards) | counterfactual, coalition, Shapley rewards give individual signals; inaccurate estimates distort | MACA (AISTATS 2025, OpenReview huPj11VPlU): explicit counterfactual advantages at individual, joint and correlated (coalition) levels; COSAC (2026) handles pairwise interactions with reward-model features; C3 (2026) exact continuation credit at cost of regenerating downstream messages | Confirmed and qualified: needs restorable state and extra rollouts | Restrict counterfactual twins to sampled packages, short horizon, same restore machinery as MPT (`counterfactual_driver.py`) |
| Insight learning-auctions-pricing-I0042 (ML-powered CAs; gains depend on whether prices can express combinatorial preferences) | price expressiveness limits efficiency | MLHCA (2411.09355, v. Apr 2026) and FastCombo (2610.30667, Oct 2026): progress assumes a central auctioneer eliciting values by queries | Confirmed for classical CAs; premise (central elicitation) does not hold here | Use a restricted, agent-proposed package language (K<=4 slots) instead of value elicitation; no exponential winner determination |
| Problem learning-auctions-pricing-P0312 / paper 376967 (BAFO) | complementarity makes item value depend on the bundle; exits destroy bundles | Crossref: Ausubel-Milgrom "Package Bidding: Vickrey vs. Ascending Auctions" (2002); "License Complementarity and Package Bidding: U.S. Spectrum Auctions" (SSRN 2018/2021); arXiv 2502.09420 package bids in electricity auctions (2025) | Agree: exposure problem is canonical; package bidding is the standard remedy | Adopted package bids + commitment (BAFO's price-freezing idea maps to binding co-signed packages) |
| coop-marl-I0257 + coop-marl-P0051 (macro-action value correction; commit vs switch) | boundaries must be corrected; persistent intentions vs timely switching | arXiv newest-first `macro-action multi-agent reinforcement learning`: active through Dec 2026 (2612.17761); Chang et al. 2020 (2007.02382, read sec. 4-5 via fetch) already lets single primitives be *options* in a Vickrey society | Confirmed; also shows single-agent temporal bundles are already covered | Dropped single-agent commitment windows as a contribution (kept only as a baseline); added a member "release" clause and short K |
| cooperation-norms-I0112 (contracts/compensation sustain cooperation when enforceable) | effectiveness depends on enforcement | Formal Contracts (2208.10469, read abstract): SPE social optimality with rich contract space and a single proposer; Principal-agent RL (2407.18074); CoopEval (in library 98545) | Agree | Platform ledger provides enforcement; one proposer per package; the contract space is schedules + shares |
| Neighbour EoM (202368) | auctions + payments to predecessor support multistep collaboration; frozen weights | Read via fetch: fixed bids, no bundles, cartel analysis C.5 | Agree | Our settlement is aimed exactly at the C.5 cartel failure |
| Neighbour Shapley-Coop (189137) | marginal-contribution pricing + negotiation for self-interested LLM agents | prompt-only workflow (no training) | Agree | Differentiation recorded |
| Neighbour Formal Contracts (457073) | voluntary binding reward-transfer contracts align incentives | multiple proposers can be suboptimal (library fails-when) | Agree | single-proposer rule per package |

Forward citations: `web_search.py citing 2606.02859` failed (OpenAlex 429, S2 429). Substituted by arXiv newest-first searches of key claims (`self-orchestration agent swarms bidding`, `market-based post-training agents bidding`, `"agent economy" LLM`, `economy of minds agents auction`) and OpenReview searches; found no follow-up of MPT and only AgentLance/Agora/SALE-type markets. This is a search with limited coverage, not a citation check.

### 3b. Direction searches (mechanism + problem phrasing, neighbouring fields)

| # | Source / sort | Query | Relevant results |
|---|---|---|---|
| CC-1 | OpenReview | `package bidding multi-agent reinforcement learning` | RTB/advertising MARL only; "Multi-Agent RL of Karma Bidding Strategies" (ICML 2026 workshop) |
| CC-2 | OpenReview | `auction LLM agents orchestration credit assignment` | Shapley-Coop; turn-level credit papers; EvoSteer (ICLR 2027 sub.) |
| CC-3 | OpenReview | `combinatorial auction language model agents` | classical CA papers; "Coalition Formation among Agents ... Combinatorial Auction Perspective" (IEA/AIE 2004); "Language Models as Auction Participants" (NeurIPS 2024 WS) |
| CC-4 | OpenReview | `multi-agent reinforcement learning LLM agents turn allocation bidding` | multi-turn RL for LLM agents; nothing on bundles |
| CC-5 | Crossref | `corporate classifier system rule linkage corporations` + `Tomlinson Bull corporate XCS classifier system` | Tomlinson & Bull "A corporate classifier system" (PPSN 1998, 10.1007/bfb0056897), "A Corporate XCS" (2000), "An accuracy based corporate classifier system" (Soft Computing 2002): rules linked into corporations that act and are rewarded as units (closest analogue of bundles in classifier systems; title/venue level only) |
| CC-6 | Crossref | `bucket brigade algorithm long action chains classifier systems` | "Learning and bucket brigade dynamics in classifier systems" (Physica D 1990) |
| CC-7..9 | OpenReview | `scaling small agents through strategy auctions`; `bucket brigade credit assignment language model agents`; `agents bid for the right to act`; `joint plan bidding multi-agent`; `counterfactual credit assignment sequential cooperative LLM agents`; `economic credit assignment auction agents reinforcement` | SALE (ICML 2026; abstract read from OpenReview record): agents bid with strategic plans scored by cost-value, per-task routing, no training; COSAC (NeurIPS 2026); C3; MACA; COLOSSEUM (collusion audit; abstract not retrievable) |
| CC-ax1..12 | arXiv HTML, newest first | `multi-agent LLM reinforcement learning handoff coordination` (1); `"joint plan" commitment agents` (1: 2605.01750 negotiation grounding failures); `counterfactual credit multi-agent LLM training` (5: COSAC, LEMON, RoleFlow, 2605.02801, 2612.28717); `iterative combinatorial auction machine learning` (7: MLHCA etc.); `macro-action multi-agent reinforcement learning` (34); `contracts multi-agent reinforcement learning social dilemmas` (3: 2407.18074, 2208.10469, 2003.00799); `exposure problem sequential auctions complementarities` (0); `bundle bids LLM agents` (0); `coalition bidding auction reinforcement learning agents` (0); `decentralized reinforcement learning local economic transactions` (0); `economy of minds agents auction` (0); `market-based post-training agents bidding` (2: MPT; 2604.10252 multi-segment bids parameterisation) | see column |
| CC2-ax1..10 | arXiv HTML, newest first | `"Hayek machine"` (0); `"bucket brigade" agents` (3, old LCS); `"agent economy" LLM` (5: **2608.23867 AgentLance**, EoM, 2506.01900 COALESCE, 2607.25019, 2511.03434); `package auction agents` (3: 2502.09420 package bids in electricity CAs; 2107.00144; 1406.7487 coalition formation + CAs in utility computing); `"combinatorial auction" multi-agent` (15: 2606.24462 varying bundle size multi-task assignment; 2405.08260 multi-agent combinatorial contracts; 2211.05434 multi-agent contracts ...); `coalition formation LLM agents` (8: 2608.07532 dynamic coalition formation + communication pricing; 2602.03145 incentive-compatible distributed teaming; 2604.14386 LLM coalition stability); `commitment "multi-agent reinforcement learning"` (12: 2307.14266 mutually conditional binding commitments ...); `speaker selection multi-agent reinforcement` (1); `"difference rewards"` (197, mostly multi-reward RL, no hit on agent markets); `sequential auctions complementarities` (2: 2512.16570 static bundle pricing; 1411.4916) | see column |
| CC-10 | `web_search.py citing 2606.02859` | forward citations of EoM | failed (OpenAlex 429; S2 429) |

Sources actually read in this step (fetch receipts): EoM html (chars 0-23000, 55000-91000), MPT html (0-18000), Chang et al. 2020 abs + html (0-3000, 9000-27000), Formal Contracts abs, Shapley-Coop abs + html (0-16000), AgentLance html (0-18000), COSAC html (0-18000). Abstract-level only (from saved arXiv/OpenReview search records): Agora, STAR, CBBA-learned, LEMON/COLLATOR, RoleFlow, C3, MACA, SALE, coalition-formation papers, cartel papers.

Decision after step 4: the direction (cross-agent package bids inside an MPT-style learned market, priced by a counterfactual unbundling test) was not found; single-agent temporal bundles were found to be covered by Chang et al. (options) and macro-action MARL, and voluntary joint-plan commitments by Markov Commitment Games / mediators (found in step 6), so the contribution was narrowed to packages + the specific settlement inside a learned turn-allocation market.

### Candidates explored and decisions

| Candidate | Decision | Reason |
|---|---|---|
| C1 Cross-agent package bids + counterfactual-unbundling hold-harmless settlement inside MPT (Bundle-and-Test) | **Chosen (Top1)** | addresses the exposure problem and the cartel failure together; reuses MPT's restore/branch machinery; falsifiable with a complementarity dial |
| C2 Single-agent commitment windows (bid for k consecutive own turns) | Rejected as contribution, kept as baseline | covered by options in the cloned Vickrey society (Chang et al. 2020) and macro-action MARL |
| C3 Contestable packages with a self-assessed hold price and proportional rent (Harberger-style) | Kept as an ablation variant | weaker grounding in library material; rent-style fixes already exist in MPT code |
| C4 LLM-negotiated Shapley pricing of joint plans inside MPT | Rejected | overlaps Shapley-Coop; library fails-when: requires LLMs to estimate marginal contributions reliably |
| C5 Task-level VCG procurement with subcontracting for MPT | Rejected | overlaps AgentLance (2608.23867) |


## 4. Final search before finalizing (web search 3 of 3; step 6.2)

Written after the core contribution statement (`DRAFT_core_contribution.md`) was drafted. Every query below targets the key claims: (i) package / joint-plan bids inside a learned turn-allocation market; (ii) counterfactual-unbundling (synergy) settlement that holds outsiders harmless; (iii) cartel/hoarding control in LLM agent markets; plus neighbouring-discipline phrasings (package bidding, bundle pricing, team production).

| # | Source / sort | Query | Hits | Judgment |
|---|---|---|---|---|
| fs_ax1 | arXiv HTML, newest first | `"joint bid" agents` | 2 | old, unrelated |
| fs_ax2 | arXiv HTML, newest first | `bundle multi-agent LLM auction` | 0 | no overlap found |
| fs_ax3 | arXiv HTML, newest first | `counterfactual bundle synergy agents` | 0 | no overlap found |
| fs_ax4 | arXiv HTML, newest first | `collusion LLM agents auction mechanism` | 0 | no overlap found |
| fs_ax5 | arXiv HTML, newest first | `learned bidding turn allocation agents` | 1 | 2606.06480 (unrelated) |
| fs_ax6 | arXiv HTML, newest first | `residual claimant team production reinforcement` | 0 | no overlap found |
| fs_ax7 | arXiv HTML, newest first | `coalition counterfactual credit multi-agent reinforcement` | 1 | 2106.00285 Shapley Counterfactual Credits for MARL: credit estimator, no market/packages |
| fs_ax8 | arXiv HTML, newest first | `options auction agents semi-MDP` | 0 | (Chang et al. 2020 already known from cross-check) |
| fs_ax9 | arXiv HTML, newest first | `bid plan multi-step LLM agents market` | 0 | no overlap found |
| fs_ax10 | arXiv HTML, newest first | `complementary actions handoff multi-agent reinforcement learning` | 0 | no overlap found |
| fs2_ax1 | arXiv HTML, newest first | `"package bids"` | 1 | 2502.09420 Package Bids in Combinatorial Electricity Auctions: package bidding in energy markets, no learning agents |
| fs2_ax2 | arXiv HTML, newest first | `"combinatorial bids" agents` | 0 | no overlap found |
| fs2_ax3 | arXiv HTML, newest first | `"voluntary commitment" agents` | 0 | (2503.03866 already known; arXiv phrase search missed it, so these 0-hit results are weak evidence) |
| fs2_ax4 | arXiv HTML, newest first | `mediator multi-agent reinforcement learning cooperation` | 7 | 2306.08419 Mediated MARL (library 457027; abstract read); others unrelated |
| fs2_ax5 | arXiv HTML, newest first | `cartel LLM agents` | 2 | 2612.16607 "Collusion Is a Game" (abstract read: LLM cartels form on day one in pricing games; text monitors fail; behavioural/union checks work) and 2610.28787 "Is Anyone Enforcing the Cartel?": audits/diagnoses, no settlement mechanism in a learned turn market; they support the risk premise |
| fs2_ax6 | arXiv HTML, newest first | `counterfactual coalition agents` | 5 | 2610.20293 CASI (abstract read: snapshot set-intervention Shapley credit for jointly generated retrieval actions in sponsored search; within-set credit, no package market or outsider settlement); 2608.17932 Collective Counterfactual Planning (formal solvability model of relays/consent; no market, no learning); 2106.00285 |
| fs2_ax7 | arXiv HTML, newest first | `bundle turn-taking agents` | 3 | fair division / sequential allocation; unrelated |
| fs2_ax8 | arXiv HTML, newest first | `joint plan LLM agents reinforcement learning` | 4 | PilotRL, CRAFT, joint policy gradient for retrospective agents: planning-guided RL, no bids |
| fs_cr1 | Crossref (neighbouring discipline: auction economics) | `package bidding exposure problem complementarities sequential auctions` | 20 | Ausubel & Milgrom "Package Bidding: Vickrey vs. Ascending Auctions" (2002); "License Complementarity and Package Bidding"; "Package Auctions and Combinatorial Bidding" (CUP 2004); "On the Timing of Auctions: Effects of Complementarities" (2022): confirm package bidding is a well-known cure for the exposure problem (cited as grounding, not overlap) |
| fs_cr2 | Crossref (neighbouring discipline: marketing) | `bundle versus component pricing experiment complementarity measurement` | 20 | "Component versus bundle pricing" (1995): marketing analogue of the A/B unbundling test; no agent learning |
| fs_cr3 | Crossref (neighbouring discipline: organisational economics) | `Alchian Demsetz team production residual claimant` | 20 | Alchian & Demsetz "Production, Information Costs, and Economic Organization" (1972): residual-claimant logic behind the member settlement (grounding) |
| fs_oa1 | OpenAlex | `package bidding reinforcement learning agents complementarities` | **failed** | HTTP 429 on 5 retries with backoff (05:08-05:15), then stopped (daily credit exhausted, retry-after 52685 s); NOT counted as "searched, no overlap" |
| fs_orv1 | OpenReview API v2 | `package bids language model agents reinforcement learning` | 0 relevant | no overlap found |
| fs_orv2 | OpenReview API v2 | `combinatorial auction turn allocation agents` | classical CA papers; "Coalition Formation among Agents ... Combinatorial Auction Perspective" (2004) | no learned turn market |
| fs_orv3 | OpenReview API v2 | `collusion cartel agent economy bucket brigade` | COLOSSEUM; Is Anyone Enforcing the Cartel (ARR Oct 2026); "Accidental AI Cartel" (ICLR 2027 sub.); Detecting Multi-Agent Collusion via interpretability | collusion diagnosis/audit; none prices coalitions inside a market |
| fs_orv4 | OpenReview API v2 | `counterfactual synergy coalition credit agents` | CATS (NeurIPS 2026 WS); Counterfactual Supervision (ICLR 2027 sub.); C3 | counterfactual credit estimators; no allocation language |
| fs_orv5 | OpenReview API v2 | `bundle pricing reinforcement learning multi-agent coordination` | 0 relevant | no overlap found |
| fs_sem_all | InsightPro semantic, all domains | `agents co-sign package bids for multi-step joint plans across agents; the package is priced by comparing its return against an unbundled counterfactual replay from the same state; non-members are held harmless and members are residual claimants` (--limit 10) | top: learning-auctions-pricing-I0065 (RTB coordinated bidding), cooperation-norms-P0108, multi-agent-coordination-I0072 | no library entry covers packages in learned turn markets |
| fs_sem_<domain> | InsightPro semantic within coop-marl, cooperation-norms, learning-auctions-pricing, multi-agent-coordination | same query | coop-marl-P0103; cooperation-norms-P0108 / I0053 (papers 213884, 457027); learning-auctions-pricing-I0065 / I0242 / I0293; multi-agent-coordination-I0072 / P0072 / P0139 | closest library items concern voluntary commitments and mediators, not markets |

**Side-by-side, library vs outside library (closest work):**
- Library: 《213884》 Learning to Negotiate via Voluntary Commitment and 《457027》 Mediated Multi-Agent Reinforcement Learning (voluntary joint commitments, counterfactual join/leave), and 《202368》 Economy of Minds (the market and the cartel analysis).
- Outside library: MPT 2610.22322 (Oct 2026; base mechanism), AgentLance 2608.23867 (Aug 2026; market with private info, VCG-style payments, subcontracting), Chang et al. 2020 (options in a Vickrey society), and on the credit side COSAC 2604.17693 / C3 / MACA / CASI 2610.20293.
- Outside work is closer on the *market/allocation* side; library work is closer on the *commitment/incentive* side. No single work from either side combines packages in a learned turn-allocation market with a counterfactual-unbundling hold-harmless settlement.

**Final-search decision:** no work found that does the core contribution. The novelty claim was kept, but limited to the integration (package language in a learned turn market + hold-harmless CU settlement + complementarity-dial and cartel-threshold tests). It explicitly does not claim package bidding, voluntary commitments, single-agent temporal bids or coalition-level counterfactual credit, which all have precedent.

## 5. Risks not ruled out (honest record)

- **No citation graph:** OpenAlex was unavailable all run (429, retry-after about 14.6 h) and Semantic Scholar always returned 429, so forward citations of EoM, MPT and Voluntary Commitment could not be traced. Recent papers building on MPT/EoM (MPT is from Oct 2026) may be missed.
- **arXiv API returned 429** throughout; we substituted arxiv.org HTML search. Its multi-word abstract queries use AND semantics and often return 0 (e.g. `"voluntary commitment" agents` missed 2503.03866), so 0-hit rows are weak evidence.
- **DBLP** served a bot-check page and was not used; Google Scholar and Google were not used.
- **Read depth:** many works were checked at abstract or title level only (SALE, C3, MACA, Agora, STAR, CBBA-learned, LEMON, RoleFlow, coalition-formation and cartel papers, Tomlinson & Bull, Ausubel & Milgrom). Full-text fetch reads cover MPT, EoM, Chang et al. 2020, AgentLance, COSAC and Shapley-Coop (intro), plus abstracts of Formal Contracts, Voluntary Commitment and Mediated MARL.
- **Workshop and not-yet-indexed papers** (late 2026) could already contain package bids for LLM agent markets.
