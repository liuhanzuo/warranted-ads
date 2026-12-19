# SEARCH_LOG — InsightPro ideate run 2026-12-18 (brand equity & reputation x MPT)

Run dir: `/home/desynchronize_agent/insightpro_runs/2026-12-18-brand-reputation`.

**Tools**
- `web_search.py` was run with `INSIGHTPRO_READING_OUT=<run_dir>`, so all requests are logged in `web_requests.jsonl` (155 lines) and every fetch has a receipt in `reading_receipts.jsonl` (71 receipts, with char ranges).
- Raw results are in `search_raw/` and InsightPro outputs in `ip/`.
- Helper scripts are in `tools/`:
  - `ws.sh` (wrapper)
  - `queue.sh` (sequential queue with 429 back-off)
  - `axh.sh` + `axh_parse.py` (arXiv HTML search fetched through `web_search.py fetch`)
  - `build_ideas.py` (writes IDEAS.json)

**Rules followed**
- Search terms were research terms only.
- No personal data was sent to any service.
- No API key was registered for OpenAlex or Semantic Scholar.
- No other run folders or `/home/desynchronize_agent/proposals/` were read.

**Times** are UTC on 2026-12-18. "Sort" means: arXiv API with `sortBy=submittedDate desc` (written "date"); arXiv HTML search with `order=-announced_date_first` (written "newest first"); Crossref, DataCite and OpenReview by relevance.

---

## 1. Opening survey (web search 1 of 3, before InsightPro)

InsightPro was first called at 04:40. The opening-survey requests ran from 04:34 to 04:39.

### 1a. Queries completed before InsightPro

| id | time | source | sort | query | result |
|---|---|---|---|---|---|
| s1 | 04:34 | arXiv API | date | `abs:"reputation" AND abs:"LLM agents"` | 23 total, 12 returned |
| s2r | 04:36 | arXiv API | date | `abs:"auction" AND abs:"LLM agents"` | 25 total, 12 returned (the first variant, s2, got 429) |
| s3b | 04:35 | Crossref | relevance | survey trust and reputation models multi-agent systems | 12 |
| s5 | 04:36 | Crossref | relevance | reputation newcomers cold start online marketplace entry | 12 |
| s6 | 04:36 | DataCite | relevance | LLM agents reputation auction | 1 |
| s9 | 04:37 | Crossref | relevance | large language model based multi-agent systems survey cooperation competition | 12 |
| s12 | 04:39 | Crossref | relevance | Baum Hayek machine economy of agents credit assignment | 8 |
| s13 | 04:39 | Crossref | relevance | Matthew effect reputation system platform newcomers rich get richer | 10 |

**Failed in this window (HTTP 429, no results; not counted as "searched, no overlap"):**
- s2 arXiv API `abs:auction AND abs:multi-agent AND abs:language model`
- s3 OpenAlex `reputation trust multi-agent systems survey`
- s4 arXiv API `abs:survey AND abs:agent economy`
- s7 arXiv API `abs:bidding AND abs:agents AND abs:credit assignment`
- s8 OpenAlex `reputation multi-agent reinforcement learning cooperation`
- s10 arXiv API `ti:survey AND abs:multi-agent AND abs:incentive`

**Completed later by the background queue.** These were queued before InsightPro but returned only after it had started:
- s7r, arXiv API date, `abs:"bidding" AND abs:"agents" AND abs:"credit assignment"`: 2 hits, both old auto-bidding MARL papers (2018 and 2021). Returned at 04:47.
- s11, arXiv API date, `abs:"reputation" AND abs:"multi-agent reinforcement learning"`: 10 hits. Returned at 04:52.

The queued s10r (arXiv) and s8r (OpenAlex) failed 3 times each.

**Late supplement (05:17, labelled as such).** Run to strengthen survey and benchmark coverage. Not used to pick the idea.
- s14, arXiv HTML newest first, "survey mechanism design LLM agents": 42 hits, mostly generic surveys.
- s15, arXiv HTML newest first, "benchmark LLM agents marketplace reputation": 1 hit, BazaarBench 2610.06748.

### 1b. What the opening survey showed

Reading depth: search-result abstracts unless stated.

**Strongest recent methods:**
- **MPT** (2610.22322, the given paper; full local text). Sealed-bid revenue-share auctions plus counterfactual BT bid training for 3 LLM agents.
- **AgentLance**, "Markets, Not Planners" (2608.23867, 2026-08-24). Bids plus public reputation records allocate tasks among frozen LLM agents; VCG payment; LLM allocator.
- **Economy of Minds** (2606.02859; found here via the auction query and later via the library). Wealth ledger, bankruptcy and novice rule.
- **Agent reputation and trust:**
  - MiniRep (2609.39297): reputation-weighted aggregation for debate
  - "Knowing Whom to Trust is not Enough", trust-agreement gap (2610.31971)
  - skill-conditional reputation (2606.14200)
  - "Capability Advertisement as a Market for Lemons" (2606.03034): advertised agent capabilities are cheap talk, so a trust layer is needed
  - CARP reputation-penalty design for LLM marketplace merchants (2607.28330): complaint-based reputation penalties against fabricated listings
  - Strategic Exploitation in LLM Agent Markets (DataCite, 2026; 2605.10059)
  - BazaarBench (2610.06748)
- **Auction and economy papers with LLM agents:**
  - information design in multi-agent LLM economies (2611.07667)
  - perimeter-defense consensus/competition (2610.41044)
  - simple mechanism interfaces (2026-09)
  - LLM collusion detectors (2026-12)
- **Reputation in MARL** (s11): Gossip Agents (2610.22674), emergent reputation MARL (2606.04359), bottom-up reputation (2502.01971). All are social dilemmas without auctions.
- **Classical background (Crossref metadata):**
  - FIRE (2006), TRAVOS (2006), Pinyol & Sabater-Mir review (2011)
  - Baum 1999 "Toward a Model of Intelligence as an Economy of Agents"
  - newcomer reputation in online marketplaces: Yoganarasimhan 2013 freelance marketplace; "Buying Reputation as a Signal of Quality", 2016

**Open problems under discussion:**
- reputation manipulation and laundering (skill-conditional trust, lemons)
- reputation that does not turn into cooperation (trust-agreement gap)
- newcomers' disadvantage in online markets (economics)

**Claimed solved:**
- static reputation aggregation for debate (MiniRep)
- bid-plus-reputation allocation among frozen agents (AgentLance)

Nothing found addressed reputation in markets whose agents are *trained* by the market.

---

## 2. InsightPro exploration

- **Client:** `python3 <skill>/scripts/insightpro.py`.
- **Stats:** 856 domains, 53,301 insights, 51,858 problems, 256,227 papers.
- `paper 2610.22322`: MPT is not in the library.

### 2a. Domain search

- **Q1** `domains "decentralized LLM agent swarm with sealed-bid auctions for turn allocation, revenue-share credit assignment, public reputation ledger, newcomer cold start and rich-get-richer dynamics" --limit 10` returned:
  - learning-auctions-pricing 1.000
  - cooperation-norms .741
  - preference-reward-alignment .737
  - rlvr-reasoning .692
  - multi-agent-coordination .661
  - swarm-collective-decision .661
  - speculative-decoding .627
  - llm-serving .620
  - cold-start .588
  - decoding-objectives .572
- **Q2** `domains "multi-agent reinforcement learning credit assignment where agents compete for the right to act and acting determines which agent gets training data" --limit 8` returned:
  - coop-marl 1.002
  - rlvr-reasoning .974
  - constrained-learning .962
  - agentic-rl .925
  - hierarchical-goal-rl .897
  - multi-agent-coordination .794
  - prior-knowledge-rl .772
  - vision-language-action .765
- **Q3** `domains "Elo or Bradley-Terry ratings of models from pairwise comparisons, active selection of comparisons for new models, rating reliability" --limit 5` was used to locate benchmark-validity and partial-feedback-bandits.
- **Name lookups:**
  - `names reputation`: no match
  - `names multi-agent`: coop-marl, multi-agent-coordination, agentic-rl, ...
  - `names moe`: sparse-mixture-of-experts
  - `names mechanism`: learning-auctions-pricing, ...
- **Domain details read:** coop-marl, multi-agent-coordination, cold-start, learning-auctions-pricing, cooperation-norms (`ip/domain_*.txt`).

**Choice of main domain: `coop-marl`.** The core obstacle is that acting rights decide whose policy gets trained (division of labour, lazy agents, homogenisation). That is a cooperative MARL problem. The auction and reputation side is the intervention.

**Cross-domains:**
- multi-agent-coordination (LLM MAS training, onboarding, counterfactual attribution)
- cold-start (exposure and lifecycle value)
- learning-auctions-pricing (allocation and information)
- benchmark-validity (paired BT ratings)
- partial-feedback-bandits (dueling bandits)
- sparse-mixture-of-experts (routing collapse and signals for inactive experts)
- cooperation-norms (reputation among self-interested LLM agents)

### 2b. Semantic and BM25 searches (outputs in `ip/`)

- `semantic "agents that act more receive more training experience and improve faster, starving other agents; rich-get-richer specialization collapse and lazy agents in jointly trained populations"`
  - `--domain coop-marl` returned coop-marl-P0058 among the top problems
  - `--domain multi-agent-coordination` returned P0037, P0146, P0155
- `semantic "router selects experts; selected experts get gradients and improve, causing expert collapse and load imbalance; ..." --domain sparse-mixture-of-experts` returned I0094, I0001, P0124
- `semantic "load balancing of expert usage via auxiliary loss or auxiliary-loss-free bias adjustment ..." --domain sparse-mixture-of-experts`; `search "load balancing" --domain sparse-mixture-of-experts`
- `semantic "auctions where bids are contingent payments or revenue shares (equity, royalty, security bids) and seller must weigh bids by bidder quality or reputation" --domain learning-auctions-pricing` returned I0037, I0291, ...
- `semantic "reputation systems, seller quality signals, new entrants cold start and rich-get-richer exposure in online marketplaces" --domain learning-auctions-pricing` returned P0081, P0110, I0272, I0343
- `semantic "public reputation records and partner selection in multi-agent learning; reputation inflation, manipulation and newcomer disadvantage" --domain cooperation-norms` returned I0030, I0032, I0112
- `semantic "Bradley-Terry or Elo ratings estimated from pairwise battles; adaptive selection of which pairs to compare to rate new entrants efficiently"` returned benchmark-validity-I0034 (1.374) and partial-feedback-bandits-I0073
- `search "auction bidding agents"` (BM25) returned learning-auctions-pricing-P0217 and others
- After drafting the core contribution: `semantic "reputation estimated from counterfactual replacement of one agent by another in the same state, used to allocate future turns and to give newcomer agents trial experience"` returned multi-agent-coordination-I0072 (CAIR/EMAI, 1.600) and -I0099 (MonoScale, 1.529)
- Final library check (see 4c): `semantic "allocating the right to act among learning agents also allocates their training data ... incumbency lock-in"`; `search "reputation newcomer"` gave no lexical match; `semantic "agents compete in auctions for the right to act, pay predecessors, accumulate wealth; bankrupt agents replaced, wealthy agents mutated" --domain multi-agent-coordination` was used to find EoM's neighbourhood (P0172, I0006, P0155, I0099)

### 2c. Entries read in full (`entry <id>`, with member evidence)

**Problems:**
- coop-marl-P0058 (35 papers): **core**
- multi-agent-coordination-P0146 (15)
- cold-start-P0020 (8)
- learning-auctions-pricing-P0287 (1)
- learning-auctions-pricing-P0110
- multi-agent-coordination-P0155

**Insights:**
- benchmark-validity-I0034 (32)
- partial-feedback-bandits-I0073 (48)
- cooperation-norms-I0112 (3)
- cold-start-I0032 (3)
- sparse-mixture-of-experts-I0094 (10)
- coop-marl-I0066 (37)
- learning-auctions-pricing-I0272
- multi-agent-coordination-I0099
- multi-agent-coordination-I0072

### 2d. Paper records read (`papers ...`, structured cards)

- Batch 1: 98545, 103118, 189137, 224593, 81811, 138005, 70000, 241525
- Batch 2: 100983, 201085, 67590, 418773
- Batch 3: 202368 (EoM), 255522 (Dr. MAMR), 102543 (SALE)
- Batch 4 (title check while writing): 41484 ("Advancements in Dueling Bandits", no arXiv id), 191826, 258741, 224593

Correction made while writing: paper 41484 is *not* arXiv 1807.11398. The web abstract I read for the dueling-bandit insight is a different 2018 survey, and IDEAS.json says so.

Reading depth: library cards (thesis, problem, insight, works-when) are distillations, not the papers. Papers actually read on the web are listed in Section 3.

---

## 3. Web cross-check after InsightPro (web search 2 of 3)

### 3a. Item-by-item checks of entries I rely on

Full table: IDEAS.json → novelty_check.library_web_crosscheck.

- **coop-marl-P0058 (core problem).** Newest-first queries:
  - arXiv API date `abs:"Matthew effect" AND abs:"multi-agent"` (x1): 1 old hit
  - arXiv API date `abs:"rich-get-richer" AND abs:"agents"` (x2): 11 hits, incl. Moltbook network analysis 2602.20044, nothing on agent training
  - arXiv HTML newest first:
    - h2 `"Matthew effect" agents learning` (1)
    - h3 `"Matthew effect" multi-agent` (1)
    - h4 `"rich-get-richer" agents` (11)
    - h14 `"division of labor" LLM agents reinforcement learning` (0)
    - h17 `specialization multi-agent LLM reinforcement learning` (98; first 25 scanned)
    - h19 `"lazy agent" LLM` (2: Dr. MAMR 2511.02303)
    - h20 `"role collapse" multi-agent` (1)
    - h21 `participation imbalance multi-agent training agents` (1)
  - Read (abstract): 2511.02303; 2612.07273 "Cooperative agents specialize more but explore less" (2026-12-04)
  - **Judgment:** the problem is not solved. Dominance collapse is recognised and addressed by causal-influence rewards in fixed-turn settings. Nothing covers participation-equals-data in auctions.
- **multi-agent-coordination-P0146.** Covered by the same queries plus MPT (HTML v2 chars 0-6000 and 9000-18000 read) and CRR 2609.33875 (abstract, NeurIPS 2026). **Agree.**
- **cold-start-P0020 / cold-start-I0032 / learning-auctions-pricing-P0110.**
  - Crossref: c10 "Mitigating the Cold-start Problem in Reputation Systems" (SSRN field experiment, metadata); c11 free sampling / new-brand trial (metadata)
  - arXiv HTML: h9 newcomer reputation agents learning (0); h24 cold start multi-agent LLM (38; first 25 scanned); h23 counterfactual reputation (5), which found the ridesharing newcomer study 2607.05627 (2026-07-06, abstract: pessimistic priors, introductory prices, faster reviews help entrants)
  - Read abstract of RL-LTV 2108.09141. **Agree.**
- **benchmark-validity-I0034** (source paper 224593).
  - Abstract of 2110.10746 read.
  - Forward citations via the Semantic Scholar citations endpoint (curl; OpenAlex unavailable): 45 citing papers. Read abstracts of 2512.24145 (pairing seeds, strict variance reduction) and 2502.03576 (clone-robust weights, AAMAS'26).
  - arXiv HTML h18 "Bradley-Terry agents ranking multi-agent" (1); h13 "active sampling pairwise comparisons new models arena" (0).
  - **Agree, conditional on homogeneous strengths**, hence the context cells.
- **partial-feedback-bandits-I0073.** Abstract of 1807.11398 (a different survey from library paper 41484); MonoScale abstract. **Agree.**
- **cooperation-norms-I0112** (98545, 103118, 189137).
  - Abstracts of CoopEval 2604.15267 and ALIGN 2602.07777 read.
  - S2 citations of ALIGN: 8, incl. 2608.22884 "Predicting the scale limits of social mechanisms in agent societies" (abstract read; mechanisms fail at scale depending on activation frequency and use of information), 2610.11008.
  - **Agree with a scale qualifier.**
- **sparse-mixture-of-experts-I0094.** Abstract of Default MoE 2504.12463 read; expert collapse still reported in 2026 (found in the final search, F8b). **Agree.**
- **coop-marl-I0066.** Abstract of EOI 2006.05842 read. Used as a contrast.

### 3b. Neighbouring papers from InsightPro, followed forward

- **EoM 《202368》**
  - Located: Crossref c6, DataCite c4/c7, OpenReview c8/c9 (NeurIPS 2026 poster; Sci-FM 2026 workshop; CoRR).
  - **Full-text reading** of arXiv HTML v2: chars 3601-21601 (Sec. 1-2.4) and 49778-56800 (Appendix A).
  - Forward citations (Semantic Scholar): MPT, AgentLance, Gemp et al. 2610.22201, ReValue 2612.26870, 2612.07273, 2610.20587 (PoA of first-price auctions in agentic markets; abstract read), and others. The first S2 attempt at 05:00 got 429; the retry at 05:05 succeeded.
  - Also seen in OpenReview c8: "Markets of Minds: A 51-Billion-State Economy of Intelligence" (ICLR 2027 withdrawn submission). Abstract read from the OpenReview record: it allocates expert assistance under scarcity, with no reputation ledger and no training. **Not relevant.**
- **MonoScale 《100983》.** Abstract read; S2 citations: 3, none about market-based training.
- **CAIR/EMAI 《67590》/《418773》.** Abstract of EMAI 2412.15619 read.
- **SALE 《102543》.** DataCite c5; abstract read.
- **MPT.** Its only S2 citer is 2611.30185 (reward hacking in agent swarms; abstract read, not related).
- **Gemp et al. 2610.22201** "Decentralized LLM Workflows via Sequential Auctions". **Full-text reading** of HTML chars 46-7046. Looking for "reputation" with `--find` matched only the table of contents region (chars 63-2563), and the term does not appear in the body text I read. Read the abstract of Chang et al. 2007.02382.
- **AgentLance 2608.23867.** **Full-text reading** of HTML chars 0-9068 and 12500-22500.

### 3c. Direction searches (problem + mechanism phrasing; at least 3 groups in at least 2 sources)

1. **arXiv HTML newest first, ledger + auction direction:**
   - h1 `"market-based post-training"` (1: MPT)
   - h5 `reputation bidding agents reinforcement learning LLM` (0)
   - h7 `reputation auction LLM agents` (1)
   - h22 `reputation auction agents` [abstract] (4)
   - h10 `"agent swarm" reputation` (2: incl. AI-Work 2512.04988)
   - h11 `self-orchestration agents bidding` (2)
   - h12 `"agent economy" LLM` (7: incl. agent-economy 2611.09445, CoffeeBench 2606.16613)
   - h8 `"bucket brigade" agents` (3)
2. **arXiv HTML newest first, rating + onboarding direction:**
   - h6 `counterfactual rollouts rating agents Bradley-Terry multi-agent` (0)
   - h15 `onboarding new agents multi-agent LLM` (4)
   - h16 `Elo rating LLM agents routing` (0)
   - h13 (0)
   - h18 (1)
3. **Crossref, economics and marketing equivalents** (metadata only):
   - c1 DeMarzo-Kremer-Skrzypacz "Bidding with Securities" (AER 2005)
   - c2 Pallais "Inefficient Hiring in Entry-Level Labor Markets" (AER 2014)
   - c3 LCS bucket brigade (incl. a 2026 CIFEr paper)
   - c11 free sampling / brand
   - c14 TrueSkill (MIT Press 2007 chapter)
   - c15 conservative bandits
   - c12/c13 AlphaStar league (Nature 2019, DOI 10.1038/s41586-019-1724-z)
4. **Web pages:** TrueSkill MSR project page, chars 19215-22715 (leaderboard mu - 3 sigma; match quality). The NeurIPS 2006 PDF downloaded (200) but could not be converted (no pdftotext).
5. **arXiv API date:** x3 `abs:"reputation" AND abs:"auction" AND abs:"agents"` failed 3 times (429). It was replaced by h22 (arXiv HTML, abstract field) and h7.

**Decision after the cross-check:**
- Keep coop-marl-P0058, re-framed as participation-equals-data.
- Drop the "quality-scored equity auction" as a stand-alone idea (C2): AgentLance and sponsored search cover it.
- Treat the EoM wealth ledger + novice rule as a baseline (C3).
- Move exploration into replicas and credit CRR for the paired advantage.

---

## 4. Final search (web search 3 of 3, before finalizing)

**Core contribution, written to `working_draft_core.md` at 05:08:32, before the first final-search request at 05:08:35:**

> In MPT, winning a turn allocates credit, training data and (with a ledger) reputation together. This produces a learning Matthew effect. The fix is a counterfactual-duel brand ledger: context-conditional BT reputations from paired replica branches; real allocation by bid x exp(lambda (mu - k sigma)) with settlement unchanged; a fraction phi of the fixed branch budget re-targeted to Thompson-sampled challengers among agents with b > 0; the trialist trained with a paired advantage. The key interaction is lambda x phi.

### 4a. Query groups

| group | source | sort | query | hits | relevant, after reading abstracts |
|---|---|---|---|---|---|
| F1 specific construction | arXiv HTML (abstract) | newest first | counterfactual branches reputation agents | 0 | — |
| F1b specific construction | arXiv HTML (abstract) | newest first | counterfactual rollouts agent selection | 14 | CRR 2609.33875 (abstract fetched); CREDO 2609.24174, CORA 2612.07560 (2026-12-04), GateAudit 2611.39541 (2026-11-29) (search abstracts). Single-agent credit, repair, or audit; no identity reputation |
| F2 specific construction | arXiv HTML (abstract) | newest first | trial newcomer agents exploration simulator reputation | 0 | — |
| F2b neighbouring field | arXiv HTML (abstract) | newest first | reputation allocation multi-agent reinforcement learning | 6 | energy, UAV and blockchain MARL; not relevant |
| F3 neighbouring field (game rating) | arXiv HTML (abstract) | newest first | matchmaking rating population reinforcement learning | 1 | Pommerman population self-play 2407.00662; rating-based matchmaking in competitive self-play, a related principle |
| F4 specific construction | arXiv HTML (abstract) | newest first | rating uncertainty exploration agents allocation | 3 | not relevant |
| F5 last 12 months | arXiv API | date | `abs:"reputation" AND abs:"agents" AND abs:"post-training"` | 0 | — |
| F5b last 12 months | arXiv API | date | `abs:"reputation" AND abs:"reinforcement learning" AND abs:"language model"` | 0 | — |
| F5c last 12 months | arXiv API | date | `abs:reputation AND abs:LLM AND abs:reinforcement` | 2 | Ev-Trust 2512.16167 (2025-12-18): trust in expected revenue, frozen agents |
| F6 other discipline (labour econ) | Crossref | relevance | information externality hiring inexperienced workers online platform reputation | 8 | collective reputation and online-labour-platform papers (metadata); supports framing |
| F7 other discipline (marketing) | Crossref | relevance | decision-making under uncertainty dynamic brand choice consumer learning trial | 8 | Erdem & Keane 1996, Marketing Science 10.1287/mksc.15.1.1 (metadata) |
| F8 neighbouring field (MoE) | arXiv HTML (abstract) | newest first | expert collapse routing rich-get-richer | 0 | — |
| F8b neighbouring field (MoE) | arXiv HTML (abstract) | newest first | "expert collapse" mixture-of-experts | 23 | AdapterMoE 2608.08808, eigen-routers 2605.30992: collapse handled on the real routing; no market or reputation |
| F9 neighbouring field (recsys) | arXiv HTML (abstract) | newest first | new item exposure exploration cold-start counterfactual | 0 | — |
| F9b neighbouring field (recsys) | arXiv HTML (abstract) | newest first | cold-start item exposure exploration | 2 | AliBoost 2506.00954: rich-get-richer exposure boosting on the real allocation |
| F10 other source | OpenReview API (notes/search) | relevance | reputation ledger agents auction / counterfactual duel agents reputation / agent market newcomer cold start | 10 each | old auction-reputation systems; newcomer web-service reputation bootstrapping (J. Syst. Softw. 2018, ICWS 2015); nothing on trained agent markets |
| F11 other source | DataCite | relevance | agent reputation newcomer exploration | 2 | Zenodo "Absorbing Exclusion" (2026-11-05, v1 and concept DOI). Record page fetched (chars 0-3359); files restricted |
| F12 other source | Semantic Scholar search (curl) | relevance | reputation weighted auction multi-agent LLM training newcomer | — | **HTTP 429, no results** |
| OpenAlex | OpenAlex | — | (planned for the final search) | — | **unavailable all run**: shared-IP daily budget exhausted ("resets at 19:30 UTC") |

Group coverage:
- **Specific constructions:** F1, F1b, F2, F4, F5.
- **Neighbouring fields and other disciplines:** F3 (game rating), F6 (labour economics), F7 (marketing), F8 (MoE), F9 (recsys).
- **Newest-first arXiv:** F1-F5 and F8-F9.
- **Sources:** arXiv API, arXiv HTML, Crossref, OpenReview, DataCite. OpenAlex and Semantic Scholar search were unavailable; Crossref, DataCite and OpenReview stood in for them.

### 4b. Library side of the final check

Covered in 2b: `semantic "... incumbency lock-in"` → learning-auctions-pricing-P0287, constrained-learning-P0085 (no closer match); `search "reputation newcomer"` → no lexical match; the core-contribution semantic query → I0072, I0099.

### 4c. Library vs web, side by side

- **Library-closest:** EoM 《202368》 (ledger + novice rule, frozen weights), MonoScale 《100983》 (onboarding), CAIR/EMAI (counterfactual replacement for attribution).
- **Web-closest:**
  - AgentLance (bids + reputation records)
  - "Absorbing Exclusion" (the diagnostic principle)
  - CRR (fork advantage)
  - TrueSkill (pessimistic ranking + informative matchmaking)
  - MPT itself
- **Do they point to the same work?** Partly. EoM is reachable from both sides. Otherwise the library finds attribution and onboarding work on frozen multi-agent systems, while the web finds market economies with ledgers.
- **Is the work outside the library closer?** On the allocation component (AgentLance) and on the diagnosis (Absorbing Exclusion), yes. On ledger + newcomer rule, EoM inside the library is as close as anything.
- No paper found combines replica-duel evidence, pessimistic real allocation, optimistic replica trials and trial-as-training in a market that trains its agents.

**Novelty verdict (details in IDEAS.json):** conditional. The parts are known. The increment is the diagnosis (the learning Matthew effect), the lambda x phi interaction, and the clone and newcomer results under joint training. A search with no hits is not treated as proof.

---

## 5. Candidates and decisions

| candidate | decision | reason |
|---|---|---|
| C1 counterfactual-duel brand ledger (exploit-real / explore-replica) | **Top1** | Hits the core problem at its MPT-specific root, reuses MPT's replicas, sharp falsifiable interaction; increment survives comparison with EoM, AgentLance and CRR |
| C2 quality-scored equity auction (bid x reputation) | merged into C1 as the allocation rule | Done by AgentLance and sponsored-search quality scores; adverse-selection premise weak with cooperatively trained bids |
| C3 EoM wealth ledger + bankruptcy + novice rule transplanted into MPT | baseline | A transplant of EoM; censored real-trajectory trials expected to worsen lock-in under training |
| C4 EOI-style identity rewards for clones | dropped | Exists already; ignores newcomers and reputation; not a brand mechanism |
| C5 warranty or bond bids | dropped | Outside the brand and reputation focus; adds a currency |

---

## 6. Tool failures and rate limits (honest record)

Full timestamps: `search_raw/FAILURES.txt` and `web_requests.jsonl`.

- **OpenAlex.** Every request returned HTTP 429: s3, s8, s8r ×3 between 04:35 and 04:56. A direct curl at 05:00 returned "Insufficient budget ... free daily budget shared by everyone on your network's IP ... resets at 19:30 UTC". OpenAlex was treated as unavailable for the whole run. **No API key was registered**, because that would need a user e-mail. As a result, OpenAlex-based `web_search.py citing` (planned x9/x10) was not run, and forward citations came from the Semantic Scholar citations endpoint instead (5 papers).
- **arXiv export API.** Repeated 429s:
  - s2 (3 attempts), s4 (3), s7 (3), s10 (3), s10r (9 attempts in 3 queue tries)
  - s7r: ok on the 2nd queue try; s11: ok on the 3rd; x1: ok on the 3rd attempt
  - x3: failed 3 queue tries. The q2 queue was stopped by hand at 05:04 after x3.
  - The remaining planned arXiv API queries (x4-x8) were re-expressed as arXiv HTML search queries (h-series) fetched through `web_search.py fetch`, which logs receipts. That route worked reliably.
- **Semantic Scholar.** Search returned 429 (s4b at 04:36, F12 at 05:12); the first EoM citations call returned 429 at 05:00. Citations calls later succeeded for 2610.22322, 2606.02859, 2601.23219, 2602.07777 and 2110.10746.
- **Zenodo.** The first fetch timed out at 05:13:44 and the retry succeeded at 05:13:53. The files are restricted, so only the record description was read.
- **TrueSkill PDF.** Downloaded, but text extraction failed because pdftotext is not installed. I did not install system packages, to keep to "do not change other files". The MSR project page was read instead.
- `--find` on arXiv HTML sometimes matched the table of contents, so explicit `--start` offsets were used.
- Crossref, DataCite and OpenReview worked without errors.

## 7. Risks not ruled out by the searches

- A very recent paper indexed only by OpenAlex or Semantic Scholar (both unavailable) could overlap.
- The full argument of "Absorbing Exclusion" is unread, and it may already discuss learning participants.
- Economics sources (Pallais, DKS, Erdem-Keane) were checked at metadata level only.
- The arXiv HTML search over abstracts depends on exact phrasing; zero-hit queries (F1, F2, F5, F8, F9, h5, h6, h9, h13, h14, h16) are not evidence of absence.
