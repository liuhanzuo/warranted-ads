# SEARCH_LOG — InsightPro ideate run 2026-12-18 (warranty / performance-bond bids × MPT)

Run folder: `/home/desynchronize_agent/insightpro_runs/2026-12-18-warranty-bond`
Tools: bundled `web_search.py` (via the wrapper `tools/ws.sh`, which stores the full JSON of every call in `raw/ws_<time>.json`), `insightpro.py`, `library_client.py`; reading receipts in `reading_receipts.jsonl`, cached texts in `reading_cache/`. Background retry queues (`tools/queue.sh`) were used because arXiv and OpenAlex returned HTTP 429 for long stretches; every failed attempt is in `raw/q_*_out.txt`.
Local material (read in full, not via the reading tool): MPT paper text `/scratch/arxiv_2610.22322/paper.txt` and code `/scratch/arxiv_2610.22322/repo` (`economy_engine/auction.py`, `economy_engine/engine.py`, `orchestra/chain_base.py`, `multi_turn_rollout/counterfactual_driver.py`, `counterfactual_collector.py`, `mc_env/mc_recipes.py`). The MPT HTML was also read through the reading tool (receipts: chars 0–24000 and 110000–114038).

**Availability / failures (honest record).**
- arXiv export API: HTTP 429 / 503 on most first attempts throughout the run (04:34–05:xx UTC); queries succeeded only after 1–3 back-offs; some direction queries never succeeded (listed below).
- OpenAlex: HTTP 429 on every attempt from 04:35. At 05:04 the response headers showed `retry-after: 51951` s and `x-ratelimit-remaining: 0` (daily credit for this IP exhausted), so the OpenAlex queue was stopped. **No OpenAlex query succeeded at any point in the run** (survey, cross-check or final search). Replaced by Crossref, DataCite, OpenCitations, arXiv abstract pages and publisher pages. This is a gap, not evidence of absence.
- Semantic Scholar public API (curl): HTTP 429 on both survey searches. A slow background queue (`tools/s2_queue.sh`, 30 s spacing, back-off 60·attempt s; log `raw/s2_queue_out.txt`) later obtained two citation lookups: papers citing MPT (1 paper) and papers citing Gemp et al. (0). The keyword search `warranty bond bidding LLM agents` failed on all 5 attempts (05:08–05:18). Two more lookups succeeded at 05:24–05:25 (citing Chang et al. 2020: 22 papers; citing 《205969》: 6 papers). The citation lookups for 《73986》 and 《411094》 and the search `costly signaling multi-agent reinforcement learning` were still failing (429) when the queue was stopped at 05:28 (see §4, F-17).
- arXiv HTML search page (arxiv.org/search): HTTP 429.
- DBLP search API: blocked by a bot-check page; unusable.
- OpenReview (Economy of Minds, forum Oznkw4Uncb): browser-verification page / API 403. The paper was later found on arXiv (2606.02859) during the cross-check and read there (abstract + HTML Sec. 2.1–2.4); descriptions in the opening-survey notes predate that reading.
- Dellarocas (ACM EC 2003, doi 10.1145/779928.779930): publisher page 403; Crossref record has no abstract; the Semantic Scholar record (fetched 05:20) says the abstract is elided by the publisher. Only the title is known. Same for Kim & Akella (AIAA SciTech 2026, doi 10.2514/6.2026-0110): publisher page 403.
- Order deviation: because the opening-survey queries were stuck in back-off, the InsightPro domain search was started at 04:44 while the remaining survey queries were still queued. The survey conclusions below were written before the core problem was fixed.

---

## 1. Opening survey (web search 1 of 3)

| # | Source | Sort | Query | Result |
|---|---|---|---|---|
| S2-1 | arXiv | newest first | `LLM agents auction bidding` | OK, 25 hits. Key: Gemp et al. *Decentralized LLM Workflows via Sequential Auctions* (2610.22201, 2026-10-15); Sheng & Guo AffMyerson (2610.14646); Inference Auctions (2609.40070); Engineering Simplicity (2609.36365); Bazaar benchmark (2608.00102); SidConArena; Cattle Trade. |
| S2-2 | arXiv | newest first | `multi-agent LLM mechanism design incentive` | 429 ×5, OK at 04:44 (16 hits): Explanatory Equilibrium (2604.09917); IEMAS (2603.17302); MAS as principal–agent problems (2601.23211); Institutional AI (2601.11369); Drivers of LLM consensus (2610.20200). |
| S2-3 | OpenAlex | relevance | `survey large language model multi-agent systems economic mechanism design` | 429 |
| S2-4 | Crossref | relevance | `survey LLM multi-agent coordination incentives` | OK, noisy (AgentNet reviews, SSRN items). |
| S2-5 | Semantic Scholar (curl) | relevance | `survey economics of LLM agents markets mechanism design` | 429 |
| S2-6 | DataCite | relevance | `agent economy survey LLM markets` | 0 hits |
| S2-7 | arXiv | relevance | `survey agentic economy` (survey query) | 429, 503, 429, OK at 04:51: *An Economy of AI Agents* (2509.01063, survey chapter); *From Economic Agents to Agentic Economies* (2608.06020, survey + blueprint). |
| S2-8 | arXiv HTML search | newest first | `LLM agents mechanism design incentive` | 429 |
| S2-9..13 | Crossref | relevance | security bids; warranties; Che–Kim comment; limited liability / broke winners; surety bonds | OK: DeMarzo–Kremer–Skrzypacz AER 2005; Grossman JLE 1981; Che & Kim AER 2010; Zheng JET 2001; *Limited liability and high bids in English auctions* (BEJTE 2018). Surety-bond query returned only practitioner notes. |
| S2-14 | Semantic Scholar (curl) | relevance, 2025–2026 | `LLM multi-agent incentive mechanism design` | 429 |
| S2-15 | arXiv | newest first | `agent market credit assignment bucket brigade` | 0 hits (all-terms AND too strict) |
| S2-16 | OpenAlex (queue) | relevance | `warranty signaling quality separating equilibrium`; `survey large language model based multi-agent systems`; `decentralized reinforcement learning auction society of agents` | 429 on all 4 attempts each |

Sources covered: arXiv (3 successful groups, 2 newest-first), Crossref (6 groups), DataCite (1). OpenAlex and Semantic Scholar failed.

**What the frontier looks like (as read).**
- *Strongest recent methods.* (a) MPT (2610.22322): jointly trains action policies and bidding of separate LLM agents; bid = priority + revenue share; bids learned from counterfactual branches with Bradley–Terry; beats monolithic RL and fixed coordination strategies. (b) Gemp et al. (2610.22201): self-interested LLM agents in a sequential spot market with cash 1st-price / 2nd-price / credit-conserving Vickrey bids; frozen LLMs, learned MLP valuation + shading; shows imperfect competition sustains margins and monopsony collapses markets. (c) AgentLance (2608.23867, found via Gemp's related work): repeated labor market with private costs, an allocator that estimates success from public reputation records, VCG-style payments, subcontracting. (d) SALE (2602.02751): strategy auctions with cost–value scoring.
- *Open problems under discussion.* Misaligned incentives / scheming of LLM agents framed as principal–agent problems (2601.23211); cheap-talk reasoning vs. auditable claims (2604.09917); miscalibrated self-estimates of success and cost (cited by Gemp as Fradkin & Krishnan 2026, MarketBench 2604.23897; AgentLance lists "inaccurate cost self-estimation" as a market failure); market failures under thin competition (Gemp); counterfactual requirements for bid learning (MPT limitation 2).
- *Claimed solved.* Basic feasibility of decentralized LLM markets (Gemp, AgentLance, MPT); truthful cost reporting under VCG-type payments with an allocator that estimates quality (AgentLance, IEMAS); price-of-anarchy bounds for first-price agentic markets (Trivedi et al. 2610.20587).
- *Not seen in the survey.* Any LLM-swarm mechanism where the bid carries a failure-contingent component (warranty, bond, loss sharing), or an analysis of MPT-style share bids as limited-liability securities.

---

## 2. InsightPro exploration (API calls, all succeeded)

Domain search (semantic, `insightpro.py domains`):
1. Q = "LLM agent swarm bidding auction for turn allocation, revenue-share credit assignment, warranty or performance bond as costly signal of capability, mixed-motive incentive alignment in multi-agent reinforcement learning" → `learning-auctions-pricing` (1.000), `rlvr-reasoning` (0.879), `agentic-rl` (0.780), `cooperation-norms` (0.690), `preference-reward-alignment`, `multi-agent-coordination` (0.674), `coop-marl` (0.630).
2. Q = "costly signaling and adverse selection … warranties and bonds … learning agents" → `learning-auctions-pricing` (1.000), `stackelberg-commitment-design` (0.826), `online-resource-allocation`, `constrained-learning`.
3. Q = "mixed-motive multi-agent reinforcement learning social dilemmas incentives" → `cooperation-norms`, `coop-marl`.
4. Q = "multi-agent credit assignment counterfactual" → `multi-agent-coordination`, `counterfactual-recourse`, `coop-marl`.
`names mechanism incentive contract game marl signaling` → no name match.

**Choice:** main domain `learning-auctions-pricing` (top on both mechanism-level queries; it holds the problems on strategic participants in online selection and the insights on verification penalties and performance-contingent payment). Cross-domain: `cooperation-norms` (mixed motives), `multi-agent-coordination` (LLM-MAS RL credit), `coalition-formation-hedonic-games` (environment-enforced contracts), `agentic-rl` (auction routing, SALE). Rejected as main: `rlvr-reasoning` (token-level RL, off-target), `stackelberg-commitment-design` (security games and Bayesian persuasion dominate; only contracts/elicitation parts are relevant).

Domain pages read: `domain learning-auctions-pricing`, `domain multi-agent-coordination`, `domain stackelberg-commitment-design` (top 8 insights + top 8 problems each; files `raw/ip_dom_*.txt`).

Semantic entry searches (files `raw/ip_sem*.txt`):
- in-domain `learning-auctions-pricing`, `multi-agent-coordination`, `agentic-rl`: "LLM agents bid for the right to act … overbid or misreport" → P0363, P0354, P0217, I0403, I0376, I0397, P0351; MAC-P0037, P0131, I0072; agentic-rl-P0051, I0108.
- global problems: "decide who acts from self-reported willingness … unverifiable, miscalibrated or inflated" → stackelberg P0129, P0075, learning-auctions-pricing P0123, P0217 …
- problems in `coop-marl`, `cooperation-norms`, `stackelberg-commitment-design`: "self-interested learning agents with private information and local rewards …" → cooperation-norms P0090, P0033, P0008; coop-marl P0136; stackelberg P0028, P0049.
- in-domain: "winner may fail to deliver; payments contingent on verified outcome or penalties" → P0363, I0088, I0408, I0307, P0350, I0397, I0414.
- insights: "binding contracts … transfers contingent on verifiable outcomes … MARL" → coalition-formation-hedonic-games-I0049, cooperation-norms-I0053, I0045.
- "LLM overconfidence in own success" → llm-uncertainty-calibration P0028, P0019 … (background only).
- "counterfactual credit assignment requires resets …" → adaptive-rl-P0039, multi-agent-coordination-P0146.
- "market-based credit assignment / buying and selling the right to act" → no bucket-brigade entry; only generic market insights.
- "limited liability … bonds restore efficient selection" → only learning-auctions-pricing-P0127 and unrelated auction entries.
Lexical searches (`raw/ip_lex1.txt`): `warranty`, `limited liability`, `bucket brigade` → **no entries**; `performance bond`, `deposit`, `costly signal`, `separating equilibrium`, `adverse selection` → only unrelated entries; `staking`/`slashing` → blockchain consensus only; `collateral` → investment-network collateral (stackelberg I0130).

Entries read in full (`entry`, with member evidence): learning-auctions-pricing **P0123**, **P0363**, **P0127**, **I0307**, **I0088**, **I0397**, **I0414**; multi-agent-coordination **P0101**, **P0146**; cooperation-norms **P0090**, **P0033**; coalition-formation-hedonic-games **I0049**; agentic-rl **I0108**.
Also read: learning-auctions-pricing **I0408** (`raw/ip_lap_I0408.txt`). Paper records read (`papers`): 《411094》 Optimal Mechanism in a Dynamic Stochastic Knapsack Environment; 《206384》 FairTune Market: A Fair and Trustworthy Marketplace for Fine-Tuned LLMs via Posted-Price & Proper-Scoring Mechanisms; 《205969》 Test-Time Compute Games; 《73986》 Multi-armed Bandit Problems with Strategic Arms; 《189137》 Shapley-Coop: Credit Assignment for Emergent Cooperation in Self-Interested LLM Agents; 《98545》 CoopEval: Benchmarking Cooperation-Sustaining Mechanisms and LLM Agents in Social Dilemmas; 《456712》 Learning to Resolve Alliance Dilemmas in Many-Player Zero-Sum Games; 《102543》 Scaling Small Agents Through Strategy Auctions; 《458535》 Truthful Reverse Auctions for Adaptive Selection via Contextual Multi-Armed Bandits (`raw/ip_papers1.txt`, `raw/ip_papers2.txt`). Library coverage check: MPT (2610.22322), Gemp et al. (2610.22201) and Chang et al. (2007.02382) are **not** in the library (by-arxiv 404).

Candidates considered (decisions in §5).

---

## 3. Cross-check of library entries against the web (web search 2 of 3)

(Filled per entry; see also `IDEAS.json → novelty_check.library_web_crosscheck`.)

Queries run for the cross-check (04:52–05:08 UTC; full JSON in `raw/ws_*.json`):

| # | Source | Sort | Query | Result |
|---|---|---|---|---|
| C-1 | arXiv | newest first | `multi-agent LLM reinforcement learning credit assignment` | 97 hits. Newest: rollout-free reattribution for early-turn credit (2612.28717, 2026-12-17), MobiWeaver (2612.24434). None uses markets or bids. |
| C-2 | arXiv | newest first | `strategic arms bandit truthful mechanism` | 7 hits. MESHA, strategic linear bandits with mechanism-enforced elimination (2607.14706, 2026-07-16); older crowdsensing / procurement bandit mechanisms. |
| C-3 | arXiv | newest first | `abs:warranty AND abs:agents` | First as an unquoted line: argument parse error (rc=2), not a search. Re-queued; 4× HTTP 429 (04:56–05:04). Succeeded only in the final search (F-6). |
| C-4 | Crossref | relevance | `market-based multirobot coordination TraderBots penalty task failure` | Dias et al. market-based multirobot coordination surveys (2005–2006). Penalties for failed robot tasks exist, but no learned bidders and no share-based credit. |
| C-5 | Crossref | relevance | `royalty auction adverse selection limited liability contingent payment` | SSRN contract-theory papers (2025–2026); Dellarocas ACM EC 2003 (title only, see header); contingent-payment procurement auction (EJOR 2013). |
| C-6 | Crossref | relevance | `limited liability and mechanism design in procurement`; `auctions with a profit sharing contract`; `leveled commitment contracts decommitment penalty`; `wild bids gambling for resurrection procurement contracts` | Burguet–Ganuza–Hauk GEB 2012; Abhishek–Hajek–Williams GEB 2013; Sandholm–Lesser (GEB 2001, AIJ 2002); Calveras–Ganuza–Hauk 2004. |
| C-7 | DataCite | relevance | `warranty multi-agent`; `staking LLM agents`; `bond auction reinforcement learning agents`; `costly signaling reinforcement learning` | Mostly junk. `staking LLM agents` → Zenodo "Skin in the Game or Expensive Theater? Budget-Matched Verification Institutions for Autonomous Agent Economies" (2026; read: staking on verification verdicts, AI-generated manuscript, no bidding). Bond query: 0 hits. |
| C-8 | Crossref / DataCite | relevance | `escrow staking autonomous AI agents task marketplace`; `agent stake deposit task claim multi-agent`; `auctions with contingent payments overview` | Nothing relevant; Skrzypacz IJIO 2013 overview (not read). |
| C-9 | OpenCitations | forward citations | Che & Kim 2010 (46 citing works); Abhishek–Hajek–Williams 2013 (16) | 25 most recent resolved via Crossref: all economics (security-bid experiments, royalty auctions, "Rent extraction with securities plus cash", JoF 2021). No ML/LLM-agent application. OpenCitations returns [] for arXiv DOIs. |
| C-10 | Semantic Scholar (curl) | citations | papers citing MPT 2610.22322; papers citing Gemp et al. 2610.22201 | MPT: 1 (2611.30185, reward hacking spreads in agent swarms; abstract read). Gemp: 0. |
| C-11 | arXiv | newest first | `staking slashing agents` | 4 hits: BE-CTDE (2610.34121, 2026-10-25); Inter-Agent Trust Models (2511.03434, 2025-11-05); Trustless Verification (2507.00631, v9); PoS staking design (2405.14617). |
| C-12 | arXiv | relevance / newest first | `abs:"performance bond" AND abs:"auction"`; `costly signaling multi-agent reinforcement learning`; `abs:"self-orchestration" AND abs:"agents"` | 0 hits; 18 hits, none on signaling; 7 hits incl. MPT and Economy of Minds (2606.02859, 2026-06-01). |
| C-13 | DBLP | — | (planned venue check for EC/AAMAS) | Blocked by bot-check page. |
| C-14 | OpenAlex | — | (planned forward citations of Che & Kim and DKS) | Unavailable (daily credit exhausted). Replaced by OpenCitations (C-9). |

Per-entry cross-check:

- **learning-auctions-pricing-P0123** (core problem; online selection with strategic participants).
  - *Web found:* the problem is still active in 2026. Examples: MESHA (2607.14706, 2026-07-16); truthful reverse auctions with contextual bandits for LLM selection (2602.14476, AAMAS 2026; also in the library as 《458535》); AgentLance VCG-style payments with reputation (2608.23867); IEMAS VCG matching (2603.17302, 2026-03-18).
  - *Agree?* Agree. Recent solutions rely on a central learner/allocator that estimates quality, or on exclusion.
  - *Change to the idea:* the problem is narrowed to private success probability under share-based settlement with a ledger-only platform, where a central quality estimator is not available.
- **learning-auctions-pricing-P0363** (private capability, stochastic evaluation → adverse selection in LLM model markets).
  - *Web found:* three sources point the same way. Gemp et al. call off-the-shelf LLMs "notoriously miscalibrated judges of their own success probabilities and token costs" (citing Fradkin & Krishnan 2026). AgentLance diagnoses inaccurate *cost* self-estimation. AI-Work (2512.04988, 2025-12-04) studies adverse selection in AI labour markets descriptively.
  - *Agree?* Agree.
  - *Change:* WBB settles claims ex post against the verifier instead of trusting ex-ante self-assessment.
- **learning-auctions-pricing-I0307** (《411094》 Optimal Mechanism in a Dynamic Stochastic Knapsack Environment; post-allocation verification + penalties).
  - *Web found:* the abstract confirms an "essential penalty scheme" for incentive compatibility. Slashing after verification appears in agent protocols (2507.00631) and in MARL (2610.34121). Forward citations were not obtained (S2 429; OpenAlex unavailable).
  - *Agree?* Agree, including the observability condition.
  - *Change:* WBB is restricted to tasks with verifier events; deep research gets only an answer-level warranty.
- **learning-auctions-pricing-I0088** (《73986》 Multi-armed Bandit Problems with Strategic Arms; monotone selection, critical payments, exclusion).
  - *Web found:* the abstract was read; MESHA (2026) still uses elimination (grim trigger).
  - *Agree?* Agree, but exclusion is too harsh for learners whose capability changes during training.
  - *Change:* use graded, bid-proportional forfeits instead of exclusion.
- **learning-auctions-pricing-I0397** (《206384》 FairTune Market: A Fair and Trustworthy Marketplace for Fine-Tuned LLMs via Posted-Price & Proper-Scoring Mechanisms).
  - *Web found:* the Crossref title search (05:13) did not find it; no other web copy was found.
  - *Agree?* Unverified outside the library.
  - *Change:* used only as an in-library analogue, not as evidence.
- **learning-auctions-pricing-I0414** (《205969》 Test-Time Compute Games; payment relative to the runner-up).
  - *Web found:* the abstract confirms a reverse second-price auction for LLM services. Forward citations were not obtained.
  - *Agree?* Agree.
  - *Change:* kept only as the forfeit-routing ablation.
- **coalition-formation-hedonic-games-I0049** (《456712》 Learning to Resolve Alliance Dilemmas in Many-Player Zero-Sum Games; environment-enforced contracts).
  - *Web found:* abstract read. 2025–2026 agent protocols (2507.00631, 2512.08737, 2511.03434) and BE-CTDE implement enforcement through stake and slashing.
  - *Agree?* Agree.
  - *Change:* the platform enforces exactly one contract (the bond), so it stays ledger-only.
- **cooperation-norms-P0090** (《189137》 Shapley-Coop: Credit Assignment for Emergent Cooperation in Self-Interested LLM Agents; 《98545》 CoopEval: Benchmarking Cooperation-Sustaining Mechanisms and LLM Agents in Social Dilemmas).
  - *Web found:* Shapley-Coop abstract read (Shapley-based pricing and negotiation).
  - *Agree?* Agree.
  - *Change:* commitment is realised as a bonded bid rather than negotiated transfers.
- **agentic-rl-I0108** (《102543》 Scaling Small Agents Through Strategy Auctions).
  - *Web found:* abstract read. Gemp et al. and AgentLance are later market-routing work.
  - *Agree?* Agree.
  - *Change:* none needed; SALE scores bids centrally, while WBB avoids central scoring.
- **learning-auctions-pricing-P0127** (bid learning under censored feedback).
  - *Web found:* no new web work specific to share-based bids (the S2 search failed).
  - *Change:* censoring is kept as an explicit failure condition and mitigation.
- **multi-agent-coordination-P0146** (team-level reward hides individual contributions).
  - *Web found:* recent credit-assignment papers (C-1) use reattribution or set interventions (CASI 2610.20293); none use market settlement.
  - *Change:* forfeits are an agent-specific failure signal; this is a hypothesis to test.

**Library vs. web.** Both agree that payment contingent on verified outcomes helps against misreporting. The web adds the closest systems, which are not in the library: MPT, Gemp et al., Economy of Minds, AgentLance and the staking protocols. None of them contradicts a library entry.

---

## 4. Final search before finalizing (web search 3 of 3)

Run 05:07–05:21 UTC, after the core problem, mechanism and closest work were fixed. Phrasings were varied deliberately: auction theory, marketing, procurement, finance/insurance, MAS contracting and ML. Full JSON is in `raw/ws_*.json`; queue logs are `raw/q_arx3_out.txt` and `raw/q_arx4_out.txt`.

| # | Source | Sort | Query | Candidates | Judgment |
|---|---|---|---|---|---|
| F-1 | arXiv | newest first | `abs:"revenue share" AND abs:"bid" AND abs:"agents"` | 0 hits | No share-bid agent paper with bonds (weak evidence: exact terms). |
| F-2 | arXiv | relevance | `abs:"warranty" AND abs:"auction"` (auction theory) | 0 | Warranty auctions are not on arXiv; the journal literature was covered via Crossref. |
| F-3 | arXiv | relevance | `abs:"contingent payments" AND abs:"auction"`; `abs:"security-bid"` | 0; 2 (SMRA welfare 1510.00295; log-supermodularity / single-crossing note 2611.38103, 2026-11-27) | No ML use of contingent-payment auctions; the single-crossing note is pure math. |
| F-4 | arXiv | relevance | `abs:"limited liability" AND abs:"auction"` | 0 | — |
| F-5 | arXiv | newest first | `abs:"bucket brigade"` | 38 hits: mostly quantum RAM; "Pass the Bucket" robot load balancing (2608.27085); OR bucket brigades (2604.17127) | No recent bucket-brigade credit-assignment work. |
| F-6 | arXiv | newest first | `abs:"warranty" AND abs:"agents"` (after 4× 429) | 5 hits; relevant: "Insurance of Agentic AI" (2606.05449, 2026-06-03; abstract read) | Insurance products for agent risk; no mechanism or learning. |
| F-7 | arXiv | newest first | `abs:"collateral" AND abs:"LLM agents"`; `abs:"skin in the game" AND abs:"agents"` (finance phrasing) | "Insured Agents" (2512.08737, 2025-12-09; abstract read); skin in the game: 2 irrelevant | Stake-backed agent identities. No turn auctions or bid-linked bonds. |
| F-8 | arXiv | newest first | `abs:"counterfactual" AND abs:"bidding" AND abs:"LLM"` | 1 (CABAL, collusive bidding in peer review, 2609.05227) | Nothing replaces counterfactual bid training. |
| F-9 | arXiv | newest first | `abs:"adverse selection" AND abs:"LLM agents"`; `abs:"agent swarm" AND abs:"bidding"`; `abs:"credit assignment" AND abs:"auction" AND abs:"agents"`; `abs:"bond" AND abs:"multi-agent reinforcement learning"`; `abs:"limited liability" AND abs:"learning"` | AI-Work (2512.04988); MPT only; Economy of Minds + CASI (2610.20293) + 2018 ad-impression MARL; financial-trading simulation; expert incentives (2508.10170) + ETHOS governance (2412.17114) | No overlap with the core contribution. |
| F-10 | Crossref | relevance | `money-back guarantee signaling quality` (marketing) | Moorthy & Srinivasan, Marketing Science 1995 (abstract read) | Source of the signaling logic; consumer goods only. |
| F-11 | Crossref | relevance | `performance bonds procurement auctions default efficient selection` (procurement) | Empirical procurement papers | Nothing on learning agents. |
| F-12 | Crossref | relevance | `decommitment penalty learning agents task allocation` (MAS contracting) | Abdallah & Lesser AAMAS 2006; Kim & Akella AIAA SciTech 2026 (title only, page 403) | Kim & Akella unread → unresolved risk. |
| F-13 | Crossref | relevance | `feedback-contingent fees auction marketplaces adverse selection moral hazard` (platform fees); `outcome-contingent payment task allocation auction agents penalty failure` | Dellarocas ACM EC 2003 (title only; S2 record: abstract elided; closed access); Kim & Akella again; EJOR 2013 contingent-payment procurement; SSRN 2023 outcome-contingent transfers | Outcome-contingent fees against adverse selection exist for human marketplaces. Dellarocas unread → unresolved risk. |
| F-14 | Crossref | relevance | `FairTune Market fine-tuned LLMs posted-price proper scoring` | Not found | Library-only paper. |
| F-15 | DataCite | relevance | `revenue sharing bids reinforcement learning agents warranty` | 0 | — |
| F-16 | Semantic Scholar (curl) | relevance | `warranty bond bidding LLM agents` | HTTP 429 on all 5 attempts (05:08–05:18) | **Not searched** (gap). |
| F-17 | Semantic Scholar (curl) | citations | papers citing Chang et al. 2007.02382; citing 《205969》 Test-Time Compute Games; citing 《73986》 and 《411094》; search `costly signaling multi-agent reinforcement learning` | Chang et al.: 22 citing papers (05:24). Includes Gemp et al., PoA of first-price agentic markets (2610.20587), "Pandora's AI Model Routing Box" (2608.20316; abstract read: Pandora's Bidder, where specialists decide whether to pay for self-assessment before claiming a query at a posted price), "Market-based Architectures in RL and Beyond" (2503.05828, AAMAS 2025; abstract read), "Mechanism-Based Intelligence" (2512.20688; abstract read: differentiable Groves-form price mechanism). 《205969》: 6 citing papers (Inference Auctions 2609.40070, token-billing audits, PoA). 《73986》, 《411094》 and the keyword search: HTTP 429, queue stopped at 05:28. | No citing paper adds failure-contingent bonds or share-based bids. Pandora's Bidder is the nearest on costly self-assessment; it is cash/posted-price and has no warranty. The 《73986》 / 《411094》 citations and the S2 keyword search are **not checked** (gap). |
| F-18 | OpenAlex | — | planned: `warranty signaling auction adverse selection`; `royalty bids limited liability` | Unavailable (daily credit exhausted, `retry-after` 51951 s) | **Not searched** (gap); Crossref / DataCite / OpenCitations used instead. |
| F-19 | InsightPro semantic | meaning | "bid-proportional bond forfeited without verifiable progress"; "revenue-share bids with limited liability"; "agents trained on own payoffs in an internal market" (`raw/ip_sem_final*.txt`) | learning-auctions-pricing P0328, P0217, I0408, I0397 … | The library and the web point to the same family of remedies; the web work is closer to the core contribution. |

**Sources covered in the final search:** arXiv (9 groups, mostly newest-first), Crossref (5), DataCite (1), Semantic Scholar (2 groups: keyword search failed; citation lookups partly succeeded), InsightPro (1). OpenAlex was unavailable.

**Conclusion of the final search.** No paper was found that (a) links a failure-contingent bond to the bid in a sequential share-based turn auction, (b) analyses capability sorting under limited liability for learned LLM bidders, or (c) replaces MPT's counterfactual bid training. Because of the gaps (OpenAlex, most Semantic Scholar calls, the closed-access Dellarocas 2003 and Kim & Akella 2026), the novelty verdict stays **conditional**.

---

## 5. Candidate decisions

| Candidate | Description | Closest work | Decision and reason |
|---|---|---|---|
| A — Warranty-Backed Bids (WBB) | Bid-linked bond `kappa*b` forfeited without own verifiable progress within `k` turns; own-payoff factual bid learning | MPT; Economy of Minds; Trustless Verification 2507.00631; Che & Kim 2010 | **Chosen (Top1).** Answers the question directly; sharp anti-sorting prediction; clean flat-rent control; may remove MPT's counterfactual requirement. |
| B — Answer money-back guarantee | Warranty only on the final answer in deep research (refund if the judge rejects) | Calibrated-abstention / confidence-penalty RL (known direction); MPT deep-research setting | Dropped as a separate idea: narrower, and overlaps known confidence-penalty work. Kept as the deep-research variant of A. |
| C — Warranty menu (screening) | Agents choose among contracts (window `k`, warranty level `w`) and the choice reveals type | Classical screening / menu-of-contracts theory | Deferred extension: adds a design dimension before the basic effect is shown. |
| D — Displacement refund | Forfeits paid to the displaced runner-up | 《205969》 Test-Time Compute Games (runner-up-relative payment) | Merged into A as the forfeit-routing ablation. |
| E — Bonded public claims | Bonds on statements on the public channel (costly talk vs cheap talk) | Explanatory Equilibrium 2604.09917; staking protocols | Deferred: claims on the channel are harder to verify than environment progress; extension of A. |

---

## 6. Reading depth (what was actually read)

| Work | How it was read | Ranges / sections |
|---|---|---|
| MPT 2610.22322 | Local full text + code; reading tool on arXiv HTML | All sections locally; reading-tool chars 0–24000 and 110000–114038 of 114038 |
| Gemp et al. 2610.22201 | Reading tool, arXiv HTML | 0–22466 (Sec. 1–3.5, start of Sec. 4) and 38500–45000 (end of Sec. 5, Sec. 6–7) of 84254 |
| Economy of Minds 2606.02859 | Reading tool, arXiv abs + HTML | abstract; HTML 0–2000 and 12000–21000 (Sec. 2.1–2.4) of 121915 |
| AgentLance 2608.23867 | Reading tool, arXiv abs + HTML | abstract; HTML 0–3000 and 10000–18500 (Sec. 3) of 68902 |
| Trustless Verification 2507.00631 | Reading tool, arXiv abs + HTML | abstract; HTML 0–9000 (Sec. 1–3) of 25329 |
| Che & Kim 2010 (AER) | Reading tool, AEA page | Abstract only |
| Moorthy & Srinivasan 1995 | Reading tool, Crossref API | Abstract only |
| Zenodo "Skin in the Game or Expensive Theater?" | Reading tool | Record page (abstract) |
| Abstract pages (reading tool) | arXiv abs | 2604.09917, 2603.17302, 2601.23211, 2402.14269, 2601.21839, 2602.02751, 1102.3195, 2509.01063, 2608.06020, 2607.14706, 2612.28717, 2007.02382, 2003.00799, 2509.10147, 2610.20587, 2611.30185, 2511.03434, 2610.34121, 2512.08737, 2606.05449, 2512.04988, 2412.17114, 1706.09060, 2506.07388, 2602.14476 |
| Dellarocas 2003; Kim & Akella 2026 | Title only | Crossref / S2 records; abstract elided, publisher pages 403 |
| Burguet et al. 2012; Zheng 2001; Calveras et al. 2004; Grossman 1981; DKS 2005; Abhishek et al. 2013 (journal); Sandholm–Lesser; Skrzypacz 2013 | Crossref metadata (title, venue, DOI) only; Abhishek et al. also via the arXiv abstract | Not read beyond metadata; cited only for well-known headline results |
| 《206384》 FairTune | InsightPro structured record only | No web copy found |

All reading-tool calls have receipts in `reading_receipts.jsonl` (cached texts in `reading_cache/`).
