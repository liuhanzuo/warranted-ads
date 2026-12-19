# SEARCH_LOG — InsightPro ideate run 2026-12-18 (budget pacing / reserve prices x MPT)

Run folder: `/home/desynchronize_agent/insightpro_runs/2026-12-18-budget-pacing`.
Raw outputs of every web query are in `search/<label>.txt` (JSON from `web_search.py`) or `search/<label>.html` (arXiv website fallback); a timestamped index is in `search/query_log.tsv`. InsightPro outputs are in `insightpro/`. Reading records written by `web_search.py` (`INSIGHTPRO_READING_OUT`) are `reading_receipts.jsonl`, `web_requests.jsonl` and `reading_cache/`.
Background material read locally (provided by the user, read-only): MPT paper text `/scratch/arxiv_2610.22322/paper.txt` (Sections 1-5, App. A excerpt, B.1, D, prompts) and code (`src/economy_engine/auction.py`, `engine.py`, `src/agent_system/agent/orchestra/chain_base.py`, `src/agent_system/multi_turn_rollout/counterfactual_driver.py`, parts of `counterfactual_collector.py`, header of `scripts/train_mc_mpt.sh`).

## Tool status and failures (honest record)

- **OpenAlex**: HTTP 429 on every attempt (04:36, 04:39, 04:58, 05:01, 05:09 UTC). No OpenAlex result was obtained in this run. Replaced by Crossref and DataCite (DataCite indexes arXiv DOIs).
- **Semantic Scholar** (direct curl and as `citing` fallback): HTTP 429. **`web_search.py citing` therefore failed** (OpenAlex and Semantic Scholar both 429), so no forward-citation index lookups were possible for MPT, Chang et al. 2020, Karma auctions or Economy of Minds. Substitute: arXiv newest-first keyword searches on each paper's core claims (listed below). This is weaker than a citation index and is recorded as an unresolved risk.
- **arXiv export API** (`web_search.py --source arxiv`): HTTP 429 at 04:36, 04:37, 04:51, 04:57, 05:04; worked at 04:47 and 05:09-05:10. When it failed I used the **arXiv website search** (`https://arxiv.org/search/?...&order=-announced_date_first`, i.e. newest first) through a small parser `tools_local/axhtml.py` (raw HTML kept). The website search also returned 429 twice (04:39). arXiv website search requires every token to match, so several zero-result queries were re-run with fewer/singular terms; zero results are not evidence of novelty.
- SSRN abstract page: HTTP 403 (paper "Revenue sharing agreements and hold-up problems in joint projects"); only its Crossref metadata was seen.
- InsightPro API: always available.

## 1. Domain choice (InsightPro semantic domain search)

Queries (`insightpro.py domains`):
1. "decentralized LLM agent swarm where agents bid in sealed-bid auctions for turns, bids are revenue shares, rewards propagated backward along chain of acting agents, training bidding policies with budget pacing and reserve prices to align individual incentives with team goal" -> top: learning-auctions-pricing (1.000), preference-reward-alignment (0.795), rlvr-reasoning (0.773), cooperation-norms (0.751), agentic-rl (0.747), coop-marl (0.708), multi-robot-task-allocation, latent-model-generalization, multi-agent-coordination (0.631), intent-inference. (`insightpro/domains_q1.txt`)
2. "budget-constrained bidding and budget pacing with reserve prices to align selfish learning agents with collective objective in mixed-motive multi-agent reinforcement learning" -> learning-auctions-pricing, online-resource-allocation, coop-marl, constrained-learning, ... (`domains_q2.txt`)
3. "incentive design and mechanism design for learning agents: reward transfers, contracts, payments ..." -> constrained-learning, intent-inference, reward-shaping-credit, stackelberg-commitment-design, cooperation-norms, learning-auctions-pricing (`domains_q3.txt`)
4. `names mechanism incentive market economic contract` -> no name match.

Domains read: `domain learning-auctions-pricing` (top 8 insights + top 8 problems), `domain multi-agent-coordination` (overview), plus targeted semantic searches in cooperation-norms, coop-marl, constrained-learning, stackelberg-commitment-design.

**Choice.** Main domain: **multi-agent-coordination** (LLM multi-agent collaboration). Reason: the problem to be solved is training LLM swarms (credit assignment and incentive alignment under sequential turn-taking, `multi-agent-coordination-P0146`), and the closest library paper to MPT (Economy of Minds, 《202368》) is filed there. Cross-domain sources: **learning-auctions-pricing** (ranked first by meaning; supplies autobidding, budget pacing, reserve prices, karma pacing), **constrained-learning** (Lagrangian pacing of cumulative constraints), **cooperation-norms** (mixed-motive misalignment, `P0033`).

## 2. Opening survey (web search 1 of 3)

Note on ordering: arXiv/OpenAlex rate limits made me interleave; the first InsightPro call after `stats` was the domain search at about 04:40 UTC, by which time the opening queries s1c-s1p below had run. s1q (arXiv API, 04:47) was run after the first InsightPro calls but is still a frontier-survey query.

| Label | Source / sort | Query | Result |
|---|---|---|---|
| s1_arxiv_pacing_date | arXiv API, date | budget pacing autobidding reinforcement learning | 429 |
| s1b_openalex_pacing | OpenAlex | budget pacing autobidding | 429 |
| s1c_crossref_pacing | Crossref, relevance | budget pacing autobidding | 12 hits: Strategic Budget Selection in a Competitive Autobidding World (STOC 2024); Pacing Algorithms for Budget Management (CUP chapter 2026); Platform Competition in the Autobidding World (WWW 2026); Smart Fast Finish (DoorDash pacing 2026) |
| s1d_arxiv_pacing_date | arXiv API, date | budget pacing bidding | 429 |
| s1e_datacite_pacing | DataCite, relevance | budget pacing auction learning | arXiv 2608.28199 GRPO autobidders; 2607.24779 HOBA; 2605.27811 constrained auto-bidding via generative response modeling; 2505.02796 plan-driven bidding with budgets; 2306.09437 auctions when algorithms learn to bid; 2205.08674 budget pacing regret without convergence |
| s1f_arxivweb_pacing_date | arXiv website, newest first | budget pacing bidding reinforcement learning | 2608.28199 (Aug 2026), 2607.24779 (Jun 2026), 2510.19357 Autobidding Arena |
| s1g_arxivweb_llm_agents_auction_date | arXiv website, newest first | LLM agents auction bidding multi-agent coordination | 2610.41044 decentralized LLM teams (perimeter defense) |
| s1h_arxivweb_economy_minds | arXiv website, newest first | economy of minds agents | 2610.32190 Markets of Minds (Oct 2026); 2606.02859 Economy of Minds (v Oct 2026); 2606.09039 |
| s1i / s1j | arXiv website | LLM multi-agent auction; auto-bidding survey | 429 |
| s1k_openalex_llm_auction | OpenAlex | large language model agents auction coordination | 429 |
| s1l_crossref_autobid_survey | Crossref (survey query) | auto-bidding online advertising survey | MARL auto-bidding (2025), robust auto-bidding (KDD 2024), RoI-constrained IC vulnerabilities (IJCAI 2024) |
| s1m_datacite_llm_auction | DataCite | language model agents auction | 2612.04366 LLM agents derive or recall equilibria; Agora auction-based task allocation; LLM vs Q-learning bid suppression (Zenodo) |
| s1n_datacite_survey_llm_marl | DataCite (survey query) | survey multi-agent reinforcement learning large language model | mostly noise; a MARL narrative review (Zenodo 2026) |
| s1o_datacite_autobid_survey | DataCite (survey query) | auto-bidding survey | **Auto-bidding and Auctions in Online Advertising: A Survey, arXiv 2408.07685** (abstract read) |
| s1p_crossref_bucket_brigade | Crossref | bucket brigade credit assignment economy agents | Holland's bucket brigade in a production-rule advisory system (CIFEr 2026); rest noise |
| s1q_arxiv_llm_auction_date | arXiv API, date | multi-agent LLM auction bidding | **2610.22201 Decentralized LLM Workflows via Sequential Auctions (Oct 2026)**; 2609.36365 simple mechanism interfaces steer LLM agents; 2608.00102 LLM pricing benchmark; 2603.04455 LLM bidders in HetNet auctions |

Frontier picture (from what was read): (i) autobidding is a mature field (survey 2408.07685) and RL/GRPO autobidders treat budget-constrained bidding as an MDP whose action is a bid or pacing multiplier (2608.28199, abstract read); (ii) multi-agent pacing has fresh negative results: joint no-regret is PPAD-hard for pacing bidders (2610.36666, Oct 2026) and dual descent converges only under own-spend dominance (2611.39388, Nov 2026); (iii) LLM agent economies: Economy of Minds (frozen LLMs, wealth, fixed bids), MPT (trained weights, cooperative bid objective), Gemp et al. (self-interested bidders, monopsony collapse, frozen LLMs), AgentLance (VCG labour market with private costs). Claimed solved: decentralised turn allocation via learned bids works in cooperative swarms (MPT). Open: self-interested settings, monopsony, budget/pacing in agent swarms.

## 3. InsightPro exploration (actual API calls)

- `semantic ... --domain multi-agent-coordination` (credit / dominance) -> `multi-agent-coordination-P0146` (15 papers, read in full with 5 member evidences), P0011, P0164, P0130, I0167 (`sem_mac_credit.txt`, `entry_mac_P0146.txt`).
- `semantic ... --domain multi-agent-coordination` (auctions for the right to act) -> I0097, P0131, I0159 (`sem_mac_auction.txt`). No auction entry in this domain besides the Economy of Minds paper.
- `semantic` all domains (hold-up / transfers) -> cooperation-norms-I0017, cooperation-norms-P0090 (Shapley-Coop), coop-marl-P0136/I0178 (incentive manipulation), cooperation-norms-I0009 (`sem_all_holdup.txt`).
- `semantic ... --domain cooperation-norms` (mixed motives) -> **cooperation-norms-P0033** (25 papers; entry read with 5 members), P0108, I0041, I0027 (`sem_cn_mixed.txt`, `entry_cn_P0033.txt`).
- `semantic ... --domain stackelberg-commitment-design` (hold-up, contracts) -> I0031 (contribution thresholds), P0028 (free riding), I0028 (VCG contracts) (`sem_scd_holdup.txt`).
- `semantic ... --domain learning-auctions-pricing` (pacing equilibrium, dual, reserve) -> P0360 (SPPE hard), I0046, I0338, I0247, P0104, **P0322 + I0359 (Karma pacing)**, I0257, I0291, P0127, I0313, P0328 (`sem_lap_pacing.txt`).
- `semantic` all domains (algorithmic collusion in auctions) -> I0338, P0132, P0207, P0328, P0217, I0388, P0119, I0014, I0173 (`sem_all_collusion.txt`).
- `semantic` all domains (Vickrey society / auctions for the right to act) -> P0215, I0414, P0217, I0291, I0014, I0376 (`sem_all_vickrey_society.txt`).
- `semantic ... --domain constrained-learning` (dual pricing of budgets) -> P0190, **I0085 (101 papers)**, P0009, I0006, I0175, P0106 (`sem_cl_dual.txt`).
- `semantic` (truncated counterfactual branches) -> nothing relevant (`sem_all_cf_branch.txt`).
- Lexical: `search "Vickrey auction decentralized reinforcement learning economic transactions"`, `search "bucket brigade"` -> no lexical match. `library_client.py search "budget pacing" --kind insight --mode all` -> online-resource-allocation-I0023, learning-auctions-pricing-I0247, ...; `search "reserve price" --kind problem --mode all` -> **P0240** (platform can adjust reserves after observing bids), P0119, P0152, P0101.
- Entries read in full: learning-auctions-pricing-I0403, I0046, I0359, P0322, I0165, I0174, P0127, P0360; constrained-learning-I0085, P0190; multi-agent-coordination-P0146; cooperation-norms-P0033.
- Papers read (cards): 《202368》 Economy of Minds (full card incl. boundaries), 《206142》 Market-Based Runtime Resource Allocation for LLM Multi-Agent Systems, 《456204》 To Spend or to Gain (Karma), 《309943》 RLB, 《141531》, 《93326》, 《172383》, 《377836》.
- By arXiv id: 2007.02382 (Chang et al.), 2610.22322 (MPT), 2408.07685 (survey) -> **not in the library** (404). 2606.02859 -> 《202368》.

Candidates considered and decisions:
- C1 **Paced Brigade** (second-price revenue share + reserve + episode budgets + dual-priced counterfactual preferences): kept, developed, chosen.
- C2 Karma Brigade (budget currency paid to the upstream agent, karma-style pacing on spend minus income, from I0359/P0322): rejected as main design. An agent that wins consecutive turns pays itself (needs a burn rule), and two coupled currencies (reward share + karma) make effects hard to attribute. Kept as an ablation idea.
- C3 Re-attribution study only (MPT's 0.2 floor as an implicit reserve; constant-share credit ablation): informative but too narrow alone; folded into C1 as prediction P6.
- C4 Platform-side pacing service (agent reports need; platform multiplies by a pacing multiplier): rejected, the platform would be making decisions, and agents would not learn to pace.
- C5 Storable-votes-style priority tokens decoupled from credit: rejected, it loses MPT's coupling of allocation and credit and does nothing for hold-up.

## 4. Web cross-check after InsightPro (web search 2 of 3)

### 4.1 Item-by-item

| Entry | Library says | Web found (link, date, depth) | Agree? | Change |
|---|---|---|---|---|
| multi-agent-coordination-P0146 (core) | RL for LLM multi-agent collaboration: contributions hard to separate, coupled turn-taking trajectories | arXiv website newest first "multi-agent LLM credit assignment reinforcement" (x1b): 2612.28717 (17 Dec 2026), 2610.29427 (Oct 2026), 2609.28963 (Sep 2026), 2608.24588 (Dec 2026 v): all single-agent multi-turn credit; MPT 2610.22322 (Oct 2026, full text) handles multi-agent credit with bids but cooperatively. Abstract lists only. | Yes, still open for self-interested swarms | Narrowed the problem to turn-taking swarms whose agents post-train on their own ledger income |
| cooperation-norms-P0033 (core) | Mixed-motive misalignment; market incentive mechanisms among techniques | x2 (arXiv website, newest first) "mixed-motive LLM agents reinforcement learning": no directly relevant hit; AgentLance 2608.23867 (Aug 2026, abstract) and Gemp et al. 2610.22201 (Oct 2026, HTML read through Sec. 7) study self-interested LLM markets with frozen LLMs | Yes | Act on pricing rules (reserve, budget) rather than on reward shaping |
| learning-auctions-pricing-P0127 (supporting) | Bidders' learning is hard: discontinuous payoffs, censoring, budgets | F12 (arXiv API, date): Banchio & Skrzypacz 2202.05947 (2022, abstract read): Q-learners tacitly collude (bid low) in first-price, not in second-price. 2610.36666 (Oct 2026, abstract): joint no-regret impossible for pacing bidders | Agree and sharpened | Use second-price clearing; PI-damped dual; slow reserve updates |
| learning-auctions-pricing-I0046 (borrowed) | Budgeted sequential bidding must price remaining budget vs future opportunities | RLB 1701.02490 (WSDM 2017, abstract read via tool) confirms; 2608.28199 (Aug 2026, abstract read) still formulates autobidding as an MDP over bids/pacing multipliers; HOBA 2607.24779 (Jun 2026, listing) | Yes | Bid prompt conditioned on remaining budget/turns; shadow price at branch truncation |
| learning-auctions-pricing-I0359 / P0322 (borrowed) | With a currency of no outside value, pace from spend/income feedback, not fixed-rate spending | 2403.04057 (AAMAS 2025, abstract read); later work found by arXiv newest-first "karma mechanism" (c17): karma for cooperative MAPF 2604.07970 (Apr 2026, abstract read), model-free DPG learning for karma 2605.11042 (May 2026, listing), karma experiment 2404.02687 (Oct 2026 v, listing); DataCite F10: two ETH 2026 reports on MARL karma bidding (titles only). Citation index lookup failed (429). | Yes; no contradiction found | Budget is an artificial currency; `lambda` learned from spend feedback; karma variant rejected as main (self-dealing) |
| learning-auctions-pricing-I0165 (borrowed) | Reserves change constrained buyers' bids endogenously; anonymous posted prices approx. optimal | 2209.04748 (abstract read): ML-advice personalised reserves give individual welfare guarantees for autobidders (VCG, GFP, GSP) | Yes, extended | Default anonymous fixed reserve; role-personalised reserve as variant; analyse downstream participation constraint |
| learning-auctions-pricing-I0174 / P0119 / P0240 (borrowed as constraints) | Bidders manipulate learned reserves; platforms adjusting reserves after bids hurt commitment | F9c (arXiv API, date) "reserve price AND reinforcement learning": 2210.10278 (RL reserve in multi-phase second-price auctions), 1711.10279, 2508.08325; consistent, nothing contradicting | Yes | Reserve rule committed and published before each iteration; learned reserves on a slow timescale from contested prices only |
| constrained-learning-I0085 (borrowed) | Primal-dual updates; PI control damps multiplier oscillation | x6 (arXiv website): PID Lagrangian 2007.03964 (2020), predictive Lagrangian 2501.15217 (2025); F8b: Jeong et al. 2608.01745 (Nov 2026 v, abstract read): for finite-horizon per-trajectory budgets in MARL, across-episode Lagrange multipliers pace slowly, per-slot Lyapunov virtual-queue prices pace fast but need calibration | Partially qualified | Added a per-turn queue-price variant `lambda_i(t)` to compare with the across-episode PI dual |
| constrained-learning-P0190 (borrowed) | Same state with different remaining budget has different feasible futures | Consistent with RLB (state includes budget) | Yes | Remaining budget and turns in the bid prompt |
| learning-auctions-pricing-P0360 (neighbour) | SPPE computation is PPAD-hard | 2611.39388 (Afiouni & Kroer, 29 Nov 2026, abstract read): own-spend dominance gives unique SPPE and contracting dual descent; 2610.36666 (Yang, Kumar, Kroer, Oct 2026): cycling possible | Qualified | Hypothesis: role-specialised swarms satisfy own-spend dominance (each agent mostly buys its own uncontested turns); monitor `lambda` oscillation |
| 《202368》 Economy of Minds (neighbour) | Frozen LLM, fixed bids, wealth, rent, bankruptcy | arXiv abs + HTML Sec. 1-2 excerpt (2606.02859, v Oct 2026); later work: MPT (Oct 2026) trains weights; Gemp et al. (Oct 2026) note EoM agents "are not economic actors" | Yes | Increment is per-episode budgets with learned pacing in trained weights and self-interested bids |
| 《206142》 / I0403 (neighbour) | LLM agents translate plans into budget-constrained bids for shared runtime resources | Not found on the web: arXiv website (c7, x5), Crossref (x7b), OpenAlex 429 | Unknown | Only the card is known; flagged as unresolved risk |

### 4.2 Direction and baseline searches (at least three groups, two sources)

| Label | Source / sort | Query | Relevant results (read depth) |
|---|---|---|---|
| c1 | arXiv API, date | abs:"sequential auction" AND abs:"reserve price" AND abs:agents | 0 |
| c2 / c2b / c2c | arXiv API (429) / DataCite | "bucket brigade" credit assignment; bucket brigade reinforcement | 1604.07704 (ZCS tournament selection, 2016); nothing on budgets/reserves |
| c3 / c3b | DataCite | decentralized RL local economic transactions auction; sequential auctions LLM | 2610.22201 Gemp et al.; 2609.36365; 2602.14476 truthful reverse auctions via bandits |
| c4 | DataCite | budget constrained multi-agent bidding reinforcement | 2412.19064 cross-channel bidding MARL |
| c5 / c6 | arXiv website, newest first | market-based post-training; self-orchestration bidding agents | MPT 2610.22322; **2608.23867 AgentLance** (abstract read) |
| c8 / c9 / c10 / d2 / d3 | arXiv website, newest first | budget-constrained bids LLM agents; budget auction MARL credit assignment; pacing multiplier agents turn; budget auction LLM orchestration; bidding budget multi-agent LLM | only LLM-negotiation/benchmark papers (2607.05863, 2604.05523, 2603.04455, 2502.12149); none combine budgets with turn allocation |
| c11 | arXiv website, newest first | auction credit assignment agents | 2610.22683 closed-credit (karma-like) slot reallocation in ATM; EoM; 1809.03152 |
| c12 | arXiv website, newest first | hold-up problem reinforcement learning | noise only |
| c13 / c14 | Crossref | AI and auction design Q-learning collusion; storable votes | Casella's storable votes (NBER 2002-2008) |
| c15-c18 | arXiv website, newest first | karma auctions pacing; artificial currency repeated auctions learning; karma mechanism; budget pacing | see 4.1; plus 2612.18560 LLM routing under a shared premium budget (Dec 2026, listing), 2612.12716 coordinated bidding with budget+ROI (Dec 2026, listing), 2611.04475 complexity of autobidding equilibria |
| x3 / x4 | arXiv website, newest first | reserve price autobidding; reserve prices budget-constrained bidders | 2506.20908, 2301.13410, 2209.04748 (abstract read) |
| d1 / d4-d7 | arXiv website | reserve price revenue sharing agents; virtual agent economies; strategy auctions; bid to speak; speaking budget | 2509.10147 Virtual Agent Economies (perspective, listing); 2602.02751 strategy auctions (listing); nothing on reserves or budgets for turn allocation |

Main sources actually read through the reading tool (`web_search.py fetch`): 2610.22201 HTML characters 0-34000 and 37320-45300 of 84254 (Sections 1-5.2, 6, 7 and references start) plus `--find` for "reserve" and "budget" (only "preserve" and "Budgeting Reasoning Effort" matched; no reserve price, no budget constraint); abstracts of 2610.22322, 2007.02382, 2403.04057, 2606.02859 (+ HTML chars 6940-12940), 2608.23867, 2611.39388, 2610.36666, 2604.07970, 2608.28199, 2408.07685, 2209.04748, 1701.02490, 2610.32190, 2608.01745, 2202.05947.

Decision after step 4: continue with C1, but (a) reframe the reserve as the fix for the monopsony failure that Gemp et al. leave open (they fix it with more competitors per role), (b) add the scale-free-share argument for budgets, (c) add the per-turn queue-price variant, (d) commit and publish the reserve rule before each iteration.

## 5. Final search before finalising (web search 3 of 3)

Core contribution searched: "In self-interested MPT-style swarms, a second-price revenue share with a platform reserve, per-episode bid budgets whose shadow price makes revenue-share bids value-revealing and caps hogging, and counterfactual bid preferences scored with that shadow price."

| Group | Source / sort | Query (construction targeted) | Candidates and judgment |
|---|---|---|---|
| F1 | arXiv API, date | abs:"bucket brigade" AND abs:auction | 429 (not counted) |
| F1 / F1b / F1c / F1d | arXiv website, newest first | monopsony reserve price auction agents; "credit-conserving Vickrey"; reserve price sequential auctions learning; "reserve price" "sequential auction" (reserve against monopsony in a credit-conserving sequential market) | only Gemp et al. 2610.22201 (CCV; no reserve, read) and 2110.13121 (seller competition with reserve, economics; listing). No reserve in an agent credit chain. |
| F2 / F2b | arXiv website, newest first | shadow price budget counterfactual; budget-constrained bidding preference optimization (dual-priced counterfactual preference pairs) | 0 results each (genuine "no results" pages) |
| F3 / F3b | arXiv website, newest first | revenue share credit assignment agents; budget "bucket brigade" (budgeted brigade) | 0 results each |
| F4 | Crossref (neighbouring field: political economy) | storable votes intensity of preferences sequential decisions efficiency | Casella's storable votes (2002-2011) and storable votes vs quadratic voting (JPE Micro 2022): budgets of votes across sequential decisions reveal intensity. Same principle as our budget restoring value information; no credit chain, no learning. Titles/metadata only. |
| F5 | Crossref (neighbouring field: contract theory) | hold-up problem revenue sharing specific investment reserve | "Revenue sharing agreements and hold-up problems in joint projects: theory and experiments" (JEBO 2024; SSRN 403, metadata only) and classic hold-up papers. Confirms hold-up under revenue sharing is a known economic problem; not about auctions with reserves or learning agents. |
| F6 | Crossref (neighbouring field: evolutionary computation) | Hayek machine artificial economy agents auction credit assignment | nothing relevant returned; earlier x8b found "Learning and bucket brigade dynamics in classifier systems" (Physica D 1990, title only). Classifier-system taxes (bid tax, head tax) are a possible precedent for participation pricing that I could not read. |
| F7 | OpenAlex | budget pacing reserve price multi-agent reinforcement learning | **429, failed** |
| F8 / F8b | arXiv website, newest first | pacing "LLM agents"; "budget pacing" multi-agent | F8 noise; F8b: **Jeong et al. 2608.01745** (Lagrangian vs Lyapunov pacing of per-trajectory budgets in MARL, abstract read): closest work for the pacing component, but no auction, no credit chain, no LLMs |
| F9 / F9b / F9c | arXiv API, date | abs:"agent economy" AND abs:budget; abs:auction AND abs:"credit assignment"; abs:"reserve price" AND abs:"reinforcement learning" | 2610.32190 Markets of Minds (central allocator under budgets/quotas, abstract read), 2603.15639; CASI, EoM, 1809.03152; 2210.10278, 1711.10279, 2508.08325. None combine reserve or budget with an agent credit chain. |
| F10 | DataCite (neighbouring field: transport/karma economies) | karma mechanism multi-agent | two ETH 2026 reports "Multi-agent reinforcement learning of Karma bidding strategies" and "Learning bidding strategies for karma economies in realistic traffic settings with MARL" (titles only): learned bidding with artificial currency, no task chain |
| F11 | arXiv website, newest first | "self-interested" "LLM agents" auction | 0 |
| F12 | arXiv API, date | abs:"first-price" AND abs:collusion AND abs:learning | Banchio & Skrzypacz 2202.05947 (abstract read): learned bid suppression under first price, not second price. Supports, does not overlap. |
| F13 / F13b | arXiv website, newest first | agent swarm bidding; "bucket brigade" LLM | MPT; robot auction-consensus task allocation (2608.15884, 2605.21932); no MPT follow-up with budgets or reserves |

**Library vs outside, side by side.** Library: closest are 《202368》 Economy of Minds (bucket-brigade payments + wealth + rent, frozen LLMs, fixed bids) and 《456204》 Karma pacing (learned pacing of an artificial currency, no credit chain); 《206142》 is the only library item with budget-constrained bids from LLM agents (runtime resources, not turns or credit). Outside: Gemp et al. 2610.22201 (15 Oct 2026) is closer to the core contribution than anything in the library: same self-interested sequential-auction setting, same three formats, explicitly identifies the monopsony collapse that our reserve targets. MPT itself (2610.22322) is not in the library. For the pacing component, Jeong et al. 2608.01745 is the closest outside work. The library and the web point to the same kind of work (agent economies with bucket-brigade payments), but the outside work is closer.

**Novelty judgment.** No source found combines (a) a reserve price as the remedy for monopsony/hold-up in a credit-conserving agent chain, (b) per-episode bid budgets with learned pacing for turn allocation among LLM agents, or (c) counterfactual preference pairs scored with a budget shadow price. Each ingredient is known separately (second price and CCV: Chang et al., Gemp et al.; reserves: auction theory; pacing: autobidding; dual prices: constrained RL; budgets of votes: storable votes). The claimed increment is the combination justified by the scale-free-share argument, the hold-up/participation trade-off, and the truncated-branch valuation problem, plus the self-interested MPT evaluation. Remaining risks: no citation-index check (429), classifier-system taxes and Hayek-machine variants not read in full, the 《206142》 paper not found on the web.

## 6. Risks not ruled out by search

1. Forward citations of MPT, Chang et al. 2020, Karma auctions and Economy of Minds were not checked through a citation index (OpenAlex and Semantic Scholar 429 throughout). A very recent paper adding reserves or budgets to these markets could exist.
2. OpenAlex (journals, workshops, other disciplines) was never available; Crossref/DataCite only partly substitute for it.
3. Learning classifier systems and Hayek-machine variants may contain minimum-bid or tax rules close to a reserve; only titles were seen.
4. 《206142》 (budget-constrained bids for LLM runtime resources) could not be located on the web; its training procedure is unknown.
5. Gemp et al. may release a version with reserves; the v1 read here has none.
