# SEARCH_LOG: referral commissions x MPT bidding (run 2026-12-18-referral)

The run folder is `/home/desynchronize_agent/insightpro_runs/2026-12-18-referral`. All times are UTC on 2026-12-18.

Raw tool outputs are kept under `raw/`:
- `survey.txt`, `step4.txt`, `final.txt`: web_search.py search calls.
- `read.txt`: some fetch calls.
- `arxiv_web_search.txt`: arxiv.org search pages, newest first.
- `hfpapers_queries.txt`, `s2_queries.txt`, `dblp_queries.txt`.
- `websearch_queries.md`: the Claude Code WebSearch tool.
- `domains.txt`, `domain.txt`, `sem*.txt`, `search.txt`, `entries.txt`, `papers.txt`, `final_lib.txt`: InsightPro calls.

Every web read is recorded in `reading_receipts.jsonl` (78 receipts) and `web_requests.jsonl`.

Search terms were research terms only. No personal information was used.

## 0. Sources, tools and failures (summary)

| Source | Status in this run |
|---|---|
| arXiv export API (`web_search.py --source arxiv`, sort=date) | HTTP 429 at 04:36:52, 04:37:47, 04:38:34, 04:39:56, 04:42:58, 04:46:23 and 04:53:14. Worked from 05:09:34 (4 final-search queries succeeded). |
| arxiv.org/search HTML (order = -announced_date_first) fetched with `web_search.py fetch` (script `mytools/axs.py`) | Worked from 04:53:59 onward. This was the main source for newest-first arXiv queries. |
| OpenAlex (`--source openalex`) | HTTP 429 at 04:37:03, 04:40:06, 04:53:20, 05:03:21 and 05:09:41. At 05:03 the response had `retry-after: 51986` and `x-ratelimit-remaining: 0`: the daily quota of the shared IP was used up. **Unavailable for the whole run.** |
| Semantic Scholar public API (curl, `mytools/s2.py`) | HTTP 429 around 04:38 and in the `citing` fallback at 04:58. Unavailable. |
| `web_search.py citing 1807.06822` | Failed at 04:58:21 (OpenAlex 429, then S2 429). **No forward-citation search succeeded in this run.** |
| DBLP API (`mytools/dblp.py`) | HTTP 202 Anubis bot-check page. Unusable. |
| DataCite | Worked, but returned only irrelevant zenodo/osf records. |
| Crossref | Worked. |
| Claude Code WebSearch tool | Worked (W1–W9). |
| Hugging Face papers API, an arXiv index (`mytools/hfp.py`), re-sorted locally by date | Worked (H1, H2, F8). Its coverage of arXiv is partial. |
| PDF reading (`fetch` on arxiv.org/pdf) | Not possible: pdftotext is not installed. I did not install system packages because this is a shared machine and writes are limited to run_dir. I read abs/HTML pages instead. |
| InsightPro API (`insightpro.py`) | Worked throughout. |

None of these failures is treated as "checked, no overlap". Which parts they leave unchecked is stated in each section and in section 6.

---

## 1. Opening survey (web search 1 of 3, before the first InsightPro call at 04:47:33)

### 1.1 Query groups run before InsightPro

| # | Time | Source | Sort | Query | Result |
|---|---|---|---|---|---|
| S1 | 04:36:52 | arXiv API | date desc | `abs:"multi-agent" AND abs:auction AND abs:"language model" AND abs:"credit assignment"` | **429** |
| S2 | 04:37:03 | OpenAlex | date desc | market-based post-training self-orchestration agent swarms bidding | **429** |
| S3 | 04:37:13 | Crossref | relevance | mechanism design referral incentive networks sybil-proof | Sybil-proof incentive trees for crowdsourcing; collusion-proof and Sybil-proof reward mechanisms for query incentive networks; Sybil-proof query incentive networks |
| S4 | 04:37:47 / 04:38:34 / 04:39:56 / 04:42:58 / 04:46:23 | arXiv API | date desc | `abs:"multi-agent" AND abs:auction AND abs:"language model" AND abs:bid` (and a shorter variant) | **429** each time; retries were spaced, not rapid |
| S5 | 04:38:13 | DataCite | relevance | referral marketing incentive mechanism | Only irrelevant noise |
| S6 | 04:40:06 | OpenAlex | date desc | large language model multi-agent auction bidding credit assignment | **429** |
| S7 | 04:41:19 | Crossref | relevance | survey large language model based multi-agent systems reinforcement learning (surveys) | MARL for cooperative LLM collaboration, multi-agent causal RL, and others. Generic. |
| S8 | 04:41:29 | Crossref | relevance | affiliate marketing attribution fraud incrementality commission (other discipline) | "Predictive incrementality"; "Incrementality Bidding & Attribution" (Lewis & Wong); MMM/attribution/incrementality studies |
| S9 | 04:41:42 | Crossref | relevance | cookie stuffing affiliate marketing risk information incentives | Edelman & Brandi "Risk, Information, and Incentives in Online Affiliate Marketing" (JMR 2015); "Stuffing, Sniffing, Squatting, and Stalking: Sham Activities in Affiliate Marketing"; "Affiliate Program Design: Cookie Duration and Strategic Product Recommendations" |
| S10 | 04:41:55 | Crossref | relevance | Beyond the last touch attribution in online advertising | Berman, Marketing Science 2018 (doi 10.1287/mksc.2018.1104) |
| S11 | 04:42:01 | Crossref | relevance | Decentralized reinforcement learning global decision-making via local economic transactions | Not found (looked for 2007.02382; I later read it on arXiv at 05:00) |
| W1 | 04:45 | WebSearch (arxiv.org) | engine | arXiv 2026 LLM agents auction bidding decide which agent acts credit assignment multi-agent post-training | MPT 2610.22322; Economy of Minds 2606.02859; Decentralized LLM Workflows via Sequential Auctions 2610.22201; 2605.24490; survey 2605.02801; 2605.21932; 2604.00722; 2605.14537; 2605.27621; 2604.23897 |
| W2 | 04:46 | WebSearch (arxiv.org) | engine | LLM multi-agent referral recommend another agent handoff commission reinforcement learning 2026 | 2610.22316; 2605.02801; 2608.00030 (SLM routers); CCPO 2603.21563; 2604.00344; 2604.09459 (credit-assignment survey); 2604.10029. **No paid agent-to-agent referral.** |
| W3 | 04:47 | WebSearch (arxiv.org) | engine | survey mechanism design for LLM agents collusion incentive compatibility agent economies 2026 (**surveys / field reports**) | 2601.15047 (game-theoretic survey); 2609.01595 (Bergemann & Koh); 2604.23511; 2601.11369 (Institutional AI); IEMAS 2603.17302; 2612.04366; 2604.17774; 2612.16607 (Collusion Is a Game) |
| W4 | 04:48 | WebSearch (all) | engine | diffusion auction referral mechanism social network collusion-proof sybil-proof 2025 2026 (other discipline) | IJCAI 2021 survey (Guo & Hao); 2410.18602; 2211.01984 (Sybil-proof diffusion auction); PDM 2605.17221 (May 2026); TRDM 2302.08135; 2005.13224; GPR (Jeong & Lee) |
| H0 | 04:46:51 | HF arXiv index | **date desc** (local re-sort) | auction bidding LLM agents credit assignment | 2612.10857; 2611.27139; VETTA 2610.08402; 2610.31985 (The Helpful Agent Problem); 2610.29292 (attribution topology search); mostly credit assignment for single LLM agents, nothing on auctions |
| H1 | 04:47:02 / 04:47:08 | HF arXiv index | **date desc** (local re-sort) | multi-agent LLM auction bidding (filter: auction, then auction\|bid & agent) | 2608.00102; AgenticPay 2602.06008; SALE 2602.02751; 2507.01413; 2404.00806 |
| H2 | 04:47:16 | HF arXiv index | **date desc** (local re-sort) | agents delegate to other agents handoff reinforcement learning who should act | 2612.05529; AgentBaton 2610.35959; 2610.17560; 2610.00583; 2606.02875 (Handoff Debt). Nothing on paid peer referral. |

**Caveat on protocol order.**
- The HF timestamps above come from `raw/hfpapers_queries.txt`. The WebSearch times (W1–W4) are approximate times from my notes.
- The first InsightPro call was at 04:47:33. Before it, the opening survey consisted of:
  - Crossref S3, S7–S11 and DataCite S5;
  - WebSearch W1–W2 (W3–W4 at about 04:47–04:48 may overlap the first InsightPro calls by a minute);
  - **HF arXiv-index queries H0–H2, sorted newest first (04:46:51–04:47:16).**
- The condition "≥2 arXiv newest-first query groups before InsightPro" was met only through the HF arXiv index. arXiv's own API returned 429 every time in this phase.
- As a make-up I ran true arxiv.org newest-first searches at 04:53–04:55, after the first InsightPro calls:
  - S12: `auction agents language model` (53 results) → 2612.04366, 2611.34068, 2610.41044, CASI 2610.20293, STAR 2610.19316, and others.
  - S13: `referral mechanism incentive` (6 results) → 2208.09326 Optimal Referral Auction Design, 1404.0542 MLM fair rewards, 1304.7432.
- OpenAlex was never available, so its role as the second source was taken by Crossref, the WebSearch tool and the HF index.

### 1.2 Frontier picture (what I took from the survey)

**Strongest recent methods, market-based LLM swarms:**
- MPT (2610.22322, 19 Oct 2026): sealed bids, revenue-share credit, counterfactual BT bid learning.
- Economy of Minds (2606.02859): frozen LLMs, fixed bids, prompt evolution, bucket brigade.
- Gemp et al. 2610.22201 (15 Oct 2026): self-interested bidders, comparing 1st-price, 2nd-price and credit-conserving Vickrey auctions.
- SALE (2602.02751).
- Agora 2607.09600.
- Truthful routing: STAR 2610.19316, IEMAS 2603.17302.
- Counterfactual credit for LLM teams: CCPO 2603.21563, COLLATOR 2605.14483.

**Open problems under discussion:**
- Collusion among LLM agents: 2612.16607, 2601.11369, 2604.23511.
- Robustness to collusion is left as future work in 2610.22201.
- Economy of Minds App. C.5: cartels can persist.
- MPT's limitations: needs reliable rewards and resettable environments; scale.

**Claimed solved:**
- Static diffusion/referral auctions with IC, non-deficit and Sybil- or collusion-proofness on restricted graphs (TRDM, GPR, PDM).
- Known impossibility: Sybil-proofness forces zero worst-case efficiency (2211.01984).

**Marketing side.** The known pathology is that last-touch over-incentivizes (Berman 2018); incrementality and holdouts are the fix (Lewis & Wong; PIE).

**Not found:** paid agent-to-agent referral inside a trained LLM swarm.

---

## 2. InsightPro exploration

### 2.1 Domain search (04:47)

- `domains` "multi-agent LLM agents bidding auction for turn allocation, referral commissions, credit assignment, collusion, incentive alignment in mixed-motive agents" returned:
  1. learning-auctions-pricing (1.000; 238 insights / 212 problems / 646 papers)
  2. multi-agent-coordination (0.821)
  3. cooperation-norms (0.754)
  4. preference-reward-alignment (0.738)
  - then agentic-rl, rlvr-reasoning, and others.
- `domains` "agents paying other agents incentives ... difference rewards, counterfactual credit, collusion" returned coop-marl (1.001), cooperation-norms (0.854), intent-inference (0.812), rlvr-reasoning.
- `names` queries:
  - "incentive mechanism market economic referral social": no match.
  - "mechanism", "incentive", "market", "game", "social": found stackelberg-commitment-design, data-attribution, coalition-formation-hedonic-games, learning-to-equilibrium, network-formation-games, and others.
- **Chosen main domain: learning-auctions-pricing.** It ranked top and contains both auction learning and *network diffusion/referral mechanisms*, which is the marketing concept.
- Cross domains chosen:
  - coop-marl (credit assignment);
  - stackelberg-commitment-design (truthful elicitation, spot checks);
  - cooperation-norms (peer incentives);
  - multi-agent-coordination (LLM swarms);
  - selective-prediction-defer (who should handle an input).

### 2.2 Semantic / lexical searches (top hits)

- 04:48:06, semantic in learning-auctions-pricing: "rewarding referrers or diffusers ... collusion-proof and sybil-proof referral rewards, pivotal contribution" → I0099, I0065, I0063, **P0048 (22 papers)**, **I0186 (20)**, I0346, I0293.
- 04:48:13, multi-agent-coordination: "decentralized LLM agents decide who acts next ..." → P0104, I0129, P0176, I0132, P0011, P0117, I0095. All 1–6 papers; none is about referral.
- 04:48:21, coop-marl: "credit assignment from shared team reward ... difference rewards" → **I0142 (52)**, P0130, I0182, P0114, **P0025 (40)**, P0058 (35), I0066 (37).
- 04:49:10, global: "learning agents give rewards or payments to other agents ..." → coop-marl I0182, I0167, **I0178** (incentive channels as attack surface), P0136, P0156, P0176, P0190.
- 04:49:15, cooperation-norms: "incentive mechanisms align individual and collective interests ..." → I0009 (13), P0057, I0032 (10), I0030, I0118, P0008 (21), I0006.
- 04:49:22, stackelberg-commitment-design: "paying agents for recommendations ... only when verified by outcome; ... random audits" → I0074, I0089, I0229, I0043, **I0072 (26)**, I0236, I0127.
- 04:49:38, global: "LLM agents bid in auctions to decide who acts ..." → learning-auctions-pricing I0403, I0376, I0310, I0031; cooperation-norms I0105; I0065; **I0414**.
- 04:50:28, lexical: "auction wealth bucket brigade" → nothing relevant.
- 04:50:29, lexical: "referral" → mostly off-domain noise (haptics, medical), plus learning-auctions-pricing I0099.
- 04:50:40, global: "learning to defer to one of multiple experts ..." → selective-prediction-defer I0029, **P0016 (29)**, I0036, I0042, P0009, I0008, P0039.
- 04:51:05, multi-agent-coordination: "agents compete in auctions for the right to act and pay preceding actors; wealth ..." → I0159, I0158, P0155, I0124, P0107.
- 04:51:18, learning-auctions-pricing: "learning agents collude in repeated auctions or reward-sharing schemes ..." → **P0132 (10)**, P0217, I0338, I0240, P0328, I0293, I0037.

### 2.3 Entries and paper records read (with member evidence)

**Entries** (`entry ... --width 400–600`, member evidence with works-when / fails-when):
- learning-auctions-pricing-**P0048** (22 papers; members include 408216 IDM, 455228, 43542, 37250, 420495)
- learning-auctions-pricing-**I0186** (20 papers; member 40759 CSM: "works when counterfactual welfare can be computed")
- learning-auctions-pricing-**P0127** (24 papers; bids control feedback visibility)
- learning-auctions-pricing-**I0414** (paper 205969)
- stackelberg-commitment-design-**I0072** (26 papers; spot checks; peer prediction fails under cheap coordination)
- coop-marl-**I0142** (52 papers)
- selective-prediction-defer-**P0016** (29 papers)
- learning-auctions-pricing-**I0242** at 05:08 (representative-bidding coalitions)
- learning-auctions-pricing-**I0057** at 05:08 (paper 417226, lift-based bidding)

Also seen in search result cards: learning-auctions-pricing-P0025 (incremental value unobservable), P0132, coop-marl-P0025, coop-marl-I0178/P0136, stackelberg I0089, cooperation-norms I0003/I0009/P0114, multi-agent-coordination P0155.

**Paper records:**
- 40759, 451696, 43568, 409001, 457176, 408216 (04:50:09)
- arXiv lookups 2610.22322, 2610.22201, 2007.02382: **not in the library**
- 2606.02859 = 《202368》
- 2602.02751 = 《102543》
- 417226 and 205969 at 05:08–05:12

**Reading depth.** These are library cards (thesis, insight, works/fails). Reading a card does not mean I read the full paper. Full or partial texts I actually read are listed in sections 3 and 4.

### 2.4 Candidate formation and decisions

- **Core problem:** P0048. Referral gives the referrer control over a participation opportunity (the turn). The referral reward changes payoffs, and fake or clone nodes can farm it. This maps directly onto MPT plus a referral channel.
- **Secondary problems:** P0016 and P0127 (pass lock-in; feedback censored by bids) and coop-marl-P0025 (attribution under information asymmetry).
- **Candidates explored:**
  - C1: LiftRef, audited counterfactual-lift commissions. **Chosen.**
  - C2: peer-prediction referral payments. Rejected, because of I0072's scope note and PROVE 2611.34215.
  - C3: bids-only allocation-pivotal commission (IDM/GPR-style). Kept as a baseline.
  - C4: realized-outcome escrow bounty. Kept as a baseline.
  - C5: unpaid cheap-talk referral. Kept as a baseline.
  - C6: Shapley across co-referrers. Dropped: only one payee per turn.
- **Default premise questioned (G03):** MPT trains bids on *team* return, which assumes cooperation. In the user's mixed-motive setting, agents learn from their own ledgers. Under that premise, winner-take-all bias (2604.22785) and commission farming appear.

---

## 3. Web cross-check after InsightPro (step 4, web search 2 of 3)

### 3.1 Item-by-item checks of entries I rely on

Every item below was read through `web_search.py fetch`; character ranges are taken from the reading receipts.

| Entry | Query / source (sort) | What I read | Result |
|---|---|---|---|
| **P0048** (core) | arxiv.org `diffusion auction` (newest first, 04:55:06; 46 results); WebSearch W4 | PDM 2605.17221 abstract (chars 47–2247); IJCAI 2021 survey page (0–3000, 05:06); GPR Crossref record (doi 10.1016/j.geb.2023.11.012, 0–14583: metadata/references; no abstract) | Static diffusion auctions are still advancing; trade-offs remain. **Nothing on learning agents in sequential markets.** Agree with the library. |
| **P0016** (secondary) | arxiv.org `"learning to defer" language model` and `"learning to defer" multiple experts agents` (newest first) | Listing abstracts: 2612.28564, 2604.27723, 2604.13285, 2410.15761 | Deferral to fixed experts or models; none with co-learning peers or incentives. Agree. |
| **P0127** (secondary) | arxiv.org `bidding censored feedback exploration losers` (0 results); local MPT code | MPT `counterfactual_driver.py`, `engine.py`, `auction.py` (local, full); listing of 2007.04002 | MPT pairs only contested turns, so passers are never evaluated. Agree; the issue is present in MPT. |
| **I0186 / 《40759》 CSM** | `fetch` abs 1807.06822 (chars 8–2008); abs 1702.03627 IDM (0–2000); arxiv.org `diffusion mechanism intermediaries`, `intermediaries diffusion incentive counterfactual payment` (newest first); **citing 1807.06822 → FAILED** (04:58:21, OpenAlex 429 + S2 429) | Abstracts | Marginal-effect payments require exact counterfactual welfare; 2203.07796 (multi-unit diffusion with intermediaries) is static. **Forward citations not checked.** |
| **I0057 / 《417226》** | arxiv.org `"lift-based bidding" OR "incrementality bidding"` (newest first, 05:08:48); WebSearch W6 (05:01) | Crossref records of Berman 2018 (0–5797), Lewis & Wong SSRN 3129350 (0–5262) and Edelman & Brandi JMR 2015 (0–9474); 2607.09608 abstract (175–2475) | Confirmed and extended: individual-level incrementality (PIE) together with holdouts removes the "own goal" of last-touch. |
| **stackelberg-I0072** | arxiv.org `spot checking peer prediction` (newest first); WebSearch W9 (05:13) | 2402.13567 (listing); 2603.27049 abstract (19–2019); PROVE 2611.34215 abstract (154–2154) | Agree, qualified: spot checks work if audits are independent and undetectable. Peer verification drifts into collusion. **Change: C2 rejected; audits made blind.** |
| **coop-marl-I0142** | arxiv.org `counterfactual credit assignment multi-agent language model`, `"difference rewards" multi-agent`, `difference rewards` (newest first); WebSearch W5 | CCPO 2603.21563 abstract (166–2266); COLLATOR 2605.14483 abstract (190–2290); 2604.22785 abstract (132–2232), HTML intro (0–6000) and App. B (57300–60800); 2412.12326 abstract (170–2270) | Refined: in cooperative training a contribution signal only reduces variance. **Change: the alignment claim is reframed for ledger-only (self-interested) learning.** |
| **I0414 / 《205969》** | `fetch` abs 2601.21839 (33–1833) | Abstract | Agree. Pay the marginal value over the runner-up. **Change: the lift baseline is the re-cleared market.** |
| **《202368》 EoM** | `fetch` HTML 2606.02859 (0–1000, later 0–4200; App. C.5 at 64799–68299); arxiv.org `"economy of minds"` (05:04) | Abstract and App. C.5 | Cartels with non-negative aggregate drift can persist. The only follow-up found was MPT. **Change: burned penalties and cartel metrics.** |
| **I0242** | Library member evidence only | – | Not checked separately on the web. Used as a risk. |

Neighbours outside the library, read in this step:
- 2610.22201: abstract (0–4000, 04:53); later abstract and intro (0–4500) and conclusion (42800–44400, 05:10).
- MPT HTML (13672–15472) plus the local full text.
- STAR 2610.19316 abstract.
- Agora 2607.09600 abstract.
- 2007.02382 abstract.
- Bergemann & Koh 2609.01595 abstract.
- CARP 2607.28330 abstract.

### 3.2 Direction searches (combined problem + mechanism + neighbouring-field phrasing)

| # | Time | Source | Sort | Query | Candidates read | Judgment |
|---|---|---|---|---|---|---|
| D1 | 04:56:54 | arxiv.org | newest first | referral agents reinforcement learning | 1 result (2510.05194, clinical) | No overlap |
| D2 | 04:57:08 | arxiv.org | newest first | action advising multi-agent reinforcement learning | CCKS 2606.12281; 2211.07882; 2111.00345 (listing) | Advice between agents exists, but it is unpaid and has no strategic settlement |
| D3 | 05:00 | WebSearch | engine | MARL agent recommends teammate to act, rewarded by counterfactual marginal contribution, anti-collusion | **2604.22785** (read intro + App. B); 2412.12326; social influence (Jaques 2019); CCPO | 2604.22785 is the closest work on the estimator component. It is cooperative, with no payments or referral. |
| D4 | 05:01 | WebSearch | engine | paying affiliates for incremental conversions, randomized holdout, last-click free-riding, cookie stuffing | 2607.09608 (read abstract); PIE 2304.06828; 2009.00497 | Incrementality-based pay exists for humans/ads; no learning agents |
| D5 | 05:01:03 | Crossref | relevance | mechanisms for multi-level marketing referral rewards sybil | MLM/Sybil-proof reward literature | Static mechanism design |
| D6 | 05:01:05 | Crossref | relevance | time-critical social mobilization recursive incentive red balloon | Recursive incentive schemes | Static; no learning |
| D7 | 05:08 | WebSearch | engine | "referral" LLM agents marketplace agent-to-agent referral fee incentive mechanism 2026 | 2612.16755 Shopping Agents (marketplace referral fees, economics); 2507.03904; CARP 2607.28330; 2605.10059; 2611.09445; 2611.15515 | Referral fees appear only as a marketplace pricing instrument; nothing inside a trained swarm |

**Decision after step 4: continue with C1, narrowed.**
- 2604.22785 already has the DR/IPW audit estimator and the winner-take-all result, so the estimator is *not* claimed as new.
- The contribution is restricted to the referral channel, the strategic settlement (pivot baseline, blinding, randomized mainline, signed/burned/capped commission, one payee per turn), ledger-only BT learning plus exploration pairs, and the empirical test of attribution fraud.

---

## 4. Final search before finalizing (step 6.2, web search 3 of 3)

**Core contribution searched for:** in a market-based post-trained swarm, agents may refer a turn to another agent. The referral is paid by an audited, doubly-robust counterfactual *lift*, not by last touch. Settlement is designed so that spam, rings, Sybil splitting and sandbagging do not pay, and the referral channel breaks MPT's pass lock-in.

The final search ran at 05:03–05:13, after the mechanism and core contribution had been settled in my working notes. The IDEA.md file itself was written afterwards (finished at 05:16), and I did not search again after that.

| # | Time | Source | Sort | Query | Relevant candidates (read) | Judgment |
|---|---|---|---|---|---|---|
| F1 | 05:09:34 | arXiv API | date desc | `abs:referral AND abs:"multi-agent"` | 2608.30938; 2602.23899; 2506.20430 (abstracts in listing) | Clinical "referral"; no overlap |
| F2 | 05:09:57 | arXiv API | date desc | `abs:commission AND abs:agents AND abs:"reinforcement learning"` | 2510.13227; 2508.08325 (abstracts) | No agent-to-agent referral commission |
| F3 | 05:10:01 | arXiv API | date desc | `abs:counterfactual AND abs:auction AND abs:agents AND abs:credit` | CASI 2610.20293 (abstract) | Credit for joint retrieval actions; no overlap |
| F3b | 05:10:12 | arXiv API | date desc | `abs:"self-interested" AND abs:agents AND abs:auction AND abs:"language model"` | 0 results | – |
| F4 | 05:05:29–05:07:52 | arxiv.org | newest first | `referral commission` (0); `audit incentive agents counterfactual payment` (0); `referral incentives` (15); `"winner-take-all" credit assignment agents` (1); `delegated bidding on behalf of another agent` (1); `affiliate agents incentive` (1) | 2208.09326; 1404.0542; 1304.7432; 1912.06922; 2606.08360; **2604.22785**; 2604.06688 Diagon; 2612.00058 (off-topic) | Referral-auction work is static mechanism design. 2604.22785 was analysed already. |
| F4b | 05:04:00–05:08:48 | arxiv.org | newest first | `"economy of minds"`; `"bucket brigade" agents`; `self-orchestration agents`; `market-based post-training`; `"lift-based bidding" OR "incrementality bidding"` | EoM only; MPT and 2610.39347 (LLM eBay, marketplace); lift-bidding papers from 2016–2023 | **No MPT follow-up found** up to 2026-12-18. These queries also stand in for the failed forward-citation checks of the neighbours. |
| F5 (neighbouring field: marketing/econ) | 05:06:04 / 05:06:06 | Crossref | relevance | affiliate commission contract incremental sales attribution incentive design; pivotal payment referral mechanism collusion-proof Clarke | GPR (Jeong & Lee, GEB 2024) record read; collusion-proof transfer schemes; prior-free collusion-proof dynamic mechanisms | Collusion-proof referral rewards exist for static auctions only |
| F6 (neighbouring field: MARL) | 05:12 | WebSearch | engine | learning to incentivize other learning agents reward-giving exploitation collusion audit mixed-motive LLM agents counterfactual payment 2026 | LIO 2006.06051 (abstract read); PROVE 2611.34215 (abstract read); 2605.27593 | Adjacent work: agents paying agents; collusion versus verification. No referral and no lift audit. |
| F7 (neighbouring field: econ/crowdsourcing estimator) | 05:13 | WebSearch | engine | incentive-compatible payment based on randomized holdout or random audit estimate of marginal causal contribution, unbiased inverse-propensity payment, strategic agents cannot detect audit | 2603.27049 (abstract read); 2607.14438 Compensation Design (abstract read) | Audit-IPW payments are known in principal–agent settings. The estimator is not our contribution. |
| F8 | 05:07:50 | HF arXiv index | date desc (local) | agents refer tasks to other agents commission credit assignment collusion (filter referr\|commission\|affiliate) | 0 after filter | Partial index |
| F9 | 05:03:21 / 05:09:41 | **OpenAlex** | relevance | referral reward mechanism multi-agent reinforcement learning collusion; referral commission language model agents | **429** (retry-after 51986 s) | **Failed.** Replaced by Crossref, WebSearch and arXiv. Not evidence of novelty. |
| F10 (library side) | 05:08:00–05:08:26 | InsightPro semantic | score | (a) paying an agent that recommends another agent according to the counterfactual increase in team return measured by randomized audits; (b) counterfactual rollouts from restored states, paired branches; (c) incrementality vs last-click | learning-auctions-pricing **P0217** (delegated learning agents in repeated auctions; truthfulness), I0065, I0414, I0240, **I0242**, P0048, I0057, P0025; stackelberg I0074; cooperation-norms I0045 | See 4.1 |

### 4.1 Library vs web, side by side

- **Library closest:** I0186/P0048 with 《40759》 CSM and 《408216》 IDM (diffusion and pivot payments, static); I0057 《417226》 (lift); I0072 (spot checks); I0414; P0217; 《202368》 EoM.
- **Web closest:** MPT 2610.22322 (base); **Ben-Gal & Tong 2604.22785** (v3, 14 Nov 2026; winner-take-all bias and the DR audit estimator); Gemp et al. 2610.22201 (self-interested sequential auctions; collusion open).
- **Do both sides point to the same works?** Partly. Both point to the pivot/marginal-contribution family and to lift-over-last-touch. The **web works are closer to the core contribution** than anything in the library: the library has none of MPT, 2610.22201 or 2604.22785.

### 4.2 Novelty judgment (6.3–6.4)

- **Each component exists:**
  - pivot/marginal payments (VCG/Clarke, CSM, IDM/GPR);
  - difference rewards;
  - DR/IPW audit estimators (2604.22785, 2603.27049);
  - lift-based allocation;
  - MPT's restore-and-branch.
- **Not found:**
  - a paid agent-to-agent referral channel among *learning* agents in a sequential credit-assigning market;
  - a strategic settlement against last-touch farming, rings, Sybil splitting and held-out-actor sandbagging;
  - a study of whether RL-trained LLM agents rediscover attribution fraud.
- **Verdict:** conditional novelty of the combination, the strategic analysis and the empirical phenomena. The estimator is explicitly **not** claimed.
- **Not ruled out:** non-arXiv or workshop papers, and later works citing CSM/IDM/MPT. OpenAlex, Semantic Scholar and `citing` were unavailable.

---

## 5. Candidate decisions and risks not ruled out

**Candidate decisions:**
- C1 chosen.
- C2 rejected (peer prediction under cheap coordination).
- C3, C4 and C5 kept as baselines.
- C6 dropped.

**Risks not ruled out:**
1. Lift over the short horizon (4 branch turns in MPT code) may be noisy or mostly zero in sparse- or terminal-reward tasks.
2. Ledger-only LLM learners may never produce last-touch spam. The anti-farming effect would then be unobservable.
3. The bound on held-out-actor sandbagging is argued, not proved.
4. Sponsorship could act as bid rigging (I0242).
5. Pre-announcing referrals on the public channel can leak through the blinding.
6. Restore is required: MPT's own limitation applies.
7. Default-winner over-participation is not addressed.
8. Novelty coverage is limited (see section 6).

## 6. What could not be checked

- **OpenAlex:** unavailable all run (429, quota exhausted, retry-after about 14 h). So journals, workshops and other disciplines were covered only through Crossref and the WebSearch tool.
- **Semantic Scholar:** 429. **Forward citations:** every `citing` call failed. This covers CSM 1807.06822 and, by extension, IDM, EoM and MPT. Newest-first key-claim searches were used as a partial substitute.
- **arXiv export API:** 429 from 04:36 to 05:09. The arxiv.org HTML search stood in for it.
- **DBLP:** blocked by a bot check.
- **PDFs:** none read (pdftotext missing). Only abstracts, HTML sections and Crossref metadata were read. GPR (GEB 2024) was known only from survey-level descriptions and its Crossref metadata.
