# SEARCH_LOG: InsightPro ideate run, 2026-12-18 (info design × MPT bidding)

Run dir: `/home/desynchronize_agent/insightpro_runs/2026-12-18-info-design`

**Tools**
- Web searches: `web_search.py` (`search` / `citing` / `fetch`) with `INSIGHTPRO_READING_OUT=<run_dir>`. Wrappers are in `tools/ws.sh`, `tools/axh.py` (arXiv website listing) and `tools/arxiv_batch.sh` (polite arXiv API batches: 20 s spacing, 90 s back-off on 429, at most 4 tries).
- The general web-search tool was used three times.
- InsightPro was queried via `insightpro.py`.

**Records**
- Exact request times and errors: `web_requests.jsonl` (all times below are UTC and taken from it).
- Reading receipts: `reading_receipts.jsonl` and `reading_cache/`.
- Raw outputs: `raw/<tag>.json|.txt`.
- Failure notes: `raw/failures.txt`.

**Rate-limit summary (no failure is treated as "checked, no overlap")**
- **OpenAlex** search and citation filters returned HTTP 429 on every attempt: 04:36:07, 04:39:08, 04:41:18, 04:49:26, 04:50:08, 04:56:58, 04:57:13, 05:03:54, 05:08:22, 05:16:36, 05:19:14, 05:19:28; each time 3 attempts with the script's built-in short retry. Only single-work metadata lookups (`works/doi:...`) succeeded. Crossref, DataCite and the arXiv API were used instead.
- **arXiv API** returned 429 intermittently from 04:35:56 to 05:07:55, then worked from 05:08 onward with 20 s spacing. A 503 occurred at 05:05:37.
- **arXiv website search** worked for 6 queries (04:37:39–04:38:51), then returned 429 at 04:38:56 and 04:40:49.
- **Semantic Scholar** returned 429 for the MPT citing lookup (04:57:05 and 05:19:20, both runs of 3 attempts) and for Banchio–Skrzypacz (04:50:15). It succeeded for Lin et al. (04:49:35), Economy of Minds (05:08:44, third attempt) and Gemp et al. (05:19:35, 0 citers).
- **SSRN** abstract page returned 403 (05:17:17).

---

## 1. Opening survey (step 2)

Goal: map the field before InsightPro. That means LLM-agent auctions and markets, information design with LLM or learning agents, surveys, and disclosure in repeated auctions. Requirements met: 12 groups; 6 date-sorted arXiv groups (website listing ordered by announcement date, newest first, because the API was rate-limited); 2 survey groups; sources were the arXiv website, Crossref, DataCite and general web search.

| # | Query | Source / sort | URL | Result and reading depth | Decision |
|---|---|---|---|---|---|
| os1, os1b | `all:"multi-agent" AND LLM AND auction ...`; `abs:"LLM agents" AND abs:auction AND abs:bid` | arXiv API, date | export.arxiv.org/api/query?... | **FAILED** 429 (04:35:56–04:36:03; 04:37:11–04:37:18) | Switched to the arXiv website listing |
| os1c | `LLM agents auction bidding` | arXiv website, announced newest first | https://arxiv.org/search/?query=LLM+agents+auction+bidding&searchtype=all&abstracts=show&order=-announced_date_first&size=25 | Listing read, chars 0–27000 of 46752 (titles and abstracts). Hits: 2610.22201 Gemp et al. (2026-10-15), 2610.41044 decentralized LLM teams, 2610.14903, 2610.14646 correlated-valuation auctions for LLM ads | Gemp et al. flagged as the closest mechanism neighbour; others off-topic |
| os1d | `"information design" LLM agents` | arXiv website, newest first | https://arxiv.org/search/?query=%22information+design%22+LLM+agents&searchtype=all&abstracts=show&order=-announced_date_first&size=25 | Listing read in full (22569 chars). Hits: 2612.28492 AMMA (2026-12-16), 2611.07667 Erdogan et al. (2026-11-05), 2503.22726 InfoBid, 2607.19967 | Erdogan et al. flagged as the closest concept neighbour; AMMA and InfoBid queued for reading |
| os6 | `"market-based" multi-agent LLM credit assignment` | arXiv website, newest first | https://arxiv.org/search/?query=%22market-based%22+multi-agent+LLM+credit+assignment&... | 0 results (read) | — |
| os6b | `economy agents auction LLM self-orchestration` | arXiv website, newest first | https://arxiv.org/search/?query=economy+agents+auction+LLM+self-orchestration&... | 1 result: 2606.02859 Economy of Minds | Queued; later found in InsightPro as 202368 |
| os7 | survey `"Bayesian persuasion" learning` | arXiv website, newest first (survey group) | https://arxiv.org/search/?query=survey+%22Bayesian+persuasion%22+learning&... | 1 result: 2311.18138 *Algorithmic Persuasion Through Simulation* (abstract in listing) | Background only |
| os8 | survey `"mechanism design" "multi-agent" LLM` | arXiv website, newest first (survey group) | https://arxiv.org/search/?query=survey+%22mechanism+design%22+%22multi-agent%22+LLM&... | 1 result: 2605.09104 *Token Economics for LLM Agents: A Dual-View Study* | Background only |
| os9 | survey `"multi-agent reinforcement learning" "large language model"` | arXiv website | https://arxiv.org/search/?query=survey+%22multi-agent+reinforcement+learning%22+... | **FAILED** 429 (04:38:56–04:39:02) | Not retried; covered by InsightPro domains |
| os12 | `"Bayesian persuasion" reinforcement learning` | arXiv website | https://arxiv.org/search/?query=%22Bayesian+persuasion%22+reinforcement+learning&... | **FAILED** 429 (04:40:49–04:40:56) | Covered later by InsightPro stackelberg-commitment-design and Lin et al. citers |
| os2, os2b, os2c | Bayesian persuasion / information design MARL / information design survey | OpenAlex, relevance and date | api.openalex.org/works?search=... | **FAILED** 429 (04:36:07, 04:39:08, 04:41:18) | Substituted with Crossref and DataCite |
| os3 | `information disclosure in repeated auctions bidder learning` | Crossref, relevance | https://api.crossref.org/works?query.bibliographic=information+disclosure+in+repeated+auctions+bidder+learning&rows=12 | First attempt 429 (04:36:23), retry OK (04:36:29). Titles: Zhu & Song SSRN 4971929 (2024); common-value auctions with asymmetric information; eBay disclosure and entry (2025); bidder disclosure and entry deterrence (2026-12-03) | Titles only at this stage; Zhu & Song was revisited in the final search |
| os10 | `information design survey Bayesian persuasion` | Crossref, relevance (survey group) | https://api.crossref.org/works?query.bibliographic=information+design+survey+Bayesian+persuasion&rows=12 | Bergemann–Morris *Information Design, Bayesian Persuasion and Bayes Correlated Equilibrium* (2016); *Bayesian Persuasion and Information Design* (2025 chapter); *Information Suppression in Bayesian Persuasion* | Background framing |
| os11 | `learning to bid repeated first-price auctions feedback disclosure winning bid` | Crossref, relevance | https://api.crossref.org/works?query.bibliographic=learning+to+bid+repeated+first-price+auctions+feedback+disclosure+winning+bid&rows=12 | Older human-bidder FPA and learning items (titles) | Low value |
| os5 | `information design multi-agent reinforcement learning` | DataCite, relevance | https://api.datacite.org/dois?query=information+design+multi-agent+reinforcement+learning&page%5Bsize%5D=12 | Noisy (power systems, theses) | Discarded |
| os4 | information design MARL | Semantic Scholar via curl | api.semanticscholar.org | **FAILED** 429 | Lin et al. was found by web search instead |
| ws1 | Lin et al., information design in MARL | General web search | — | Found arXiv 2305.06807 (NeurIPS 2023) | Later read via fetch; it is InsightPro 195042 |

**Survey conclusions.** Two very recent neighbours define the frontier. Gemp et al. (Oct 2026) cover the mechanism (bucket-brigade auctions, shading, monopsony). Erdogan et al. (Nov 2026) cover the concept (empirical information design in LLM economies, inference-time). Neither varies disclosure inside market-based post-training. In the MPT code, bidders see no market information (BID_BODY prompts), so disclosure is an untouched lever.

---

## 2. InsightPro exploration (step 3)

- `stats`: 856 domains, 53,301 insights, 51,858 problems, 256,227 papers.
- `domains` (q1: platform disclosure for bidding LLM agents in MPT) ranks `learning-auctions-pricing` first (1.0), then multi-agent-coordination, agentic-rl and cooperation-norms. `domains` (q2: persuasion, herding, cascades) gives cascade-popularity, sequential-user, emergent-communication and stackelberg-commitment-design (`raw/ip_domains_q1.txt`, `raw/ip_domains_q2.txt`).
- **Chosen:** main domain `learning-auctions-pricing`; cross-domain sources `stackelberg-commitment-design` and `multi-agent-coordination`.
- `domain learning-auctions-pricing` map: `raw/ip_domain_lap.txt`.
- **Semantic searches (10):**
  - auction-coordinated agents with backward payments;
  - platform choosing bid feedback (LAP);
  - signalling, revenue vs efficiency, linkage;
  - multi-receiver information design, herding and incentivized exploration (SCD);
  - mixed-motive incentive design (coop-marl);
  - LLM herding and conformity;
  - RL bidders colluding in FPA (two phrasings);
  - decentralized LLM bidding and credit (MAC);
  - bids calibrating to value (MAC).
  - Outputs: `raw/ip_sem_*.txt`.
- **Entries read in full** (`raw/ip_entry_*.txt`):
  - core problems: learning-auctions-pricing-P0127 (24) and P0132; stackelberg-commitment-design-P0077 (10); cooperation-norms-P0090;
  - insights: learning-auctions-pricing-I0131 (17) and I0343 (2); stackelberg-commitment-design-I0099 (8), I0136 (4) and I0190 (1); multi-agent-coordination-I0116 (3).
- **Paper cards:** 182587, 195042, 183783, 376946 (batch 1); 204405, 408474, 83991, 103095, 140347 (batch 2); 202368 (full JSON).
- **Not in the library (404):** 2610.22322 MPT, 2610.22201, 2611.07667, 2503.22726, 2612.28492, 2007.02382. Banchio–Skrzypacz was not found by semantic search.

---

## 3. Web cross-check after InsightPro (step 4), including direction searches

### 3.1 Core problem check (arXiv, date-sorted)

| # | Query | Source / sort | URL | Result | Decision |
|---|---|---|---|---|---|
| cc1 | `abs:"first-price" AND abs:learning AND abs:feedback AND abs:bidding` | arXiv API, submittedDate desc | https://export.arxiv.org/api/query?search_query=abs%3A%22first-price%22+AND+abs%3Alearning+AND+abs%3Afeedback+AND+abs%3Abidding&sortBy=submittedDate&sortOrder=descending | Two 429s, then OK at 04:51:57. 2605.22438 feedback-manipulated auctions (2026-05-21); 2605.09448; 2603.07207 one-sided feedback (2026-03-07); 2601.03853 (abstracts from the API) | P0127 is still active and unsolved; no credit-bearing bids |
| cc2 | `abs:"information design" AND abs:auction AND abs:learning` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22information+design%22+AND+abs%3Aauction+AND+abs%3Alearning&... | InfoBid 2503.22726; Calibrated Click-Through Auctions 2105.09375; 2306.05216 | InfoBid read (below) |

### 3.2 Supporting papers of the borrowed insights and forward-citation chasing

| Item | How it was read | What was learned |
|---|---|---|
| 2211.06358 (182587, I0131) | Abstract page fetched, chars 0–3500 | Hints about the highest competing bid let a bidder approach regret-optimal shading; interval hints are better. We use this inverted |
| 2202.07106 (183783, I0343) | Abstract page fetched, chars 0–3500 | Stackelberg POMDP platform rules against Q-learning sellers |
| 2305.06807 (195042) | HTML chars 40–5040 fetched. Citing: OpenAlex 429 (04:49:26), Semantic Scholar OK (25 citers; e.g. 2607.13576, 2605.11294, 2506.05876) | No citer works on auctions or LLM-market training |
| 2606.02859 (202368, EoM) | HTML fetched: ToC plus App. A, C.1 (Thm 1) and C.5 (chars 56009–71110). Citing: first try failed (OpenAlex 429 at 04:57:13; Semantic Scholar 429 at 04:57:20); retry Semantic Scholar OK at 05:08:44 (10 citers) | Citers: ReValue 2612.26870, 2612.07273, Gemp 2610.22201, MPT 2610.22322, Trivedi et al. 2610.20587 (PoA of FPA in agentic markets), AgentLance 2608.23867. None varies disclosure |
| 2610.22201 Gemp et al. | HTML chars 0–22500 and 30500–36500 fetched | Frozen LLMs plus MLP bidders (MD/TS/Bayes/PPO); 1st/2nd/CCV; monopsony bids the minimum and the market fails; remedy is more competitors |
| 2611.07667 Erdogan et al. | Abstract plus HTML chars 0–18000 of 110696 | Inference-time disclosure policies; value discovery vs capture; model-dependent effects |
| 2610.22322 MPT | Abstract page fetched, plus full local text and code. Citing: **FAILED** (OpenAlex 429 at 04:56:58; Semantic Scholar 429 at 04:57:05) | — |
| 2202.05947 Banchio–Skrzypacz | Abstract page fetched (04:49:52). Citing: **FAILED** (OpenAlex 429 at 04:50:08; Semantic Scholar 429 at 04:50:15) | No-feedback FPA leads Q-learners to tacit collusion; min-bid-to-win feedback restores competition. This led to the λ-crossover prediction (H3) |
| 2503.22726 InfoBid | Abstract page fetched | Efficiency vs revenue disclosure trade-off with LLM bidders, second-price |
| 2612.28492 AMMA | Abstract plus HTML chars 2525–7525 (intro, disclosure rule facet) | Diversity collapse under shared reward and public history |
| 2608.23867 AgentLance | Abstract page fetched (05:09:33) | VCG-style payments; public reputation |
| DKS NBER w10891 | Abstract page fetched (04:58:55) | Security-bid auctions; the basis of Proposition A |
| Bajari–Yeo NBER w14441 | Abstract page fetched (05:04:34) | FCC anonymous bidding and limited information against tacit collusion |

### 3.3 Direction searches (at least 3 groups, at least 2 sources)

| # | Query | Source / sort | URL | Result | Decision |
|---|---|---|---|---|---|
| dir1, dir1b | `abs:"bucket brigade" AND abs:agents` (recent) | arXiv API, date | export.arxiv.org/api/query?... | **FAILED** 429 (04:52:44–04:53:06; 04:55:15–04:56:23) | Rewritten as dir1c |
| dir1c | `abs:"bucket brigade"` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22bucket+brigade%22&sortBy=submittedDate&sortOrder=descending | OK on the second batch try (05:02:23) after 429s. Results are quantum-RAM papers plus 2608.27085 robot load balancing | Irrelevant; no LLM bucket-brigade disclosure work |
| dir2, dir2b | `abs:auction AND abs:"credit assignment" AND abs:agents` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3Aauction+AND+abs%3A%22credit+assignment%22+AND+abs%3Aagents&... | Timeouts and 429s (04:54:09, 05:02:59–05:03:21), 503 (05:05:37), then OK (05:06:09): 2610.20293 CASI, EoM, 1809.03152 | No new neighbour |
| dir7 | `abs:"information design" AND abs:"multi-agent"` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22information+design%22+AND+abs%3A%22multi-agent%22&... | AMMA, 2611.07667, 2602.22915 robust information design with complementarities | Confirms the frontier is inference-time |
| dir8 | `abs:herding AND abs:"LLM agents"` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3Aherding+AND+abs%3A%22LLM+agents%22&... | 2610.30769 herding and runaway cascades (2026-10-22); 2611.36764 minority-game herding (2026-11-27) | Herding channel added (H5, conformity index) |
| cc3 | `abs:"first-price" AND abs:hints` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22first-price%22+AND+abs%3Ahints&... | Only 2211.06358 | Confirms I0131 member |
| cc4 | `abs:"algorithmic collusion" AND abs:platform` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22algorithmic+collusion%22+AND+abs%3Aplatform&... | 2606.05363 *Oblivious Learning and Collusive Pricing* (2026-06-03); 2601.03061; 2309.14548 | Withholding information has a collusion side; refines H3 |
| dir3 | `information disclosure first-price auction bid shading linkage principle revenue` | Crossref, relevance | https://api.crossref.org/works?query.bibliographic=information+disclosure+first-price+auction+bid+shading+linkage+principle+revenue&rows=12 | Linkage-principle chapter (2010); bid shading in FPA with nonstationary bandits (ISR 2026) | Background (titles) |
| dir4 | `signaling schemes revenue maximization ad auctions` | Crossref, relevance | https://api.crossref.org/works?query.bibliographic=signaling+schemes+revenue+maximization+ad+auctions&rows=8 | Emek et al. *Signaling schemes for revenue maximization* (EC 2012); *Balancing Revenue and Privacy with Signaling Schemes in Online Ad Auctions* (2025) | Supports SCD-I0136 cross-check (titles) |
| dir5 | `bidding with securities auctions security design equity bids` | Crossref, relevance | https://api.crossref.org/works?query.bibliographic=bidding+with+securities+auctions+security+design+equity+bids&rows=8 | DKS (NBER 2004; AER 2005); *Security auctions with cash- and equity-bids: An experimental study* (EER 2024) | Equity-bid view adopted; the NBER abstract was read |
| dir6 | `auctions with contingent payments information disclosure royalty bids` | Crossref, relevance | https://api.crossref.org/works?query.bibliographic=auctions+with+contingent+payments+information+disclosure+royalty+bids&rows=8 | Skrzypacz *Auctions with contingent payments — An overview* (IJIO 2013); *Sequential Information Disclosure in Auctions* (2014) | Background (titles) |
| ws2 | bucket brigade auction disclosure | General web search | — | Chang et al. 2007.02382 (decentralized RL, societal credit assignment) | Not in InsightPro (404); background |
| ws3 | FCC anonymous bidding | General web search | — | Led to Bajari–Yeo NBER w14441 | Abstract read |

**Cross-check conclusions** (each item is spelled out in `IDEAS.json` → `library_web_crosscheck`):
- The core problem is confirmed as open.
- I0131 is confirmed, with the caveat that win-rate learning allows shading even without disclosure.
- I0343 is only partly confirmed: the web adds that withholding information can foster collusion, which produced the λ crossover (H3).
- I0116 is strengthened by 2026 herding papers.
- The EoM forward chase found no disclosure work.

---

## 4. Final search before finalizing (step 6.2)

Requirements met:
- 22+ groups.
- The specific constructions were searched: revenue-share/equity bids, information design in first-price auctions, bid shading with disclosure, self-orchestration, and market-based post-training.
- At least 2 neighbouring-field or other-discipline phrasings: security/equity/royalty bids (finance and auction theory), classifier-system bucket brigade (evolutionary ML), anonymous bidding and tacit collusion (market design and IO), dark-pool opacity (finance), and ad-auction disclosure (marketing).
- arXiv was searched sorted by date.
- OpenAlex was attempted twice and failed both times; it was substituted with Crossref and DataCite and recorded as a gap.
- Abstracts were read for every candidate judged relevant.

| # | Query | Source / sort | URL | Candidates (reading depth) | Judgment |
|---|---|---|---|---|---|
| fs1 | `abs:"revenue share" AND abs:auction AND abs:agents` | arXiv API, submittedDate desc | https://export.arxiv.org/api/query?search_query=abs%3A%22revenue+share%22+AND+abs%3Aauction+AND+abs%3Aagents&sortBy=submittedDate&sortOrder=descending | 0 hits (05:10:24) | Too narrow; rewritten as fs1b |
| fs1b | `abs:"revenue sharing" AND abs:auction` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22revenue+sharing%22+AND+abs%3Aauction&... | 1708.04881 polyhedral clinching (abstract) | Unrelated |
| fs2 | `abs:"bid shading" AND abs:information AND abs:disclosure` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22bid+shading%22+AND+abs%3Ainformation+AND+abs%3Adisclosure&... | 0 hits | Rewritten as fs2b |
| fs2b | `abs:"bid shading" AND abs:feedback` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22bid+shading%22+AND+abs%3Afeedback&... | 2009.09259 win-rate bid shading without min-bid-to-win feedback (full abstract read) | Shading survives without disclosure; motivates a *budget* rather than zero information. No overlap |
| fs3 | `abs:"information design" AND abs:"first-price"` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22information+design%22+AND+abs%3A%22first-price%22&... | 0 hits | Rewritten as fs3b |
| fs3b | `abs:"information design" AND abs:auction` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22information+design%22+AND+abs%3Aauction&... | 11 hits: 2611.07667; 2605.31072 *Comparing Market Mechanism Efficiencies* (dark pools beat lit books via information design; full abstract read); 2601.17267 (full abstract); InfoBid; 2306.06554 and 2105.09375 calibrated click-through; 2010.08990 (full abstract) | Closest remains 2611.07667. 2605.31072 is an other-discipline (finance) analogue for opacity. No credit or training work |
| fs4 | `abs:"self-orchestration" AND abs:agents` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22self-orchestration%22+AND+abs%3Aagents&... | 7 hits: MPT, EoM, 2612.01473, 2605.06898, 2605.03312, 2604.27891, 2505.18946 (abstract snippets) | Only MPT and EoM are market-based; no MPT disclosure follow-up |
| fs5 | `abs:"security-bid" OR abs:"equity bids" OR abs:"royalty auction"` | arXiv API, date (neighbouring field) | https://export.arxiv.org/api/query?search_query=abs%3A%22security-bid%22+OR+abs%3A%22equity+bids%22+OR+abs%3A%22royalty+auction%22&... | 2611.38103 single crossing in DKS security-bid auctions (counterexample to DKS Lemma 5, revenue ranking survives; full abstract read); 1510.00295 | Security-bid theory still being refined; our propositions do not rely on DKS Lemma 5; no learning agents. No overlap |
| fs10 | `security-bid auctions equity royalty information disclosure bidders` | Crossref, relevance (neighbouring field) | https://api.crossref.org/works?query.bibliographic=security-bid+auctions+equity+royalty+information+disclosure+bidders&rows=10 | *Auctions with Signaling Bidders: Optimal Design and Information Disclosure* (SSRN 2022/2025); *Competing sellers in security-bid auctions under risk-averse bidders* (Econ Theory 2026-09) | Titles only (no abstracts in Crossref); rational-bidder economics. Recorded as title-level only |
| fs6 | `abs:"classifier system" AND abs:"bucket brigade"` | arXiv API, date (other discipline: LCS) | https://export.arxiv.org/api/query?search_query=abs%3A%22classifier+system%22+AND+abs%3A%22bucket+brigade%22&... | 1604.07704 ZCS tournament selection (abstract) | Classic credit only; no disclosure |
| fs7 | `abs:"anonymous bidding" OR (abs:collusion AND abs:"bid disclosure")` | arXiv API, date (market design) | https://export.arxiv.org/api/query?search_query=abs%3A%22anonymous+bidding%22+OR+%28abs%3Acollusion+AND+abs%3A%22bid+disclosure%22%29&... | 0 hits | Rewritten as fs7b and fs14 |
| fs7b | `abs:collusion AND abs:"information disclosure"` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3Acollusion+AND+abs%3A%22information+disclosure%22&... | 1302.6556 privacy (unrelated) | No overlap |
| fs14 | `bid information disclosure tacit collusion auctions` | Crossref, relevance (IO / market design) | https://api.crossref.org/works?query.bibliographic=bid+information+disclosure+tacit+collusion+auctions&rows=10 | Bajari–Yeo (NBER w14441; IEP 2009); **Zhu & Song SSRN 4971929**; electricity auctions; JITE tacit-collusion papers | Zhu & Song chased (below); the others are human-bidder IO |
| fs14a | Zhu & Song metadata and abstract | Crossref works API, SSRN, general web search, arXiv abstract | https://api.crossref.org/works/10.2139/ssrn.4971929 ; https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4971929 ; https://arxiv.org/abs/2410.05535 | Crossref has no abstract; **SSRN 403** (05:17:17); web search located arXiv 2410.05535; abstract read via fetch (05:18:14) | **Added to previous work** as the marketing counter-prediction for bottleneck hints (bid-adhering bidders benefit from disclosure) |
| fs8 | `abs:"LLM" AND abs:bidders AND abs:information AND abs:auction` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22LLM%22+AND+abs%3Abidders+AND+abs%3Ainformation+AND+abs%3Aauction&... | 0 hits | Rewritten as fs8b |
| fs8b | `abs:"language model" AND abs:auction AND abs:disclosure` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22language+model%22+AND+abs%3Aauction+AND+abs%3Adisclosure&... | 2608.24662, 2601.19435 ad insertion, InfoBid (abstract snippets) | Only InfoBid relevant (already covered) |
| fs11 | `abs:"algorithmic collusion" AND abs:"language models"` | arXiv API, date (IO / antitrust) | https://export.arxiv.org/api/query?search_query=abs%3A%22algorithmic+collusion%22+AND+abs%3A%22language+models%22&... | 2609.18346 CoT monitoring vs LLM pricing collusion; **2607.26385** correlated residual bids for same-model deployments; 2601.03061 (full abstracts read) | 2607.26385 added as a risk source (residual leakage with a shared base model). No disclosure-for-credit work |
| fs12 | `abs:"market-based post-training" OR (abs:"agent swarm" AND abs:bidding)` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22market-based+post-training%22+OR+%28abs%3A%22agent+swarm%22+AND+abs%3Abidding%29&... | Only 2610.22322 | No indexed MPT follow-up under these terms as of 2026-12-18 |
| fs13 | `abs:"credit assignment" AND abs:auction` | arXiv API, date | https://export.arxiv.org/api/query?search_query=abs%3A%22credit+assignment%22+AND+abs%3Aauction&... | CASI 2610.20293, EoM, 1809.03152 | No overlap beyond EoM |
| fs15 | `multi-agent auction credit assignment` | DataCite, relevance | https://api.datacite.org/dois?query=multi-agent+auction+credit+assignment&page%5Bsize%5D=8 | 1809.03152 | No overlap |
| fs9 | `information disclosure first-price auction learning bidders shading` | OpenAlex, date | https://api.openalex.org/works?search=information+disclosure+first-price+auction+learning+bidders+shading&... | **FAILED** 429 (05:03:54–05:04:00) | Not checked; substituted with fs10 and fs14 (Crossref) and fs3b (arXiv) |
| fs9b | `information disclosure first-price auction learning bidders` | OpenAlex, date | https://api.openalex.org/works?search=information+disclosure+first-price+auction+learning+bidders&... | **FAILED** 429 (05:16:36–05:16:43), single retry only (no high-frequency retries) | Gap recorded |
| ipf1 | "platform discloses to bidders their own certified value but withholds competitors' bids so that first-price bids remain informative and keep passing credit back along a chain of agents" | InsightPro semantic, all domains | `raw/ip_final_sem1.txt` | learning-auctions-pricing-I0338 (credibility-mixed feedback), P0272, P0165 (bidding-strategy recommendation), P0136 | No library entry combines disclosure with credit-bearing bids. P0165 is a neighbour of arm D2 |
| ipf2 | "information leakage about rivals' bids enables bid shading; restricting communication between bidders before the auction to prevent collusion" | InsightPro semantic, learning-auctions-pricing | `raw/ip_final_sem2.txt` | P0328 (discrete FPA correlated equilibria), P0217 (delegated learning agents), P0048 (network auctions; public outcomes disclose information) | No overlap |
| fc1 | Forward citations of 2610.22322 (MPT) | OpenAlex, then Semantic Scholar | api.openalex.org/works?filter=cites:W7222653404 ; api.semanticscholar.org/graph/v1/paper/arXiv:2610.22322 | **FAILED** both (OpenAlex 429 at 05:19:14; Semantic Scholar 429 at 05:19:20) | MPT follow-ups not checked: a residual duplication risk |
| fc2 | Forward citations of 2610.22201 (Gemp et al.) | OpenAlex 429 (05:19:28), then Semantic Scholar | https://api.semanticscholar.org/graph/v1/paper/arXiv:2610.22201/citations | 0 citers (Semantic Scholar, 05:19:35) | Nothing to chase |

### Closest work, side by side

| | Inside the library | Outside the library |
|---|---|---|
| Mechanism | 《202368》 *Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions*: auction-coordinated LLM agents; bids approach value through entry | Gemp et al., *Decentralized LLM Workflows via Sequential Auctions* (2610.22201, 2026-10-15): shading, monopsony collapse, MLP bidders on frozen LLMs, no disclosure arms |
| Concept | 《195042》 *Information Design in Multi-Agent Reinforcement Learning*: learned signalling with obedience constraints, no auctions | Erdogan et al., *Who Should Know What?* (2611.07667, 2026-11-05): inference-time disclosure policies in LLM economies, no credit or training |
| Platform-side rule design | 《183783》 *Learning to Mitigate AI Collusion on Economic Platforms* | Zhu & Song, 2410.05535 (2024-10-07): ad-platform disclosure with bid-adhering advertisers |
| Bidder-side hints | 《182587》 *Leveraging the Hints: Adaptive Bidding in Repeated First-Price Auctions* | Banchio & Skrzypacz, 2202.05947: feedback design flips collusion and competition in FPA |

**Final judgment.** Several components are known separately: disclosure effects in LLM markets, shading and monopsony in bucket-brigade markets, equity-bid value blindness, and anonymous bidding against collusion. We found no work that treats disclosure as a design variable inside market-based post-training, ties it to the bid's role as backward credit, or proposes an own-value certificate plus leakage budget plus phase separation with the handoff/contested and λ-crossover predictions.

**Not checked:**
- OpenAlex search, for the whole run.
- Forward citations of MPT and of Banchio–Skrzypacz.
- SSRN abstracts. The Crossref economics items in fs10 were judged on title only.
