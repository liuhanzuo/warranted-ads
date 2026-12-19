# worklog (raw notes, 2026-12-18)
## Opening survey (step 2)
- Q1 arXiv date "cheap talk LLM agents" OK 12 hits: 2609.16270 Lore+ cheap talk stabilizes; 2607.26120 Werewolf objective misalignment (public cheap talk hides misalignment); 2607.05132 When Agents Lie (private intent/announcement/action, models read announcements as binding vs cheap talk); 2606.07790 Byzantine cheap talk; 2605.01750 talk is cheap negotiation grounding; 2604.09917 Explanatory Equilibrium (probabilistic audits of reasoning artifacts); 2604.04782 Cheap Talk Empty Promise (56.6% deviation); 2602.00970 MixTalk verifiable+unverifiable claims; 2510.20963 MAD as cheap-talk game (ColMAD); 2510.05748 cheap talk stag hunt.
- Q2 arXiv date "auction multi-agent LLM coordination" OK 4 hits: 2610.41044 perimeter defense auction consensus; 2606.02859 Economy of Minds (no communication protocols); 2510.04303 Audit the whisper (collusion incl. first-price auctions).
- Q3 OpenAlex "cheap talk emergent communication mixed-motive reinforcement learning" -> HTTP 429 (twice, 04:3x). Queued in background retry.
- Q4 Crossref "cheap talk communication reinforcement learning agents": SSRN 6884058 Hu & Ouyang 2026 "When Talk is not Cheap: Communication and Agency Problems in LLM Agents" (abstract via Crossref API; SSRN fetch 403); 10.1086/684197 Cheap talk, RL and emergence of cooperation (2015).
- Q5 arXiv date "survey LLM multi-agent communication" -> 429 x4 (also arXiv HTML search 429); S2 curl -> 429. Crossref survey query gave weak hits.
- Q6 DataCite "cheap talk multi-agent reinforcement learning": 2303.10733 Cheap Talk Discovery and Utilization in MARL; 1804.03980 Emergent comm through negotiation.
- Q7 WebSearch "survey LLM MAS communication mechanism design incentives 2026": 2601.15047 Game-theoretic lens survey (incentive-compatible communication protocols listed as future direction); 2502.14321 Beyond Self-Talk survey; 2611.39305 When transparency backfires; 2512.20973 DAO-Agent ZK-verified incentives.
- Q8 WebSearch "LLM agents pre-auction announcements bidding cheap talk mechanism design": 2603.17733 Pre-auction strategic communication (theory); 2605.10059 Strategic Exploitation in LLM Agent Markets (announcements vs escrow-backed warrant!) ; 2511.13193 Cost-effective communication auction; InfoBid 2503.22726; 2507.01413 collusion double auctions.
- Q9 WebSearch "market-based post-training / Economy of Minds follow-up": 2610.22201 Decentralized LLM Workflows via Sequential Auctions (frozen backbone, mirror descent bid learning).
- Q10 WebSearch "benchmark mixed-motive LLM agents communication incentives": CoopEval 2604.15267 (contracts & mediation most effective); M3-Bench 2601.08462 (commitment-action consistency).
- Background queue q1.tsv (arXiv API / OpenAlex): all attempts 429 from 04:37 to 04:56 (5 attempts each w/ backoff). Semantic Scholar curl 429. arXiv HTML search (arxiv.org/search) and search.arxiv.org full-text search WORK -> used as arXiv source (date-sorted via order=-announced_date_first).

## InsightPro (step 3)
- domains "<question>" -> learning-auctions-pricing(1.000), pretraining-objectives, multi-agent-coordination(0.739), cooperation-norms, rlvr-reasoning, agentic-rl, preference-reward-alignment, coop-marl
- domains "non-binding messages / strategic information transmission" -> llm-strategic-negotiation, stackelberg-commitment-design, emergent-communication, ...
- names: mechanism/communication/forecasting/game
- domain multi-agent-coordination (top8 I + P): P0146 credit (15 papers), P0101 dyn. members, P0001 attribution
- semantic problems "self-interested misreport non-binding messages" -> emergent-communication-P0008 (6), stackelberg-commitment-design-P0100, partial-feedback-bandits-P0371
- semantic "decision scoring / conditional predictions" -> stackelberg-commitment-design-I0043 (7)
- entries emergent-communication (all 5 I, 6 P read)
- semantic in learning-auctions-pricing -> I0376, I0403, P0217, I0414 (reverse 2nd price, runner-up marginal)
- semantic in stackelberg-commitment-design (verification/audits) -> I0164 mediated cheap talk, P0135, I0072 (26; spot checks), P0217 (competence reporting w/ verification)
- semantic in multi-agent-coordination (unreliable claims) -> P0134 message trust (2), P0109, P0172
- semantic "LLM promise-breaking" -> llm-strategic-negotiation-I0048 (CTRL-D counterfactual)
- semantic "intention sharing" -> coop-marl-I0178 (incentive channel attacks), multi-agent-coordination-I0167
- semantic cooperation-norms contracts -> P0090, P0033 (25), I0044 Shapley, I0112 (CoopEval, Shapley-Coop)
- lexical "bucket brigade", "decision market", "classifier system": no relevant library match (library lacks EoM/MPT/decision markets/XCS)
- entry full reads: multi-agent-coordination-P0146; stackelberg-commitment-design-I0072, -I0043, -P0217; emergent-communication-P0008, -I0037; learning-auctions-pricing-I0414; llm-strategic-negotiation-I0048; cooperation-norms-I0112
- paper records read: 247186 (Cao 2018), 223027 (adversarial comm 2020), 451796 (Noukhovitch 2021), 458550 (Meir 2026 competence verification), 205969 (test-time compute games), 235421 (CTRL-D), 189137 (Shapley-Coop)

## Step 4 web cross-check (so far)
- arXiv HTML date: "multi-agent LLM reinforcement learning credit assignment" (82 hits; newest 2612.28717 etc. — single-agent multi-turn credit, none mixed-motive)
- arXiv HTML date: "cheap talk reinforcement learning self-interested" -> only 1804.03980
- arXiv HTML date: "cheap talk auction" -> 2606.01250 cheap talk bilateral trade; 2603.17733 pre-auction strategic communication
- arXiv HTML date: "proper scoring rule multi-agent reinforcement learning" -> 2610.22684 AlphaBet; 2610.18614 agent failure prediction calibration
- arXiv HTML date: "decision scoring rule" (quoted) -> 2603.28705 DAO pivotal; 2212.00271 decision-market MARL bandits
- arXiv HTML date: "decision markets" -> 2303.10857 proxy forecasting (deterministic decision rule via proxies), 2103.10011
- arXiv HTML date: "eliciting predictions" decision -> 2611.41843 joint scoring rules
- arXiv HTML date: "announcement bidding LLM agents" -> no results
- fetched abstracts: 2605.10059 TruthMarketTwin (+ HTML intro: warrants, Van Alstyne 2023, Nichols 2026, Parker 2026 audited ad auctions, Mehta 2025a); 2612.12337 Proof-Carrying Context Auctions (random audits of ACCEPTED claims; semantic bidding); 2607.16586 Audited Auctions; 2212.00271; 2303.10857; 2602.14076 Meir; 2610.22201 Sequential auctions (bid shading, credit-conserving Vickrey); 2511.13193 DALA; 2602.02751 SALE (plans as bids, central cost-value scorer); 2604.09917 Explanatory Equilibrium; 2602.12035 Calvano RL cheap talk cycles informative (QUALIFIES I0037); 2511.19405 Advantage alignment LLM; 2406.18872 LM self-play DoND; 2611.30185, 2610.20587, 2610.16621, 2612.26870 (citers of MPT/EoM: none add announcements)
- citing tool (OpenAlex+S2) 429 for 2101.10276 and 2602.14076; used search.arxiv.org full text instead: 2101.10276 -> 24 citers; 1804.03980 -> 100 citers (top 10 by date read as titles); 2602.14076 -> 0 citers; 2212.00271 -> 0; MPT -> 1 citer (2611.30185); EoM -> 25 citers (top 10 titles)
- WebSearch: "Parker Van Alstyne audited advertising auction warrant" -> 2607.16586, 2612.12337, 2605.10059
- crossref: XCS Wilson 1995 doi 10.1162/evco.1995.3.2.149; arXiv rel: 2208.10469 Formal Contracts MARL
- more step-4 reads: 2212.00271 HTML §3.3 (decision scoring = 1/Phi_A * proper score; needs full-support stochastic decision rule; deterministic -> manipulation observed); PCCA HTML intro (audits ACCEPTED claims at random; semantic bidding); MPT HTML chars 9000-18000 (§2.1-2.3)
- arXiv date "counterfactual credit assignment multi-agent LLM": 2609.30734, 2605.14483 COLLATOR, 2604.17693 COSAC (SeqAU), 2603.21563 CCPO/SEPO (self/peer-evaluated credit)
- arXiv date "self-reported confidence routing LLM agents" / "LLM agents bid confidence task allocation": no results
- WebSearch "MARL agents announce forecasts proper scoring before bidding ... counterfactual verification": nothing matching whole setup; 2303.10857, 2212.00271, 2610.22684, 2605.03310 (not relevant)
- crossref: Chen, Kash, Ruberry, Shnayder 2014 TEAC doi 10.1145/2556271 abstract (strict properness needs completely mixed decision strategy)

## Candidate ideas considered
C1 counterfactually-audited warranted ads (+pivot baseline)  <- chosen
C2 declared-dependency credit routing (ad 'why' routes bucket-brigade share to cited supplier; multi-touch attribution) - weaker incentive story (winner indifferent who receives), verification needs ablation counterfactuals
C3 platform information design (Bayesian persuasion by ledger) - violates 'platform makes no decisions' spirit; not about agents' ads
C4 costly ads (money-burning signal) - bid already a costly signal; burning credit wastes learning signal; dominated by warranty

## Final-search overlap and revision (after F1–F10)
- arXiv API `abs:"proper scoring" AND abs:audit` (date) -> **2610.33728 APSM** (Zhou, Zhang, Xu, Wu, 24 Oct 2026). Read abstract + HTML chars 0–14000 and 13500–25500. Platform Top-K selection by reported confidence; selection benefit G; report-independent Bernoulli(eps) IPW audits of all candidates incl. unselected; Clarke pivot; normalized Brier; strict expected truthfulness; audit variance O(1/eps). Static labels, inference-time, no RL. => my original core (IPW audits + pivot + proper score under allocation dependence) is DONE.
- Revision (protocol 6.4): ads used only as control variates in learning/settlement (DR margins, baselines, DR pivot charge) + counterfactual-branch audits in a decentralized bid-as-credit market + shill diagnosis.
- Re-run final search R1–R7 (see SEARCH_LOG §5), then R8–R11:
  - R8 arXiv API: proper scoring+control variate (0), elicitation+doubly robust (0), control variate+incentive (0), control variates+elicitation (0), doubly robust+mechanism design (0), doubly robust+truthful (19, irrelevant: CUPA 2612.16098 etc.).
  - R9 arXiv API: prediction-powered + incentive/strategic/scoring rule (irrelevant); "active statistical inference" -> 2603.27049 *Overcoming the Incentive Collapse Paradox* (sentinel auditing + incentive-aware active statistical inference; human effort; abstract read).
  - R10 WebSearch DR+strategic forecasters -> Witkowski et al. forecasting competitions 2101.01816; performative scoring 2510.21335, 2207.02847 (snippets only).
  - R11 WebSearch self-reported value predictions + DR credit -> **2606.05263 PCCC-RL** (predict credit up front, replay random subset, IPW-correct with recorded selection probabilities; single agent, learned predictor; abstract read) and **2604.22785** (winner-take-all routing biased; contribution signals; DR with known propensities; abstract read); CoMO 2612.10834 (counterfactual message rewards, cooperative; abstract read; found as citer via search.arxiv.org).
- Library check of revised core: conformal-prediction-I0118 / I0116 / I0097 / I0144 (prediction-powered / AIPW with non-strategic predictors), stackelberg-commitment-design-P0039 (self-interested forecasters, missing outcomes). Halves exist; combination not found.
- Variance identity verified numerically (scripts/dr_variance_check.py, seconds on CPU): Var X = s^2/pi + (1-pi)/pi d^2 (0.1593 vs 0.16; 0.431 vs 0.43; 0.0602 vs 0.06); matched-budget dominance d^2 < Var(Delta)+sw^2 confirmed in 3 cases.
- OpenAlex queue q2: still 429 on all attempts as of 05:24.
