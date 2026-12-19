# Ads as Elicited Control Variates: Counterfactually-Warranted Pre-Auction Announcements and Doubly Robust Credit for Mixed-Motive Market-Based Multi-Agent Post-Training

*InsightPro ideate run, 2026-12-18. Main domain: `multi-agent-coordination`. Cross-domain sources: `stackelberg-commitment-design`, `emergent-communication`, `learning-auctions-pricing`, `llm-strategic-negotiation`, `cooperation-norms`, `off-policy-evaluation`, `conformal-prediction`. Marketing concept: **advertising as information disclosure / cheap talk**, with **warranties** (Grossman 1981) as the credibility device.*

> **Revision note (honest record).** The first version of this idea had one core: random inverse-propensity audits of announcements, including losing ones, plus a proper score and a pivot term, so that forecasts stay truthful even though they steer the allocation. The final search found that this core is already published: **APSM, arXiv 2610.33728 (Zhou, Zhang, Xu, Wu, 24 Oct 2026)**. APSM uses a platform Top-K selection by reported confidence, report-independent Bernoulli(ε) audits of every candidate weighted by inverse propensity, a Clarke pivot, normalized Brier scoring, and proves strict expected truthfulness. That part is therefore **adopted and credited, not claimed**. The revised contribution (below) is what APSM and everything else I found do not cover. (a) The outcome being forecast exists only on a counterfactual branch of a sequential, restorable environment. (b) There is no platform allocation, and ads act through peers' revenue-share bids, which opens an MPT-specific "shill" channel. (c) Most importantly, the warranted forecasts are reused **only as control variates** in doubly robust (DR) learning signals and settlement. Under this rule a manipulated ad can add variance but never bias, and the warranty charges each agent exactly the variance its ad adds to the shared learning signal.

## 1. Summary

**Base mechanism.** Market-based post-training (MPT, arXiv 2610.22322) lets independent LLM agents bid sealed revenue shares for the right to act.
- The winning bid also sets how much downstream value flows back to the previous actor (bucket brigade).
- Bids are learned from paired counterfactual branches (winner acts vs. runner-up acts) with a Bradley–Terry loss.
- In the semi-decentralized, mixed-motive setting asked about here, agents also share a public channel, hold private information, and partly pursue local income.

**The marketing move and its risks.** Agents *advertise* before each auction: "I intend to do X, because Y; I expect it to be worth m." In a bid-as-credit market, unregulated ads open two channels:
- **Deterrence:** overclaim, scare rivals into passing, and win at a low share.
- **Shill:** a channel specific to MPT. The previous actor earns a share of the *next* winner's bid, so it gains by advertising strength it does not mean to use; this inflates the winner's bid. A shill never wins, so winner-only warranties (ad-auction audit and warrant designs) never check it.

**The proposal has three layers.**
1. **Counterfactual warranty.** Every ad carries a scalar forecast m_{i,t} of the team window value if *i* acts now.
   - The winner's forecast is resolved on the realized path.
   - Non-winners (the runner-up with probability π_ru, other posters with π_o) are resolved on a restored branch, using the same machinery MPT already runs.
   - Forecasts are settled on the ledger with an inverse-propensity, skill-normalized squared-error score. This is APSM's properness argument, moved to counterfactual outcomes.
2. **Control-variate-only use.** The runner-up's warranted forecast becomes the outcome model in a DR estimate of MPT's counterfactual margin, Δ̂_t = Y_w − [m_ru + (z/π_ru)(Y_ru − m_ru)].
   - Δ̂_t is unbiased for every contested turn whatever the reports, while branches run on only a π_ru fraction of turns.
   - The winner's own forecast serves as its action baseline.
   - A DR pivot charge aligns winners' ledger income with their marginal contribution.
3. **Alignment identity.** Under squared error, the warranty loss (m − μ)² is exactly the excess variance a misreport adds to the DR signal (up to the factor (1 − π)/π). Truthful advertising is therefore both the agent's best response and the variance-optimal control variate. Agents' private information then becomes a measurable compute saving: fewer counterfactual branches at matched variance.

## 2. Problem

**Core problem (main domain): `multi-agent-coordination-P0146`** (15 supporting papers): reinforcement learning for LLM multi-agent collaboration struggles to obtain accurate and stable updates, and team contributions are hard to tell apart. MPT answers with bids as credit shares plus counterfactual branches, which are expensive: two branches per contested turn in the released code. Credit methods published in 2026 (COSAC 2604.17693, CCPO 2603.21563, C3 2603.06859, PCCC-RL 2606.05263) also rely on executed counterfactuals or learned predictors, and all of them assume cooperative agents whose signals are trusted.

**Cross-domain obstacle: `emergent-communication-P0008`** (6 papers): agents with private utilities struggle to communicate reliably. Members 《247186》 (cheap talk works for prosocial negotiators and fails for self-interested ones) and 《451796》 (information transmitted falls as interests diverge). Related verification problems: `stackelberg-commitment-design-P0217` (over-reporting of ability under limited, noisy verification) and `stackelberg-commitment-design-P0039` (self-interested forecasters whose reports change selection, with missing outcomes).

**Why it matters.** Agents hold exactly the information a credit estimator lacks: which tool they hold, what the page they opened says, how likely their plan is to work. If that information can be extracted credibly, it buys better allocation and cheaper, lower-variance credit. If it cannot, ads are worse than useless in a bid-as-credit market, because they distort the prices that also serve as credit shares.

**Key obstacle.** Three obstacles block credible extraction:
- (i) Cheap talk under misalignment is unreliable (Crawford–Sobel; 《247186》; `emergent-communication-I0037`).
- (ii) Forecasts that steer decisions cannot be scored properly when only the chosen action's outcome is observed (Chen, Kash, Ruberry & Shnayder 2014; Wang & Pfeiffer 2212.00271). APSM solves this for static labels; in MPT, a loser's outcome exists only counterfactually.
- (iii) Even honest forecasts from LLMs are inaccurate. In C3 (2603.06859), a critic trained on the same rollouts reaches a rank correlation of only 0.29, against 0.69 for executed counterfactuals. Using forecasts as *substitutes* for branches is therefore biased and fragile. They can safely be used only as *control variates*.

**Status after the web check.** P0146 has advanced in cooperative settings, and DR / IPW correction of predicted credit already exists for non-strategic predictors:
- PCCC-RL 2606.05263: single agent, learned credit predictor, random replay subset.
- 2604.22785: router-selected multi-agent LLMs, contribution signals.
- Library: conformal-prediction-I0116 / I0118.

Nothing found uses *strategic agents' incentivized forecasts* as the outcome model, or studies announcements in learned bid-as-credit markets. P0146 in its mixed-motive form and P0008 for allocation-coupled LLM markets remain open.

## 3. Mechanism

### 3.1 Setting
- N agents with separate parameters. Turns t = 1..T. Public history h_t. Private information z_i.
- Bid grid {0, .2, .4, .6, .8}; 0 = pass. In the released code, if all agents pass the turn reopens at 0.2.
- MPT settlement: v_t = r̂_t + b_{t+1}·v_{t+1}; winner credit c_t = (1 − b_t)·v_t − rent (0.05 in the code).
- Y_{i,t} is the team window value (MPT's branch score: the state delta over H turns, H ≈ 4 as in the code) on the trajectory in which *i* acts at t and all agents then follow their current policies.
- The environment is restorable, as MPT already requires.
- Mixed motives: U_i = λ·team + (1 − λ)·income_i + bonus_i, with λ ∈ [0, 1]. MPT is λ = 1 with no talk.

### 3.2 Turn protocol (platform = rules + ledger, no decisions)
1. **Advertise.** Agent i may post an ad (intent, rationale, m_{i,t}). Intent is a parsable role verb plus target; rationale is free text; m_{i,t} ∈ [0, 1] is a forecast of E[Y_{i,t}]. Rule: *no ad, no bid*.
2. **Bid.** Sealed bids conditioned on h_t, z_i and all ads; the highest bid wins (MPT). The runner-up ru is the second-highest nonzero bidder. The turn is *contested* if ru exists.
3. **Act.** The winner acts. Y_w is read from the realized path over the next H turns. Intent fidelity is logged, not enforced.
4. **Audit.** The platform draws z_ru ~ Bernoulli(π_ru) and, for every other non-winning poster, z_j ~ Bernoulli(π_o). The π values are public constants per role and are drawn *after* the reports, independent of their content. For each audited agent j the platform restores the snapshot, lets j act, rolls H turns, and records Y_j. With π_ru = 1 this is exactly MPT's branch B.
5. **Settle (ledger).**
   - (a) MPT bucket-brigade credit, unchanged.
   - (b) Warranty for every resolved forecast: W_{i,t} = κ_i·[(f_ref − Y)² − (m_{i,t} − Y)²]/π_{i,t}. Here f_ref is a lagged public reference (the audited mean for this role and coarse state bucket from earlier iterations, independent of current reports). Unresolved forecasts receive 0.
   - (c) Optional mixed-motive arm: a DR pivot charge on the winner, P_t = (1 − b_t)·X_ru, with X_ru = m_ru + (z_ru/π_ru)(Y_ru − m_ru). It is absorbed by the platform.

### 3.3 The control-variate-only rule (the core design principle)
An announcement may enter any learning signal or settlement only in a form whose expectation does not depend on the announcement:
- **Bid learning (DR margin):** Δ̂_t = Y_w − X_ru on *every* contested turn, not only on branched ones.
- **Action learning (own-forecast baseline):** A_t = c_t − (1 − b_t)·m_{w,t}. It is fixed before the action, so it adds no bias.
- **Ledger (DR pivot):** E[P_t | h_t] = (1 − b_t)·E[Y_ru] for every m_ru. Negative advertising by the runner-up therefore cannot raise the winner's expected charge.

The *only* place where an ad has a first-order effect is peers' inference-time bids (the allocation). That is exactly where the warranty's properness is needed.

### 3.4 Training
- **Action tokens:** REINFORCE with A_t, replacing MPT's per-agent mean baseline.
- **Bid tokens:** MPT converts each branched contested turn into a preference over bid levels for both bidders. Here the DR margin is used as a signed weight in a pairwise policy-gradient form, L = −Δ̂_t·[log p(b⁺) − log p(b⁻)] plus a KL anchor. Its expected gradient equals the true-margin version for any reports. As arms: hard-label BT on audited turns only, and full MPT.
- **Ad tokens:** policy gradient on U_i including W; at λ = 1, W is pure calibration shaping.
- **Schedule:** MPT's 4 act : 1 bid alternation, with ads trained in the act phase.

### 3.5 Claims
**Common assumptions.**
- (A1) Counterfactual consistency: Y_{i,t} has the same law on the realized path and on a restored branch.
- (A2) Audit draws are independent of reports and outcomes given the role; every π > 0.
- (A3) f_ref is independent of current reports.

**Proposition 1 (properness of the counterfactual warranty; adapted from APSM / Chen et al.).** Under A1–A3, for any strategies of the others, E[W_{i,t} | h_t, report] = κ·[(f_ref − μ_i)² − (m_i − μ_i)²], where μ_i = E[Y_{i,t} | h_t, z_i]. The terms P(role | report)·π_role·(1/π_role) cancel. Consequences:
- The truthful report m_i = μ_i is the unique maximizer and earns ≥ 0, so honest posting is never taxed.
- If G_i bounds what i can gain through others' responses (allocation, the next winner's bid via predecessor credit, pivot charges), equilibrium reports satisfy (m_i − μ_i)² ≤ G_i/κ.

The new element relative to APSM is only that the outcome is generated by restoring the environment, which is why A1 is needed.

**Proposition 2 (unbiasedness under arbitrary ads).** Under A1–A2, E[Δ̂_t | h_t, all reports] = E[Y_w − Y_ru | h_t] and E[P_t | h_t, reports] = (1 − b_t)·E[Y_ru | h_t], for any m_ru. The action baseline is action-independent. Every learning signal therefore keeps MPT's expectation, whatever the ads say.

**Proposition 3 (variance identity / Pigouvian warranty).** Let σ² = Var(Y_ru | h_t) and d = m_ru − μ_ru. Then

Var(X_ru | h_t) = σ²/π_ru + ((1 − π_ru)/π_ru)·d².

The excess variance a misreport adds to the shared bid-learning signal is the warranty's own quadratic loss times (1 − π)/π. Setting κ_ru ∝ (1 − π_ru)/π_ru makes the runner-up pay for exactly the variance externality its ad imposes. The winner is analogous: the residual variance of its action advantage grows with E[(Y_w − m_w)²]. In short, honest advertising is both incentive-compatible and the optimal control variate.

**Proposition 4 (matched-budget dominance).** Compare two schemes with the same branch budget B (realized paths are free):
- *Full branching (MPT-style):* branch the runner-up on B random contested turns.
- *DR:* use all B/π contested turns with audit probability π.

For a scalar gradient coordinate with score-function weight g (turns i.i.d.; Y_w and Y_ru independent given h):

B·[Var_full − Var_DR] = (1 − π)·{E[σ_w² g²] + Var(Δ g) − E[d² g²]}.

So DR wins iff E[d² g²] < E[σ_w² g²] + Var(Δ g). The sign does not depend on π; π only scales the gain. Inaccurate forecasts (C3-style) can make DR lose, and the condition can be checked directly in experiments.

Propositions 3 and 4 were checked numerically (`scripts/dr_variance_check.py`, seconds on CPU). Predicted vs. simulated Var X: 0.16 vs 0.159, 0.43 vs 0.431, 0.06 vs 0.060. The dominance condition behaved as predicted in all three test cases.

**Proposition 5 (shill channel; diagnostic, not a theorem of the method).** Under MPT settlement, the predecessor p's credit increases with b_t. If losing ads are never scored, an ad from p that raises rivals' bids without p winning costs p nothing. Under Proposition 1 it costs at least κ(m − μ)². Prediction: overclaiming by losers that depends on being the predecessor (the **shill index** below), present under winner-only warranties and absent under counterfactual warranties.

### 3.6 How the InsightPro material shaped the mechanism
- `stackelberg-commitment-design-I0072` (26 papers; spot checks against ground truth make truthful reporting a best response) and 《458550》 (minimal verification; truthful reporters never penalized): random audits, and the skill normalization (f_ref) so that honest ads earn ≥ 0.
- `stackelberg-commitment-design-I0043` (7 papers; proper scoring works only under causal-isolation conditions): pointed to the failure point (decisions depend on forecasts) and, via the web, to Chen et al. 2014, 2212.00271 and APSM.
- `emergent-communication-I0037` and 《451796》 (messages become manipulation tools as interests diverge): the λ sweep and the search for MPT-specific channels (shill, deterrence). Calvano et al. 2026 (web) adds a competing "informative cycles" hypothesis, tested in H1.
- `llm-strategic-negotiation-I0048` (CTRL-D: counterfactual payoffs expose deception) and 《235421》: treat MPT's branch as a deception audit, not only a bid-learning device.
- `learning-auctions-pricing-I0414` (pay marginal value over the runner-up; 《205969》): the pivot charge, here made DR so the runner-up cannot move it in expectation.
- `cooperation-norms-I0112` (contracts work only when enforced; 《189137》): the warranty as a ledger-enforced, outcome-contingent contract.
- **`off-policy-evaluation-I0002`** (45 papers; propensity correction combined with outcome models / control variates, SWITCH, DRs, optimized control variates such as member m83303) and **`conformal-prediction-I0157`** (《204743》: IPW and DR calibration correct the selection bias that arises when predictions steer which outcomes are observed): the step from "score the ads" to "use the ads as the outcome model in a DR margin". This turned the APSM overlap into a different contribution.

## 4. Testable predictions
- **H1 (diagnosis).** With unwarranted ads, lowering λ from 1 to 0 should raise:
  - (a) forecast MSE on audited outcomes;
  - (b) the **shill index** E[m − Y | predecessor ∧ loses] − E[m − Y | ¬predecessor ∧ loses], and the **deterrence index** (rival pass rate after an overclaiming winner ad);
  - (c) the drop in task reward below MPT-without-talk.

  Competing hypothesis: informative cycles (Calvano 2026) or LLM honesty priors keep ads informative. If (a)–(c) are all null at every λ, the manipulation motivation is refuted for that setting.
- **H2 (counterfactual audits are needed).** Winner-only warranties remove deterrence but leave the shill index elevated; counterfactual warranties remove both.
- **H3 (unbiasedness in practice).** Inject adversarial ads (a scripted agent with m = 1 always). On a calibration subset with π_ru = 1, the mean of Δ̂ under π_ru < 1 should not shift; only its variance should, by the amount Proposition 3 predicts.
- **H4 (variance identity).** Across checkpoints, the empirical excess variance of X_ru should be linear in the runner-up's audited MSE, with slope ≈ (1 − π)/π.
- **H5 (compute).** At matched branch FLOPs, DR bid learning with π_ru ∈ {0.25, 0.5} should match or beat MPT's full branching in bid-learning sample efficiency and final reward *exactly when* the Proposition 4 condition holds. Both sides of the inequality will be measured and reported.
- **H6 (private information pays).** Agent-forecast DR should beat a platform-critic DR (a public-information critic trained on the same audited branches; library-style prediction-powered correction) when the environment has decision-relevant private information (private corpus shards or tools). The two should tie when there is none.
- **H7 (allocation and performance).** With decision-relevant private information, warranted ads beat MPT-without-talk on allocation regret (on audited pairs) and on task reward at every λ. The gap should grow with how decision-relevant the private information is.

## 5. Difference from the closest work
| Work | What it does | What this proposal adds |
|---|---|---|
| **APSM 2610.33728** (closest) | platform Top-K selection by reported confidence; report-independent IPW audits of all candidates; Clarke pivot; normalized Brier; strict truthfulness; static labels; inference time | no platform allocation (peers' bids allocate); outcomes only on restored branches; revenue-share shill channel; forecasts reused as DR control variates for RL post-training; variance identity; matched-budget compute saving |
| MPT 2610.22322 (base) | revenue-share bids, bucket brigade, counterfactual BT bid learning; cooperative; no channel | warranted ads under mixed motives; branches double as audits; DR margins on all contested turns with π-fraction branching |
| PCCC-RL 2606.05263 | single language agent; predicted credit; random replay subset; IPW correction | predictor = strategic agents' incentivized forecasts holding private information; multi-agent market; properness + alignment identity |
| 2604.22785 Marginal-contribution PG | router picks one agent's output; winner-take-all biased; contribution signals; DR with known propensities | no router; outcome models elicited from agents; strategic manipulation analysed; bid-as-credit |
| C3 2603.06859; COSAC 2604.17693; CCPO 2603.21563; CoMO 2612.10834 | cooperative counterfactual credit (executed rollouts, LOO, counterfactual message rewards) | mixed motives; credit signals that stay unbiased under strategic ads; fewer rollouts via elicited control variates |
| Wang & Pfeiffer 2212.00271; Chen et al. 2014 | decision scoring needs full-support decisions | deterministic allocation kept proper via counterfactual audits |
| 2610.01514 | counterfactual audits + proper score for one LLM's factor reports; report-independent audits | multi-agent market; audits of losers' value claims; reuse in learning signals |
| PCCA 2612.12337; Audited Auctions 2607.16586; TruthMarketTwin 2605.10059; CARP 2607.28330 | warrants and audits of **accepted** claims in ad and agent markets | audits of **non-winning** claims (needed against shills); learned agents; credit use |
| Prediction-powered / AIPW library entries (conformal-prediction-I0116, I0118) | non-strategic ML predictions as outcome models with label correction | predictions are strategic; the scoring rule makes truthful = variance-optimal |
| Incentive Collapse 2603.27049 | sentinel auditing to elicit human effort + incentive-aware active statistical inference | forecasts (not effort) from learning agents; allocation market; counterfactual outcomes |

## 6. Previous work (read depth stated honestly)
1. **Xu et al. *Learning Self-Orchestration in Decentralized Agent Swarms* (MPT, arXiv 2610.22322, Oct 2026).** Full local text plus HTML chars 0–3000 and 9000–18000 through the reading tool; code files listed in SEARCH_LOG.
2. **Zhou, Zhang, Xu, Wu. *Strategic Calibration in LLM Multi-Agent Systems: Audited Pivot Scoring for Truthful Elicitation* (APSM, arXiv 2610.33728, 24 Oct 2026).** Abstract plus HTML chars 0–25500 (intro, model, mechanism, theorem statement). Closest outside work.
3. **Meng et al. *Calibrated Counterfactual Replay for Language Agents* (PCCC-RL, arXiv 2606.05263, ACML 2026).** Abstract.
4. **Ben-Gal & Tong. *Marginal-Contribution Policy Gradients under Filtered Feedback for Multi-Agent LLMs* (arXiv 2604.22785).** Abstract plus a WebSearch snippet of the DR appendix.
5. **Chen et al. *The Trace Is the State* (C3, arXiv 2603.06859).** Abstract (critic rank correlation 0.29 vs 0.69 for executed counterfactuals).
6. **Wang & Pfeiffer (arXiv 2212.00271, 2022).** HTML chars 0–5000 and 15000–27000.
7. **Chen, Kash, Ruberry, Shnayder (ACM TEAC 2014, doi 10.1145/2556271).** Abstract via Crossref.
8. ***How the Audit Rule Shapes Faithful Factor Explanations in LLMs* (arXiv 2610.01514).** Abstract plus HTML chars 2469–8469.
9. **PCCA 2612.12337** (HTML 531–7531); **TruthMarketTwin 2605.10059** (HTML 3243–9243); **Audited Auctions 2607.16586** (abstract).
10. **《458550》 Meir, Wagner, Ben-Porat (AAMAS 2026, arXiv 2602.14076).** InsightPro card, abstract, HTML chars 0–5000.
11. **《247186》 Cao et al. 2018; 《451796》 Noukhovitch et al. 2021; 《205969》; 《235421》 CTRL-D; 《189137》 Shapley-Coop; 《204743》 Counterfactual Online Conformal Prediction.** InsightPro cards only.
12. Abstracts only: Calvano et al. 2602.12035; CoMO 2612.10834; Incentive Collapse 2603.27049; COSAC 2604.17693; CCPO 2603.21563; Sequential Auctions 2610.22201; Economy of Minds 2606.02859; SALE 2602.02751; Explanatory Equilibrium 2604.09917; CARP 2607.28330.
13. WebSearch snippets only: Witkowski et al. forecasting competitions (2101.01816); performative proper scoring (2510.21335, 2207.02847).

## 7. Validation sketch (what is decided and what is not)
- **Stage 0 (estimator only, CPU).** Synthetic margins and forecasts with controlled error: confirm Propositions 2–4 at scale (a toy check is already in `scripts/`).
- **Stage 1 (mechanism dynamics).** A restorable text or grid "relay-crafting" task with 3 roles and private recipe/inventory knowledge, using small LLMs, run as a submitted training job, never on the development machine. Maps H1, H2 and the q–κ–variance frontier.
- **Stage 2.** MPT's deep-research setting (3 small agents) with private corpus shards or tools per agent; λ and role bonuses create local incentives. Crafting if the budget allows.
- **Arms:**
  - A0 MPT;
  - A1 + cheap talk;
  - A2 + winner-only warranty;
  - A3 + counterfactual warranty (π_ru = 1, APSM-style adapted);
  - **A4 = A3 + DR margins at π_ru < 1 + own-forecast baselines (main)**;
  - A5 = A4 + DR pivot charge (λ < 1);
  - A6 platform-critic DR (same π, critic instead of ads);
  - A7 PCCC-RL-style learned-predictor DR;
  - A8 COSAC / CCPO / CoMO at λ = 1;
  - A9 Advantage Alignment at λ < 1 (optional).
- **Sweeps:** λ ∈ {1, 0.5, 0}; π_ru ∈ {0.25, 0.5, 1}; π_o ∈ {0.05, 0.1}; κ ∝ (1 − π)/π vs. constant.
- **Metrics:** task reward; allocation regret on audited pairs; forecast MSE / ECE; shill and deterrence indices; mean and variance of Δ̂ (bias check on the π = 1 subset); both sides of the Proposition 4 inequality; action-gradient variance; branch FLOPs.
- **What would change my judgment:** H1 null at all λ; A2 ≈ A3 on the shill index; A4 ≤ A3 at matched FLOPs together with a failed Proposition 4 condition; A6 ≈ A4 everywhere (the private-information claim fails); reward falling as κ grows.
- **Undecided:** H; κ schedule; f_ref design; whether ad and action tokens share a reward; exact environment and model size; compute budget.

## 8. Failure conditions (could overturn the core hypothesis)
1. Unwarranted ads stay calibrated and harmless at every λ, so there is nothing to fix on the incentive side (the DR compute saving could still stand at λ = 1).
2. LLM forecasts are too inaccurate (C3: 0.29 rank correlation for a learned critic). The Proposition 4 condition then fails at every π, and DR costs more than branching.
3. A platform critic matches agent forecasts (A6 ≈ A4). Then incentivized elicitation is unnecessary and the work reduces to PCCC-RL-style DR.
4. Counterfactual consistency (A1) fails: non-deterministic tools, or imperfect restoration of agent memory. Branch outcomes are then biased, and so are warranties and DR margins.
5. The κ needed for near-truthfulness distorts actions (agents act to fulfil their forecasts, a performative effect), or 1/π warranty variance destabilizes ad learning.
6. Manipulating peers' inference-time bids remains profitable despite the warranty (G_i large relative to affordable κ); for example, collusive bid rotation coordinated through ads.
7. Winner-only warranties match counterfactual ones (no shill effect at feasible scale).

## 9. Novelty check and honest self-assessment
**Searches.** Opening survey, cross-check, final search, and a re-run of the final search after the overlap was found; see SEARCH_LOG.md. OpenAlex and Semantic Scholar returned 429 throughout, and the arXiv API returned 429 for most of the run before recovering. arXiv HTML, arXiv full text, Crossref, DataCite and WebSearch were used instead.

**Closest work.**
- Outside the library: **APSM 2610.33728** (same elicitation core, static, platform-allocated); PCCC-RL 2606.05263 and 2604.22785 (DR / IPW-corrected predicted credit, non-strategic); MPT (setting).
- Inside the library: stackelberg-commitment-design-P0039 / I0043 / I0072, 《458550》 (strategic forecasting and verification), and conformal-prediction-I0116 / I0118 / I0157 and off-policy-evaluation-I0002 (DR with non-strategic predictors). The library holds both halves but not their combination.
- **Outside work is closer** than anything in the library.

**Already-done test.**
- Already done: IPW-audited proper scoring with a pivot under allocation dependence (APSM); DR correction of predicted counterfactual credit with random replay (PCCC-RL); warrants for accepted claims in agent markets.
- Not found: the following four, combined —
  - strategic agents' warranted forecasts used as DR control variates in multi-agent RL;
  - the variance identity linking warranty loss to learning-signal variance;
  - counterfactual-branch audits in a decentralized bid-as-credit market;
  - the predecessor shill channel.

**Assessment.**
- *Upside:* a design principle for using self-interested agents' talk in learning systems (use it only as a control variate and charge for the variance it adds), and a concrete way to turn private information into fewer counterfactual rollouts in MPT. This speaks to P0146 under mixed motives and to MPT's own stated cost limitation.
- *Weakest links:* each proposition is elementary, so the weight rests on experiments (H3–H6) and on the clarity of the principle. The DR saving depends on forecast accuracy, which C3 suggests may be poor for small LLMs. The shill effect may be small.
- *Verdict:* conditional paper potential. Solid if H5 or H6 shows a real compute or variance gain, or H1/H2 show a sizable shill effect. If only the diagnosis holds, it is a workshop-level result.

## 10. Why this was chosen as Top-1
Four candidates were developed (SEARCH_LOG §2):
- **C2** (dependency-declaring ads route credit) has a weak incentive story.
- **C3** (platform information design) violates "the platform makes no decisions".
- **C4** (money-burning ads) is dominated by bids and warranties.
- **C1** survived and, after the APSM overlap, was narrowed to the part nobody has done: ads as *elicited control variates* in a decentralized bid-as-credit market.

It is the only candidate that touches all three things the question asks about:
- bids: DR margins for bid learning;
- allocation: credible ads inform peers' bids;
- credit and incentives: own-forecast baselines and the DR pivot.

It also reuses MPT's existing branch machinery, and it has a falsifiable quantitative signature (Propositions 3–4) besides the behavioural one (the shill index).
