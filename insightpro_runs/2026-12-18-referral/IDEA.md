# Pay for Lift, Not for Last Touch: Blind-Audited Referral Commissions for Market-Based Post-Training of Mixed-Motive Agent Swarms (LiftRef)

Run: InsightPro ideate protocol (single agent, web-search draft v3), 2026-12-18. Main InsightPro domain: `learning-auctions-pricing` (Learning in auctions, pricing and network diffusion mechanisms). Cross-domain sources: `coop-marl`, `stackelberg-commitment-design`, `selective-prediction-defer`, `multi-agent-coordination`.
Notation: 《numeric id》 = InsightPro paper id. "Read" means the text was actually obtained through the reading tool or a local copy; anything else is marked as abstract-level or inference.

---

## 1. One-paragraph summary

In market-based post-training (MPT, arXiv 2610.22322) each LLM agent can say only "me, at share b" or "not me" (bid 0). It cannot say *who* should act. We add a referral channel: an agent can **nominate** another agent (free, used only when everyone passes) or **sponsor** it (a sealed referral bid that competes in the auction; if it wins, the referee acts). Referrers earn a commission. The core claim is that **how the commission is settled decides whether referral helps the swarm or becomes a reward-hacking channel**. Paying *last-touch* (a share of the referee's credit whenever a referred agent acts) is the agent-swarm version of affiliate "cookie stuffing". Ledger-trained agents should learn referral spam and reciprocal rings from it. We instead pay the referrer κ times the **incremental team return of its referral over what the market would have done without it** (a Clarke-pivot lift). The lift is measured by **blind, randomly sampled restore-and-branch audits** that reuse MPT's counterfactual machinery, with a randomized choice of which branch continues as the real trajectory. The estimate is doubly robust (a learned lift predictor plus an inverse-propensity audit correction). The commission is signed, penalties are burned and payouts are capped. We argue, and propose to test, four things:
- With this settlement, spam, reciprocal rings, identity splitting and baseline sandbagging have non-positive expected payoff.
- Referral decisions stay aligned with the team objective even when agents learn only from their own ledgers plus local incentives, which is the mixed-motive, semi-decentralized setting.
- Audited referrals give the swarm a targeted way to test agents that have locked themselves into passing. MPT's runner-up-only counterfactuals can never test such agents.

## 2. Problem

### 2.1 Core problem (InsightPro) and why it transfers
- **learning-auctions-pricing-P0048** (22 supporting papers; returned by `domain`, `semantic` and `entry` calls in this run): "Social network auctions struggle to reconcile sufficient diffusion, truthful reporting, resistance to false identities, privacy, and seller non-deficit because diffusers control participation opportunities, while diffusion rewards and fabricated nodes change payments and payoffs."
- **Structural transfer.** In a referral-enabled MPT swarm, the referrer controls a *participation opportunity*: who takes the turn. The referral reward changes payoffs. Colluding or cloned agents (MPT itself scales by copying agents, up to 12) can fabricate referral flows to farm rewards. The obstacle is the same: compensate the diffuser/referrer enough to share what it knows, without making fabricated or uninformative referrals profitable.
- **Web check (Section 6.2).** The static single-item problem keeps advancing:
  - PDM, arXiv 2605.17221 (May 2026), gets IC + non-negative revenue + constant-approximate efficiency on path graphs, and its collusion-proof variant trades off revenue.
  - GPR (Jeong & Lee, GEB 2024) is groupwise collusion-proof and Sybil-proof.
  - STM/SCM (arXiv 2211.01984) shows that every Sybil-proof mechanism has worst-case efficiency zero.

  We found no work on referral incentives among *learning* agents in a *sequential*, credit-assigning market. P0048 is therefore unsolved in the form needed here. We deliberately do **not** claim dominant-strategy collusion-proofness. Our guarantees are in expectation and conditional on audit blinding.

### 2.2 Secondary problems that the same mechanism acts on
- **selective-prediction-defer-P0016** (29 papers): deferral policies suffer from unobservable expert competence, from coupling between allocation and learning, and from selection bias in observational estimates. A referral is a deferral to a peer whose competence is also being learned. MPT's allocation decides which agent gets training data.
- **learning-auctions-pricing-P0127** (24 papers): bids determine feedback visibility, so censoring follows. In MPT, a bid-training pair exists only for *contested* turns, meaning the runner-up bid was nonzero (paper Section 2.3; repo `counterfactual_driver.py`). An agent that has learned to pass in a state is never evaluated there. Its passing is self-confirming: a **pass lock-in**.
- **coop-marl-P0025** (40 papers): attributing team returns to individuals under information asymmetry. Referral is how an agent with private information transfers it into allocation.

### 2.3 Why it matters for the user's setting
The setting is semi-decentralized: a public channel and a light platform that keeps only rules and the ledger. Agents share a goal but hold private information and local incentives. MPT's bid learning compares counterfactual branches by **team** environment return. That is a cooperative assumption: the trainer sees the team return and imposes it on every agent's bid head. If agents learn from their **own ledgers** instead, as they would when owned by different parties or when evaluated on local KPIs, two things follow:
- Rewarding only the selected agent is biased. Ben-Gal & Tong, arXiv 2604.22785, prove that winner-take-all maximizes the agent's own expected reward from being selected, and that the bias equals the reward it takes from competitors.
- Any referral reward becomes something to optimize in its own right.

The gap between "team-return-trained" and "ledger-trained" swarms is the alignment problem. Referral is where private information can enter the allocation.

## 3. Mechanism (LiftRef)

### 3.1 Base: MPT as actually implemented
Facts we rely on, read from paper.txt and the official repo copy:
- Bid levels L = {0, .2, .4, .6, .8}. Level 0 means pass. If everyone passes, the turn reopens with synthetic 0.2 floor bids and a random tie-break (repo `auction.py`). The highest bid wins and that agent acts.
- Revenue-share settlement: v_t = r̂_t + b_{t+1} v_{t+1}, and the actor's credit is (1−b_t)v_t. The winner pays rent ρ = 0.05 (code only). Losers get 0.
- Actions are trained with REINFORCE and a per-agent mean baseline.
- Bids are trained with a Bradley–Terry loss on counterfactual pairs:
  - Restore the snapshot.
  - Resample the winner's bid response until the runner-up wins (paper: up to 3 tries; code: 6).
  - Run both branches (paper: to the end of the episode; code: 4 more turns).
  - Prefer the branch with the higher team return.
- Training alternates 4 action iterations with 1 bid iteration.

### 3.2 Referral channel (sealed)
Each agent's bid response becomes y_{i,t} = (b_{i,t}, τ_{i,t}, m_{i,t}):
- τ_{i,t} = i: ordinary MPT self-bid.
- τ_{i,t} = j ≠ i with b_{i,t} = 0: **nomination**. Used only when every agent passes. The reopened turn goes to the most-nominated agent instead of a random one. Price: MPT floor.
- τ_{i,t} = j ≠ i with b_{i,t} > 0: **sponsorship**. The sponsored bid competes in the auction. If it wins, j acts. To block "sponsor-and-skim", where a sponsor sets a high pass-back price on someone else's turn to collect it as the previous actor, a sponsored turn clears at the **second-highest bid among the other agents** (floor if none). The sponsor's bid decides allocation only. The sponsor pays the rent ρ.
- m_{i,t}: an optional public message. It is free cheap talk and never paid.

Referral targets go only to the platform and are disclosed after settlement. The audit coin (below) is never disclosed.

### 3.3 Settlement: Clarke-pivot lift, blind audits, doubly-robust estimate

**Lift definition.** Take a sponsored (or nominated) turn t with referrer s, referee j and continuation horizon H (MPT's branch length):

  Δ_t = E[G_t^H | auction with s's referral] − E[G_t^H | auction with s's response replaced by pass],

where G_t^H is the team environment return from t over H turns. The baseline is **"the referrer said only 'not me'."** It contains no off-path action of the referrer itself, which removes a sandbagging exploit (Section 3.5).

**Audits.**
- With hidden probability q_t, the platform snapshots the state before the action. It runs the honored branch (j acts) and the held-out branch (the auction re-cleared with s passing, so actor k_t acts) under common random numbers, using MPT's `CounterfactualBranchDriver`. It observes Y_t = G^H(honored) − G^H(held-out).
- **Randomized mainline assignment.** On audited turns, a fair hidden coin decides which of the two branches continues as the real episode. Its actions then receive action credit. The held-out actor's behaviour is therefore on-path half the time and cannot be sandbagged for free.

**Estimate.** A doubly-robust estimate, following the corrected estimator of 2604.22785 (Theorem 2) and the sentinel-audit IPW of 2603.27049:

  Δ̃_t = f_φ(x_t) + (Z_t/q_t)·(Y_t − f_φ(x_t)),

- f_φ is a lift predictor trained **only on audited Y**. This is the PIE idea of learning a mapping from features to experiment-identified incrementality (2607.09608). Training on audited samples only avoids the winner-selection bias noted by 2007.04002.
- Its input is x_t = (bids, referee id, step, public state summary).
- f_φ ≡ 0 gives pure IPW.

**Commission and funding.**

  C_t = κ·Δ̃_t − c,  with κ ∈ (0,1] and a small referral fee c (same scale as rent).

- **Positive part.** Paid by the referee up to a cap α·(1−b_t)v_t. This is affiliate practice: the merchant pays a capped share of the sale. Any remainder comes from a platform pool funded by a flat fee on positive credits.
- **Negative part.** Charged to the referrer up to a per-episode referral bond, and **burned**. Nobody profits from someone else's bad referral.
- **One payee per turn.** Only the winning sponsor (or the plurality of nominators, split equally) is paid, so duplicating identities cannot multiply one turn's commission.

**Baseline we argue against.** Last-touch: C_t^LT = κ·(1−b_t)v_t whenever a sponsored or nominated referee acts.

### 3.4 Learning (ledger-only, decentralized)
- **Action.** Unchanged MPT REINFORCE on the agent's own ledger credit. The referee's credit is net of the commission it paid.
- **Bid and referral heads.** MPT's Bradley–Terry loss on contested and audited-sponsored turns, but each pair is ordered by **the agent's own ledger difference** between the branches: U_i(A) − U_i(B). U includes profit, commissions, rent and, in mixed-motive variants, a private local-KPI bonus ψ for acting. The **team-trained** arm (MPT default ordering by team return) is kept as a reference.
- **Referral-induced exploration.** Suppose an audited sponsorship or nomination of j has Y_t > 0, and j had itself bid 0 (pass). Then j gets a Bradley–Terry pair: (a resampled nonzero-bid response) ≻ (its pass response). This is the only route by which a locked-in passer receives bid feedback in states where nobody else contested.
- **Budget.** Audits reuse MPT's bid-iteration counterfactual budget (code: up to 4 contested turns per episode, 1 in 5 iterations). Sponsored turns are sampled into that budget at rate q, with q tuned by the square-root allocation rule of 2604.22785, Appendix B.

### 3.5 Incentive properties
These are stated propositions to be proved formally. The conditions are explicit.
- **P1 (incrementality / no cookie stuffing).**
  - Condition: Z_t is independent of (Y_t, f_φ(x_t)) given the referrer's information.
  - Result: E[C_t | info] = κ·E[Δ_t | info] − c for any predictor f_φ, including a manipulated one.
  - Consequence: a referral to an agent that would have acted anyway ("organic conversion": k_t = j) has Δ_t = 0 and earns −c. Uninformative referrals earn κ·E[Δ] − c. Under last-touch, E[C^LT] > 0 whenever the referee's expected credit is positive, independent of Δ, so blanket referral of the highest-earning agent is profitable.
- **P2 (rings, cartels, Sybils).**
  - For any coalition, the summed expected commission is κ·Σ E[Δ] − c·(number of referrals). Internal funding transfers cancel and penalties are burned.
  - Reciprocal referral patterns that do not raise team return therefore have non-positive expected value.
  - Splitting into identities cannot multiply one turn's commission.
  - This addresses Economy of Minds' observation that cartels with non-negative aggregate drift can persist (2606.02859, Appendix C.5).
- **P3 (sandbagging).**
  - The pivot baseline excludes the referrer's own off-path actions. This removes "act badly in the baseline, then refer" exploits.
  - The held-out actor k could still sandbag to inflate a partner's lift. With blinding (sealed targets, hidden Z) and randomized mainline assignment, its held-out actions are executed for real with probability ½, costing its own action credit and the team return.
  - We *measure*, rather than assume, whether this cost outweighs a cartel's κ-share. Ablations: reveal Z; remove mainline randomization.
- **P4 (mixed-motive threshold).**
  - Setup: agent s would otherwise pass; a private bonus ψ accrues to acting agents; s is not the actor.
  - s refers j iff κ·E[Δ] − c − ρ ≥ (change in s's own chain income). With ψ, the default winner k loses ψ when displaced, so k's resistance is predictable.
  - Prediction: referral precision and rate show a threshold in κ/ψ.
- **Not claimed.** The referral commission does **not** fix over-participation by default winners under ledger-only training (the winner-take-all bias of 2604.22785). We report it and keep it separate.

### 3.6 Where the borrowed insights enter
- **learning-auctions-pricing-I0186** (20 papers; member m40759 = 《40759》 Customer Sharing in Economic Networks with Costs, IJCAI 2018):
  - Insight: pay diffusers by the marginal effect of their diffusion on outcomes, computed counterfactually.
  - The library's own condition is that this works only when "counterfactual social welfare under different information-diffusion states can be computed".
  - MPT's restore-and-branch makes that computable on sampled turns. We replace exact welfare with an unbiased audited estimate.
- **learning-auctions-pricing-I0057** (3 papers; 《417226》 Lift-Based Bidding in Ad Selection, AAAI 2016):
  - Insight: allocate and pay for incremental action probability, not for overall post-impression action probability.
  - This is the "lift, not last touch" principle. Marketing evidence from the web check: Berman 2018 shows last-touch overincentivizes exposure; Edelman & Brandi 2015 study affiliate rule-violation enforcement.
- **stackelberg-commitment-design-I0072** (26 papers):
  - Limited ground-truth spot checks can anchor truthful payments.
  - The library's scope note says peer prediction alone cannot exclude no-effort equilibria under cheap coordination. The public channel *is* cheap coordination.
  - Hence: no peer-agreement payments. Audits use environment ground truth. PROVE (2611.34215) is independent evidence that peer verification rewarded by outcomes drifts into collusion.
- **coop-marl-I0142** (52 papers): counterfactual/difference rewards as individual signals. The web check refined this through 2604.22785: contribution signals leave the cooperative expected gradient unchanged and only reduce variance. The commission matters only once agents learn from their own ledgers. This is why the alignment claim is framed around ledger-only learning.
- **multi-agent-coordination**, 《202368》 Economy of Minds: successors pay predecessors, and its theory leaves surviving cartels possible (Appendix C.5). This motivated burned penalties and the explicit cartel metrics.
- **learning-auctions-pricing-I0414** (《205969》 Test-Time Compute Games): pay the marginal value relative to the runner-up. This supports measuring lift against the *re-cleared market* rather than against a fixed default.
- **learning-auctions-pricing-I0242** (representative-bidding coalitions in repeated second-price auctions): a *risk* our design must survive. Sponsorship could become a bid-rigging device that lowers clearing prices and starves upstream credit. Second-price clearing of sponsored turns and the price/upstream-credit metric below are the response.

## 4. Previous work, and what remains new

| Work | Read depth | Overlap | Difference |
|---|---|---|---|
| MPT, Xu et al., arXiv 2610.22322 (Oct 2026); not in InsightPro | Full text (local paper.txt + official code); HTML range 13672–15472 via reading tool | Base auction, bucket-brigade credit, restore-and-branch BT bid learning | No referral channel. Bids trained on team return. Only runner-up flips, so passers are never evaluated. No mixed-motive or collusion analysis. |
| Ben-Gal & Tong, *Marginal-Contribution Policy Gradients under Filtered Feedback for Multi-Agent LLMs*, arXiv 2604.22785 (v3 Nov 2026); not in InsightPro | Abstract + intro (chars 0–6000) + Appendix B (57300–60800) | Winner-take-all bias; contribution signals; learned contributions plus randomly sampled exact counterfactual evaluations with IPW correction and square-root allocation. **Our estimator is theirs.** | Cooperative variance reduction for routed/collaborative agents. No payments between self-interested agents, no referral channel, no blinding, no collusion, sandbagging or Sybil analysis, no sequential bucket brigade, no lock-in. |
| Qi et al., *Economy of Minds*, 《202368》 arXiv 2606.02859 | Abstract + Appendix C.5 via reading tool; keyword scan of the downloaded HTML | Auctions for the right to act; successor pays predecessor; cartel survival analysis | Frozen weights, fixed bids, prompt evolution. No referral and no counterfactual settlement. |
| Gemp et al., *Decentralized LLM Workflows via Sequential Auctions*, arXiv 2610.22201 (Oct 2026) | Abstract + intro + conclusion range 42800–44400 | Self-interested bidders on a bucket-brigade market; first/second/credit-conserving-Vickrey auctions | Frozen LLMs, trained bidding networks only. Lists fine-tuning on profit and collusion robustness as future work. No referral. |
| Li, Hao, Zhao & Zhou, *Customer Sharing in Economic Networks with Costs*, 《40759》 arXiv 1807.06822 | Abstract (reading tool) + InsightPro card | Pays intermediaries by counterfactual marginal effect | Static single sale, known costs, exact counterfactual welfare. Our counterfactuals are sampled and strategic agents are learners. |
| Li, Hao, Zhao & Zhou, *Mechanism Design in Social Networks* (IDM), 《408216》 arXiv 1702.03627 | Abstract + card | Rewards propagators by the payment increment they generate | Static; allocation-pivotal; no outcome lift. |
| GPR (Jeong & Lee, GEB 2024); PDM, arXiv 2605.17221; STM/SCM 《457176》 | Survey/abstract level | Collusion-proof and Sybil-proof referral rewards; impossibility trade-offs | Static auctions with known valuations. Guarantees are dominant-strategy, while ours are in expectation under audits. |
| Chang et al., arXiv 2007.02382 (cloned Vickrey society) | Abstract | Local economic transactions aligned with the global optimum | Requires clones; no referral; no LLMs. |
| Berman 2018 (Marketing Science); Edelman & Brandi 2015 (JMR); Konitzer, arXiv 2607.09608; Lewis & Wong, *Incrementality Bidding & Attribution* | Abstracts (Crossref / arXiv) | Last-touch free-riding; holdout-measured incrementality; individual-level incrementality prediction | Human marketing with no learning agents. We transfer the principle and the PIE-style predictor. |
| Sentinel audits, arXiv 2603.27049; Compensation Design, arXiv 2607.14438 | Abstracts | IPW-corrected audit payments; marginal-contribution payment rules | Human effort and opt-in games, not sequential agent swarms. |
| LIO, arXiv 2006.06051; CCPO, arXiv 2603.21563; PROVE, arXiv 2611.34215 | Abstracts | Agents paying agents; removal-counterfactual credit; verified-evidence RL against collusion | No referral channel or audited commissions. |

**What we claim is new** (the core contribution in one sentence): *the first referral channel for learned market-based agent swarms, with a settlement rule (Clarke-pivot lift, blind paired audits with randomized mainline assignment, doubly-robust estimate, signed/burned/capped commissions) under which referral stays aligned with the team objective for ledger-trained agents and resists farming, rings and sandbagging, plus referral-induced counterfactuals that break MPT's pass lock-in.*

**What is not new.**
- Paying by marginal or pivotal contribution (Clarke/VCG, CSM, difference rewards).
- The audited IPW/doubly-robust estimator (2604.22785; 2603.27049).
- The lift-over-last-touch principle (marketing).

## 5. Validation sketch (to be decided in detail later)

**Testbeds.**
- MPT's three tasks: MineStudio crafting, VLN-CE R2R, OpenResearcher.
- Mixed-motive variants (design not final):
  - **Private observation slices.** For example, Miner alone sees underground ore; in deep research, each agent alone sees its own tool outputs. The public channel is available.
  - **Private act bonus** ψ ∈ {0, 0.1, 0.3} × mean turn credit.
  - **Owner groups of 2–4 clones**, for ring and Sybil tests.
  - **"Shy agent".** One role's SFT demonstrations are biased toward passing.

**Arms.**
1. MPT team-trained, no referral.
2. MPT ledger-trained, no referral.
3. + cheap-talk referral (unpaid).
4. + last-touch commission.
5. + allocation-pivotal commission from bids only (IDM/GPR-style, no outcome).
6. + realized-outcome escrow bounty.
7. **LiftRef** with q ∈ {0.1, 0.25, 1}.
8. LiftRef ablations: Z revealed; no mainline randomization; unsigned max(0,·) commission; default-response baseline instead of pass-pivot; no f_φ (pure IPW).
9. Team-trained + LiftRef channel (reference).

**Metrics.**
- Task return at matched training FLOPs.
- Referral rate and referral **precision** P(Y>0 | audited referral).
- Commission–lift calibration.
- **Ring index**: reciprocity of the referral graph restricted to Y ≤ 0 referrals.
- Clone-group commission share.
- **Off-path quality gap**: return of a held-out actor's branch actions vs its on-path actions at matched states.
- Mean clearing price and upstream credit share (bid-rigging check).
- Shy-agent participation share and recovery time.
- Extra branch turns per episode.

**Predictions** (what would confirm the hypothesis):
- (H1) With last-touch, ledger-trained agents converge to high referral rates with precision near the base rate, and rings appear in clone groups. LiftRef keeps precision well above base rate with near-zero rings.
- (H2) In mixed-motive variants, LiftRef + ledger training recovers a substantial part of the gap between ledger-trained and team-trained MPT. The size is a hypothesis, not a result.
- (H3) The shy agent stays locked in under MPT and recovers under LiftRef.
- (H4) Revealing Z or removing mainline randomization produces a measurable off-path quality gap and commission inflation.
- (H5) Referral rate and precision show a threshold in κ/ψ.
- (H6) Clearing prices and upstream credit share do not collapse.

**Results that would make us revise:** see failure conditions in IDEAS.json.
- Last-touch does not induce spam (then the farming problem is not real for these learners).
- LiftRef precision is no better than unpaid cheap talk.
- Audit noise over H = 4–5 turns swamps lift.
- Lock-in does not exist (MPT's floor reopen and runner-up flips already explore passers).
- Gains vanish at matched FLOPs.

**Resources.** Undecided. Expect MPT's footprint (4×B200 RL; environment GPUs for MineStudio) plus roughly 1.2–1.5× for audits; this needs verifying. Environments must support snapshot/restore, as MPT's do. For irreversible settings, a "live holdout" mode (the platform randomly ignores a fraction of referrals and estimates intent-to-treat lift) is unbiased but noisier. It is untested here.

## 6. Novelty check summary
- **Library side.** The closest entries are I0186/P0048 (diffusion rewards), I0057 (lift-based bidding), I0072 (spot checks) and Economy of Minds 《202368》. None has a referral channel among *learning* agents in a sequential market.
- **Outside the library, and closer to the core.**
  - MPT (the base).
  - 2604.22785 (the estimator and the winner-take-all analysis). This is the closest work on the *mechanism component*. Our increment there is strategic settlement, blinding and referral-specific design.
  - 2610.22201 (self-interested sequential auctions; collusion left open).
- **Not found**, with these sources: arXiv API (sorted by date), arxiv.org search (sorted by announcement date), Crossref, the Claude Code WebSearch tool and the HF papers index. Phrasings used in neighbouring fields: affiliate commission, incrementality, diffusion/referral auction, pivotal referral, learned incentives, spot-check payments. No paper paid agent-to-agent referral commissions inside a trained swarm or studied attribution fraud by RL-trained LLM agents.
- **Not checkable.**
  - OpenAlex was unavailable for the whole run: HTTP 429 with retry-after ≈ 14 h.
  - Semantic Scholar returned 429.
  - Citation-forward lookups (`citing`) all failed.

  Recent workshop papers and non-arXiv venues are therefore under-covered.

## 7. Honest self-assessment
- **If it holds.** It gives market-based swarms a priced way to move private information about *who* should act into allocation, without opening a reward-hacking channel. It would also provide the first evidence on whether RL-trained LLM agents rediscover attribution fraud (spam, rings, sandbagging) under naive commissions. Both are useful for open, multi-owner agent economies.
- **Strongest grounds.**
  - The classical pivot/incrementality logic (CSM, IDM, lift-based bidding, Berman).
  - MPT already pays for restore-and-branch, so exact paired lift is measurable at marginal cost.
  - Unbiasedness of IPW/doubly-robust correction under independent hidden audits (2604.22785, 2603.27049).
  - The theory gap that MPT, EoM and 2610.22201 leave open on self-interested learning and collusion.
- **Weakest links.**
  - (a) Short-horizon lift (MPT code uses 4 extra turns) may be too noisy for sparse-reward tasks such as deep research. The terminal-only reward makes Y = 0 frequent.
  - (b) Ledger-only Bradley–Terry is our design. Whether LLM learners actually develop the predicted spam under last-touch is an empirical bet.
  - (c) The held-out-actor sandbagging bound (P3) is argued, not proved.
  - (d) Component novelty is limited. The paper's value rests on the combination, the strategic analysis and the empirical phenomena.
- **Verdict.** Conditional. If H1 and H2 hold in at least two of three testbeds, this supports an independent paper at NeurIPS/ICLR level. If last-touch shows no farming, the contribution shrinks to referral-as-exploration (H3), a workshop-level result.

## 8. Why this is the Top1 among the candidates explored
- **C1, LiftRef (chosen).** It addresses performance (information routing, lock-in) and alignment (farming, rings, sandbagging) with one settlement rule. It reuses MPT infrastructure and has falsifiable predictions.
- **C2, peer-prediction referral payments** (pay when other agents or the referee endorse). Rejected. I0072's scope note says peer prediction cannot exclude no-effort equilibria under cheap coordination, and the public channel provides exactly that. PROVE (2611.34215) shows peer verification drifting into collusion.
- **C3, allocation-pivotal payments from bids only** (IDM/GPR-style). Cheap, no rollouts, but outcome-blind, and a colluding default winner can shade bids to make referrals "pivotal". Kept as a baseline.
- **C4, realized-outcome escrow/bounty** (the referrer stakes and is paid from the referee's realized turn credit). Pays for the referee's success, not incrementality, so it is still farmable toward strong agents. Kept as a baseline.
- **C5, unpaid cheap-talk referral.** Produces no ledger signal, so it cannot be learned under ledger-only training. Kept as a baseline.
- **C6, Shapley attribution across co-referrers** (Berman-style). Dropped. The sponsorship design has a single paid sponsor per turn, so Shapley adds cost without a clear gain.
