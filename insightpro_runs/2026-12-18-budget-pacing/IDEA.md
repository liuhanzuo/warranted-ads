# Paced Brigades: reserve-priced clearing and dual-priced budget pacing for market-based post-training of mixed-motive LLM swarms

Run: InsightPro ideate, single agent, 2026-12-18. Main domain: `multi-agent-coordination` (LLM multi-agent collaboration). Cross-domain sources: `learning-auctions-pricing` (autobidding, budget pacing, reserve prices, karma auctions), `constrained-learning` (Lagrangian pacing of cumulative constraints), `cooperation-norms` (mixed-motive incentive alignment).

## 0. Core contribution in two sentences

When the agents of a market-based post-training (MPT) swarm train on their own ledger income (mixed motive), MPT's pay-your-bid *revenue-share* price has two structural defects: it is scale-free, so willingness-to-pay is about 1 on every turn with positive value (bids saturate at the cap and carry no ranking information), and it lets the only agent able to use a state (a structural monopsony, which role-specialised swarms have on most turns) pay the floor price, starving the upstream agent's training credit (hold-up). We propose a settlement-and-training layer that a rules-and-ledger platform can run: a second-price revenue share with a platform reserve price (upstream credit is at least `r` by rule), per-agent episode budgets whose shadow price turns the scale-free willingness `~1` into a value-revealing bid `(v+rho)/(v+lambda)` and caps hogging at `B_i/r` turns, and counterfactual bid preferences whose truncated branches are scored with that shadow price so that agents learn when to spend and when to save.

## 1. Problem

**Core problems (InsightPro, returned by the API in this run).**
- `multi-agent-coordination-P0146` (15 supporting papers): RL training of LLM multi-agent collaboration struggles to get accurate, stable updates; team contributions are hard to separate, coupled trajectories and reward-scale differences unbalance optimisation; scope explicitly includes sequential turn-taking.
- `cooperation-norms-P0033` (25 supporting papers): in mixed-motive MARL individual rewards are misaligned with collective welfare, and reward designs struggle to express externalities and fairness while keeping cooperation; techniques include market incentive mechanisms and stochastic market games.
- Supporting problem from the cross domain: `learning-auctions-pricing-P0127` (24 papers): bidders in repeated auctions struggle to learn near-optimal bids because bids jointly set win probability, payment and feedback, under censoring and budget constraints.

**Why it matters.** MPT (Xu et al., arXiv 2610.22322) shows that learned bids can replace a central orchestrator and double the reward of monolithic RL on crafting, navigation and deep research. Its economy, however, is cooperative in disguise: actions are trained on each agent's own bucket-brigade credit, but bids are trained (counterfactual branches + Bradley-Terry) on the *team's* environment reward. The user's target setting (semi-decentralised: public channel, a platform that only keeps rules and the ledger, common goal plus private information and local incentives) is exactly the case where agents optimise their own income. Gemp et al. (arXiv 2610.22201, Oct 2026) show for self-interested bidders in sequential LLM auctions that monopsony makes first-price and credit-conserving second-price markets pass almost no value upstream, after which upstream agents leave and the pipeline unravels; their remedy is to add competitors per role ("imperfect competition"), which they list as a limitation. MPT swarms are built from complementary roles (Logger/Miner/Smith; Turner/Mover/Stopper; Searcher/Opener/Finder), so most turns are structural monopsonies and the remedy of adding clones is unavailable or wasteful.

**The obstacle (what existing methods do not handle).**
1. *Scale-free pay-your-bid shares.* In MPT the winning bid `b_t` is both the priority signal and the fraction of the winner's accumulated value passed back (`v_t = r_t + b_{t+1} v_{t+1}`, credit `(1-b_t) v_t`). Losers get 0 credit (code: `engine.py`, rent 0.05 charged only to the winner). A selfish winner keeps `(1-b) v > 0` for any `b < 1`, so its willingness to pay is about 1 on any positive-value turn: bids pile up at the cap 0.8 (ties are visible in MPT's case-study table, e.g. 0.8/0.8/0.2) and carry no information about *how much* the turn matters. In uncontested turns the same agent pays its own bid, so self-interested learning pushes it to the floor (0.2 in MPT's grid), which is a hold-up of the upstream agent.
2. *Monopoly turns are never trained in MPT.* In the released code a turn produces a bid-training pair only if the runner-up bid is non-zero (`chain_base._publish_cf_candidates`); uncontested turns never train the bid, so the share that sets the upstream credit in those turns is whatever the SFT prior and prompt semantics say ("0.8 = I am the bottleneck"). The credit balance between roles is therefore arbitrary rather than designed.
3. *Truncated counterfactuals cannot value saving.* The paper says branches run to the end of the episode; the code runs them for 4 more turns (`cf_p=4`, up to 4 contested turns per episode, up to 6 resamples). Any intertemporal resource (a budget) whose benefit arrives later than 4 turns is invisible to the preference signal, so naive budgeted training would learn to front-load spending.

**Still unsolved after the web check.** Recent multi-turn credit-assignment work for LLM agents (e.g. arXiv 2612.28717, 2610.29427, 2609.28963, all Sep-Dec 2026) is single-agent; recent agent markets (Gemp et al. 2610.22201; AgentLance 2608.23867; Economy of Minds 2606.02859) either keep LLM weights frozen, rely on competition per role, or select by wealth with fixed bids. None uses reserve prices or episode budgets with learned pacing, and none trains LLM weights on self-interested market income. Details in Section 8 and SEARCH_LOG.md.

## 2. Facts used (literature and code) versus my inferences

Facts (read): MPT equations (1)-(3), discrete levels {0, 0.2, 0.4, 0.6, 0.8}, highest bid wins, ties random, 0 = pass; code differences: rent 0.05 charged to the winner only, all-pass turns reopened with synthetic 0.2 bids, counterfactual branches of 4 turns, branch score = environment reward accumulated over the window (`counterfactual_collector._score`), `seg_scale` multiplies a reward by the number of turns since the previous reward event. Gemp et al.: 1st-price, 2nd-price (platform subsidises `b(1)-b(2)`), credit-conserving Vickrey (CCV: buyer pays and seller receives `b(2)`); monopsony collapses CCV and 1st-price; frozen Gemini backbones with MLP bidders; future work: fine-tune LLMs on profit, collusion. Autobidding: budget-constrained sequential bidding must price remaining budget against future opportunities (RLB, arXiv 1701.02490; InsightPro `learning-auctions-pricing-I0046`); pacing equilibria are PPAD-hard in general (2610.36666) but dual descent contracts under an own-spend-dominance condition (2611.39388).

Inferences (mine, to be tested): items 1 and 3 of the obstacle as failure modes *under self-interested bid training*; the formulas in Section 4.

## 3. Mechanism: the Paced Brigade

### 3.1 Setting
`N` agents with separate weights, one acting per turn, `T` turns, verified reward. A public channel carries short cheap-talk messages and the platform's public ledger (reserve, remaining budgets, last clearing prices). The platform only applies rules and keeps the ledger; it makes no task decision. Each agent `i` post-trains on its own utility `U_i = (its settled brigade credit) + rho_i` where `rho_i` is a private local incentive (for experiments: a role-KPI bonus), and observes some private information.

### 3.2 Second-price revenue share with a reserve (settlement)
Eligible bidders `E_t = { i : b_{i,t} >= r_t and b_{i,t} <= B_{i,t} }`. Winner `w_t = argmax_{i in E_t} b_{i,t}` (uniform tie-break). Clearing share

    p_t = max( r_t , max_{j in E_t \ {w_t}} b_{j,t} ).

The brigade uses the clearing share, not the winner's own bid:

    v_t = rhat_t + p_{t+1} v_{t+1},   credit_t = (1 - p_t) v_t   (MPT's recursion with b -> p).

Credit is conserved (the seller receives exactly what the buyer passes back; no platform subsidy, unlike Vickrey in Gemp et al.). In a monopsony turn the share is `r`, so upstream credit is guaranteed by rule; in contested turns the share is set by the runner-up, so the winner cannot lower it by shading. If `E_t` is empty the turn is skipped (variant: reopened at `r` as in MPT's code).

### 3.3 Episode budgets (ledger)
Each agent starts the episode with `B_i = kappa * rbar * T / N`; winning debits `p_t` (`B_{w_t} <- B_{w_t} - p_t`); bids above the remaining budget are invalid. Hard anti-hogging bound: `wins_i <= B_i / r`, i.e. a turn share of at most `kappa / N`. Role-personalised budgets (from the ledger's historical participation shares) are a variant for strongly asymmetric roles (navigation's Mover).

### 3.4 Learning to act (unchanged)
REINFORCE on own credit with a per-agent mean baseline, MPT equation (2), with `p` replacing the winner's bid in the credit.

### 3.5 Learning to bid: dual-priced counterfactual preferences
For a contested turn (runner-up eligible) do MPT's resample-to-flip branch, but (a) restore the ledger together with the environment, so that in the alternative branch the original winner keeps `p_t` and the runner-up pays; (b) score each branch `k` for the bidding agent `i` by

    S_i^k = sum_{tau=t}^{t+H} u_i^k(tau) + lambda_i * B_{i,t+H+1}^k      (selfish mode)
    S^k   = sum_{tau=t}^{t+H} rhat^k(tau) + sum_j lambda_j * B_{j,t+H+1}^k   (cooperative mode)

with `H` the branch window (4 in MPT's code) and `u_i` the agent's settled window credit plus `rho_i`; (c) add *save-versus-spend pairs* on uncontested turns: the alternative branch has the winner pass (turn skipped or taken by whoever else is eligible), which is the only way bid levels in monopoly turns receive any training signal. Pairs are ordered by `S` and trained with MPT's Bradley-Terry loss (3).

### 3.6 The shadow price of budget
`lambda_i` is the value of one unit of budget left at the end of the branch window. It is updated between training iterations by proportional-integral dual control (borrowed from `constrained-learning-I0085`):

    e_i = (blocked_i - delta) - leftover_i / B_i,   lambda_i <- clip(lambda_i + K_P (e_i - e_i_prev) + K_I e_i, 0, lambda_max)

where `blocked_i` is the fraction of turns in which agent `i` sampled a bid it could not afford (budget exhausted while it still wanted to act) and `leftover_i` its unspent budget at episode end. Calibration check: jitter initial budgets by +/-20% across episodes and regress post-window utility on remaining budget; the slope should match `lambda_i`.

Variant added after the web cross-check (Jeong et al., arXiv 2608.01745, show that across-episode Lagrange multipliers pace per-trajectory budgets slowly while per-slot Lyapunov queue prices pace quickly but need calibration): a per-turn price `lambda_i(t) = lambda_i + eta * Q_i(t)`, with virtual queue `Q_i(t+1) = max(0, Q_i(t) + p_t 1[w_t = i] - B_i / T)`, shown to the agent in its prompt and used in the branch score. Which of the two pacing prices works better with LLM bidders is undecided.

### 3.7 Reserve rule
The platform applies a rule, not a decision: (i) fixed `r in {0.2, 0.4, 0.6}` (sweep); (ii) reference-price reserve: `r <- clip(median clearing share of contested turns in the previous iteration, r_min, r_max)`, updated slowly; (iii) role-personalised reserves from the ledger (inspired by ML-advice reserves in autobidding, arXiv 2209.04748). Because bids that move a learned reserve can be manipulated (`learning-auctions-pricing-I0174`, `P0119`) and reserves changed after bids are seen destroy commitment (`P0240`), the rule is published on the ledger before each training iteration, and (ii) and (iii) are updated on a slower timescale than the bid policy using only contested-turn prices. Second-price clearing is also preferred over a pay-your-bid rule with a reserve because learning bidders tacitly suppress bids under first price but not under second price (Banchio and Skrzypacz, arXiv 2202.05947); with a public channel, suppression could otherwise be coordinated explicitly, and the reserve bounds how far it can push the upstream share down.

### 3.8 Why the four pieces belong together
Second-price clearing removes the pay-your-bid shading incentive but opens the monopsony hole (price = 0 in CCV); the reserve closes it. A reserve plus budget bounds hogging, but budgets create an intertemporal choice whose consequences fall outside a 4-turn branch; the shadow price makes truncated branches value saving. Without budgets, second-price bids of selfish agents saturate at the cap (Section 4), so the budget is also what makes bids informative again. Each component answers a failure created by the previous one; none is a free-standing add-on.

## 4. Analysis (my derivations under stated simplifications)

**Hold-up region.** Two turns. Upstream agent U chooses an enabling action E (immediate reward 0; only downstream D can then earn `V`) or a self-serving action O (immediate reward `a`). U's credit is `(1-p_t) p_{t+1} V` for E and `(1-p_t) a` for O, so U's policy gradient favours E iff `p_{t+1} V > a`, while the team prefers E iff `V > a`. Under selfish pay-your-bid, a monopsonist D shades `p_{t+1}` to the floor `l_min`; with MPT's grid the hold-up region is `a < V < 5a`. With the reserve it is `a < V < a/r`. D still acts iff `(1-r)V - c - lambda_D r >= 0`, i.e. `r <= (V - c)/(V + lambda_D)`. Raising `r` shrinks the hold-up region but excludes low-value downstream turns: the classic reserve-price trade-off, with upstream credit in the role of seller revenue. Prediction: an interior optimal `r`.

**Scale-free willingness and why budgets restore information.** Without a budget, a selfish winner under second price accepts any share `beta` with `(1-beta) v + rho - c >= U_lose`; for `U_lose ~ 0` and `v >> c` its maximal acceptable share is about 1, so it bids the cap whenever `v > 0`. With budget shadow price `lambda`, winning also costs `lambda * beta`, and the maximal acceptable share becomes

    b* = (v + rho - c - U_lose) / (v + lambda),

which increases with `v` and is the revenue-share analogue of the autobidding pacing rule `v/(1+lambda)`. Bids therefore rank turns by value only when `lambda > 0`. The private bonus `rho` inflates `b*`; the budget caps how often that inflation can win.

**Hogging bound.** `wins_i <= B_i / r = kappa T / N`.

## 5. Borrowed insights and how they shaped the mechanism

| Entry (domain) | What it says | How it is used |
|---|---|---|
| `learning-auctions-pricing-I0046` (24 papers; e.g. 《309943》 Real-Time Bidding by Reinforcement Learning in Display Advertising) | Budget-constrained sequential bidding must include remaining balance and the value of future opportunities | Budget enters the bid prompt and the branch score; the shadow price is the value of future opportunities |
| `learning-auctions-pricing-I0359` / `P0322` (《456204》 To Spend or to Gain: Online Learning in Repeated Karma Auctions) | With an artificial currency of no outside value, pacing must be learned from spend/income feedback | Our budget is such a currency; `lambda` is learned from spend feedback (blocked/leftover) rather than assumed; the karma variant (payments redistributed upstream) was considered and rejected (Section 11) |
| `learning-auctions-pricing-I0165` (15 papers) | Reserves change bids of constrained buyers endogenously; anonymous posted prices are approximately optimal for ROI-constrained buyers | The reserve is analysed with the downstream participation constraint, not as a free parameter; anonymous fixed reserve is the default |
| `learning-auctions-pricing-I0174` / `P0119` | Buyers manipulate learned reserves through current bids | Learned reserves update slowly and only from contested prices |
| `constrained-learning-I0085` (101 papers) | Primal-dual updates coordinate return and cumulative constraints; PI control on the multiplier damps oscillation | PI update of `lambda_i` |
| `constrained-learning-P0190` | Same state with different remaining budgets has different feasible futures; ignoring history confounds feasibility | Bid policy is conditioned on remaining budget and turns |
| Paper 《202368》 Economy of Minds (multi-agent-coordination) | Bucket-brigade payments plus wealth, rent and bankruptcy coordinate frozen LLM agents | Precedent for wealth-bounded bidding; we move from cross-episode wealth with fixed bids to per-episode budgets with learned pacing in trained weights |
| `learning-auctions-pricing-I0403` (《206142》 Market-Based Runtime Resource Allocation for LLM Multi-Agent Systems) | LLM agents can turn plans into budget-constrained bids for shared resources | Shows budgeted bids are expressible by LLM agents; differs in that we allocate turns, couple prices to training credit, and train the bidder |

## 6. Falsifiable predictions

P1 (diagnosis). With self-interested bid training and MPT's pay-your-bid shares, the mean share on uncontested turns falls toward 0.2 and the top-level tie rate on contested turns rises; upstream roles' credit for enabling actions drops; team reward falls below cooperative MPT.
P2 (reserve). Under self-interested training, team reward is an inverted U in `r` (interior optimum near the region where the downstream participation constraint starts to bind); without the reserve (pure CCV-style second price) upstream credit collapses as in Gemp et al.
P3 (budget informativeness). With `lambda > 0` the bid level becomes monotone in the counterfactual value gap; top-level ties and discarded equal-return pairs decrease; usable preference pairs per episode increase.
P4 (pacing). Truncated branches without the shadow price front-load spending (early budget exhaustion, critical late turns such as the final craft lost by the needed role); with the shadow price, spending timing approaches that of full-episode branches at a fraction of their compute.
P5 (no free lunch in cooperation). In cooperative mode the layer does not reduce team reward for loose budgets (`kappa >= 2`); for tight budgets reward falls, which bounds the useful range.
P6 (re-attribution, a by-product). In cooperative MPT, replacing learned shares in uncontested turns by a constant share equal to MPT's floor recovers a large part of the gap between learned and random credit (MPT: about 42 vs 31). If true, part of MPT's credit-assignment gain is due to the implicit floor, not to learned bids.

## 7. Validation sketch (undecided parts marked)

- Testbeds: (a) a synthetic relay task with controllable monopsony structure, private bonuses and a known team optimum (small policies; undecided whether small LLMs or tabular bidders); (b) MPT's deep-research swarm (3 x gemma-4-E2B, OpenResearcher), the cheapest released MPT setting; (c) if resources allow, Minecraft Iron Pickaxe (120 turns, strongest monopsony structure).
- Arms: B0 MPT as released; B1 B0 with self-interested bid objective; B2 B1 + second price without reserve; B3 B1 + second price + reserve; B4 B3 + budgets, branch score without `lambda`; B5 full Paced Brigade; B6 B5 with full-episode branches (expensive oracle for P4); plus the cooperative-mode versions of B0/B5 and the constant-share ablation (P6). Sweeps: `r in {0.2,0.4,0.6}`, `kappa in {1.5, 2, 3, inf}`.
- Measures: team reward; mean share on uncontested turns; upstream credit for enabling actions; turn-share hogging index (fraction of contested turns won by the agent whose branch scored lower in the counterfactual); top-level tie rate; usable pairs per episode; budget-exhaustion time and wins on designated critical turns; `lambda` calibration against the budget-jitter slope; collusion signatures in the public channel (synchronised passing, price stuck at `r`).
- Compute: same order as MPT for (b) (MPT used 4 GPUs for RL plus CPU search services); ledger and branch-ledger restore are free; save-versus-spend pairs add at most about 25% branch compute if capped at 1 per episode (estimate, not measured).
- What would change my mind: see failure conditions.

## 8. Previous work and difference

| Work | Overlap | Difference |
|---|---|---|
| Xu et al., Learning Self-Orchestration in Decentralized Agent Swarms (MPT), arXiv 2610.22322 (full text and code read) | Base economy, revenue-share brigade, counterfactual Bradley-Terry bid training | Bids are trained on team reward (cooperative); pay-your-bid shares; no budget, no reserve (only an implicit 0.2 floor), uncontested turns never train bids, 4-turn branches without terminal valuation |
| Gemp et al., Decentralized LLM Workflows via Sequential Auctions, arXiv 2610.22201 (HTML read to the conclusion) | Self-interested sequential auctions for LLM workflows; compares 1st price, 2nd price and CCV; identifies monopsony collapse | Fixes monopsony by adding competitors per role; frozen LLMs with MLP bidders; additive prices; no reserve, no budgets; myopic bidders |
| Chang et al., Decentralized Reinforcement Learning: Global Decision-Making via Local Economic Transactions, arXiv 2007.02382 (abstract read; mechanism via Gemp et al.) | Vickrey auctions make the optimal policy a Nash equilibrium of locally optimising agents | Requires clones for credit conservation; no budgets or reserve; not LLMs |
| Qi et al., Economy of Minds, arXiv 2606.02859, InsightPro 《202368》 (abstract and Section 1-2 excerpt read) | Bucket-brigade payments, wealth, rent with LLM agents | Frozen weights, fixed bids, cross-episode wealth for selection; no pacing |
| Liu et al., Markets, Not Planners (AgentLance), arXiv 2608.23867 (abstract read) | Self-interested LLM agents with private costs, VCG-style payments | Task-level labour market with reputation and subcontracting; no turn-level brigade, no budgets or reserve, no weight training |
| Berriaud et al., To Spend or to Gain: Online Learning in Repeated Karma Auctions, arXiv 2403.04057, InsightPro 《456204》 (abstract read) | Learning to pace an artificial currency | Independent repeated auctions with redistribution; no sequential credit coupling |
| Cai et al., Real-Time Bidding by Reinforcement Learning in Display Advertising, arXiv 1701.02490, InsightPro 《309943》 (abstract read) | Budget-aware sequential bidding by RL | Single advertiser, payments are costs; here payments are training credit for another agent |
| Afiouni and Kroer (arXiv 2611.39388) and Yang, Kumar and Kroer (arXiv 2610.36666) (abstracts read) | Dual-descent pacing dynamics with several budgeted bidders | Theory of convergence/impossibility; used here as risk and design guidance |
| Jeong, Ko and Hong, Lagrangian or Lyapunov? MARL under Coupled Finite-Horizon Constraints, arXiv 2608.01745 (abstract read) | Pacing of per-trajectory budgets in MARL with Lagrangian or queue prices | Radio resource management; no auction, no credit chain, no LLMs; source of the queue-price variant |
| Banchio and Skrzypacz, Artificial Intelligence and Auction Design, arXiv 2202.05947 (abstract read) | Learned bid suppression under first price, not second price | Independent repeated auctions; motivates second-price clearing here |
| Casella, Storable Votes (NBER w9189, 2002) and follow-ups (metadata only) | A budget of votes over sequential decisions lets intensity be expressed | Neighbouring-discipline analogue of the budget argument; no prices, credit or learning |

## 9. Novelty check

**Searches.** Opening survey (16 query groups: arXiv API, arXiv website newest first, Crossref, DataCite; OpenAlex failed), web cross-check after InsightPro (about 35 query groups plus 15 source readings), final search (13 groups: arXiv API newest first, arXiv website newest first, Crossref, DataCite; OpenAlex 429). Full log: SEARCH_LOG.md.

**Closest work.** Outside the library: Gemp et al., arXiv 2610.22201 (15 Oct 2026). Same self-interested sequential-auction setting for LLM workflows, same comparison of 1st price, 2nd price and CCV, and the same diagnosis of monopsony collapse. Inside the library: Economy of Minds 《202368》 (bucket-brigade payments, wealth, rent) and Karma pacing 《456204》. The base system MPT (2610.22322) is not in the library. For pacing alone: Jeong et al., arXiv 2608.01745.

**Already done?** (a) A reserve price as the remedy for monopsony/hold-up in a credit-conserving agent chain: not found. Gemp et al. v1 has no reserve (text search found only "preserve") and lists monopsony collapse as a limitation that they handle by adding competitors. (b) Per-episode bid budgets with learned pacing for turn allocation among LLM agents: not found. Economy of Minds has cross-episode wealth with fixed bids, 《206142》 has budgeted bids for runtime resources, Markets of Minds (2610.32190) has a central allocator under quotas. (c) Counterfactual preference pairs scored with a budget shadow price on ledger-carrying branches: not found. Terminal valuation with Lagrange multipliers is standard in constrained RL (`constrained-learning-I0085`), so the increment there is the construction inside MPT's preference learning, not the idea of a dual price.

**Overlap admitted.** Second-price / CCV clearing in sequential agent markets is Chang et al. (2020) and Gemp et al. (2026). Pacing multipliers and dual descent are standard autobidding. Budgets as intensity-revealing devices exist in political economy (storable votes). Reserve prices trading revenue against participation are textbook auction theory.

**Remaining contribution.** (1) A diagnosis specific to MPT-style revenue shares: the price is multiplicative in the bidder's own value, so willingness-to-pay is about 1 on every positive-value turn (saturation), and pay-your-bid lets monopsonists hold up upstream agents. Both are measurable in self-interested MPT, and MPT's 0.2 floor acts as an implicit reserve. (2) A rules-and-ledger settlement layer: reserve-priced CCV-style revenue share plus episode budgets, with a hogging bound and an analysed hold-up/participation trade-off. It works with one agent per role, which is exactly where Gemp et al.'s competition-based remedy is unavailable. (3) A training construction that makes pacing learnable with truncated branches: budget-carrying branches, a shadow price in the branch score, and save-versus-spend pairs on uncontested turns (which MPT never trains). (4) An evaluation programme of self-interested versus cooperative post-training of trained LLM weights, including the re-attribution test of MPT's credit gain.

**Unresolved risks.** Citation-index checks failed (429), so a very recent follow-up adding reserves or budgets to these markets cannot be excluded. Classifier-system taxes and Hayek-machine variants (possible precedents for participation pricing) were not read. 《206142》 could not be found on the web.

## 10. Honest self-assessment

*If the proposal holds*, the field gains a way to run market-based post-training with self-interested agents and one agent per role, the realistic case for multi-owner agent ecosystems. It also gains a principled account of what the bid in a revenue-share economy can and cannot express, and a learnable notion of "when to spend" in agent swarms. That would be more than an incremental tweak to MPT.

*Strongest grounds.* Gemp et al. observe monopsony collapse empirically with LLM workflows. Banchio and Skrzypacz show learned bid suppression under pay-your-bid. The scale-free-share and hold-up derivations are elementary and checkable. The MPT code facts (uncontested turns never train bids, 4-turn branches, 0.2 floor) are verifiable.

*Weakest link.* Whether LLM bid policies trained with Bradley-Terry on five discrete levels actually become strategic under self-interested objectives within realistic training budgets. If bids stay anchored to prompt semantics, P1 fails, hold-up never appears, and the reserve and second-price parts lose their motivation. The second weak link is whether budgets help rather than merely constrain. The derivation only shows they restore information and cap hogging; they can also block the agent that truly needs many turns.

*Key hypotheses still to verify.* P1 (diagnosis), P2 (interior reserve optimum), P4 (shadow price fixes truncation myopia), and convergence of the dual prices with three agents (own-spend dominance plausibly holds when each role mostly buys its own uncontested turns; this is my inference).

*Conditional verdict.* There is paper potential if P1 and P2 hold on at least one MPT task. Then the contribution relative to Gemp et al. (competition-based fix, frozen LLMs, myopic bidders) and MPT (cooperative bids) is substantive and independent. If P1 fails, what remains is budgets with dual-priced branches in cooperative MPT plus the P6 re-attribution finding: workshop-level unless budgets clearly beat MPT. Experimental completeness is low (nothing run); research potential is moderate-to-high but conditional.

## 11. Why this is the Top1 among the candidates explored

- C1 Paced Brigade (this idea): addresses both concepts the user asked for (budget pacing and reserve price) through one coupled mechanism, rests on a diagnosis that is testable in released code, and answers the limitation the closest recent work (Gemp et al.) leaves open.
- C2 Karma Brigade (budget currency paid to the upstream agent; karma-style pacing on spend minus income, from `I0359`/`P0322`): attractive because currency flows to enabling agents. Rejected as the main design: an agent winning consecutive turns pays itself (needs a burn rule), and two coupled currencies (reward share and karma) make attribution of effects hard. Kept as an ablation.
- C3 Re-attribution study only (MPT's 0.2 floor as implicit reserve; constant-share credit): cheap and informative but too narrow; folded in as P6.
- C4 Platform-side pacing service (agents report need, platform multiplies by a pacing multiplier, as advertisers delegate to an autobidder): rejected, because the platform would make decisions and agents would not learn to pace.
- C5 Storable-votes-style priority tokens decoupled from credit: rejected, because it severs MPT's coupling of allocation and credit and does nothing for hold-up.

## 12. Failure conditions

1. Self-interested bid training in MPT does not lower uncontested-turn shares or raise top-level ties (P1 false). The hold-up and saturation diagnosis is wrong for LLM bidders.
2. Team reward is flat or monotone in the reserve `r` under self-interested training (no interior optimum). Then the reserve is not acting on hold-up.
3. Budgets lower team reward at every `kappa < infinity` in both cooperative and self-interested modes, with no gain in tie rate or usable pairs. Then the budget only constrains.
4. Shadow-price scoring does not move spending later than unpriced truncated branches, or `lambda` from the dual update disagrees with the budget-jitter slope by a large factor. Then the pacing construction fails.
5. Dual prices oscillate without settling (as 2610.36666 warns) despite PI damping and the queue variant.
6. Agents coordinate through the public channel to sit exactly at the reserve on every turn, with a loss in team reward relative to MPT. That would mean the reserve bounds collusion but does not prevent harmful collusion.
7. A prior or concurrent paper is found with a reserve or episode budgets in a sequential agent auction with trained bidders. The novelty claim would then shrink to the pacing construction.
