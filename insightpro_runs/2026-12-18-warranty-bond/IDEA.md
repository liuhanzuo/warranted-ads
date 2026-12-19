# Warranty-Backed Bids: restoring capability sorting and counterfactual-free bid learning in market-based post-training of mixed-motive LLM agent swarms

*InsightPro ideate run, 2026-12-18. Single-agent protocol. Main domain: `learning-auctions-pricing`; cross-domain sources: `cooperation-norms`, `multi-agent-coordination`, `coalition-formation-hedonic-games`, `agentic-rl`, plus the marketing / industrial-organization literature on warranties and the auction literature on contingent payments and limited liability (outside the library).*

Status labels used below: **[fact]** = stated in a source I read (location given); **[derivation]** = my own derivation, checked only analytically and with a toy numeric script (`scripts/sorting_check.py`, not an experiment); **[hypothesis]** = to be tested; **[undecided]** = design choice not yet fixed.

---

## 1. One-paragraph summary

In MPT (arXiv 2610.22322) a bid is *both* a turn-priority signal and a revenue share: the winner keeps `(1-b_t)` of the value that later flows back to it and passes `b_t` to its predecessor. Economically this makes every bid a **success-contingent security with limited liability**: the winner never pays anything except a small participation rent (`rho = 0.05` in the released code) — if its action fails, its loss is floored at `-rho`. Auction theory and the marketing literature on warranties predict what this does once agents are *self-interested* (the semi-decentralized, mixed-motive setting of this run): a success-contingent price is cheapest for exactly the agents that are likely to fail, so bids stop separating capable from incapable agents, and when agents have any private benefit from acting that exceeds the rent, the ordering **reverses** (the least capable agent bids highest). I propose **Warranty-Backed Bids (WBB)**: a winning bid `b` automatically posts a bond `kappa * b` with the ledger-only platform, forfeited if the verifier registers no progress on the winner's own turn(s) within a short window. The bond is a failure-contingent cost, which restores the Spence–Mirrlees single-crossing condition; I derive that `kappa >= Delta` (the warranty at least covers the value increment the bid claims to deliver) makes optimal bids non-decreasing in capability for *any* private act-benefit. Because incentives are then aligned at the level of each agent's own payoff, WBB also makes it possible to train bids from each agent's **factual** own payoff instead of MPT's counterfactual branches + Bradley–Terry, which need resettable environments (MPT's own stated limitation). The paper would contribute (i) a diagnosis of revenue-share bucket-brigade bidding as a limited-liability contingent-payment auction, with a sharp, testable anti-sorting prediction; (ii) the WBB settlement rule and its sorting condition, implementable by a platform that only escrows and settles; (iii) a test of whether WBB lets mixed-motive swarms learn efficient self-orchestration without counterfactual rollouts.

---

## 2. Problem

**Core InsightPro problem.** `learning-auctions-pricing-P0123` (7 supporting papers; returned by the API in this run): *"Bandits and online selection with strategic participants struggle to reconcile learning efficiency with truthful reporting because arms or providers can manipulate feedback, costs, and bids, coupling exploration, allocation, and payments."* MPT-style self-orchestration is exactly such an online selection problem: every turn the platform selects one agent on the basis of its report (bid), the bid also sets the payment (revenue share), and the selected agent is the only one that obtains experience and training signal.

**Sharpest instance in the library.** `learning-auctions-pricing-P0363` (1 paper, 《206384》 FairTune Market: A Fair and Trustworthy Marketplace for Fine-Tuned LLMs via Posted-Price & Proper-Scoring Mechanisms): markets for fine-tuned LLMs cannot identify capability before purchase or deter misreporting because capability is private and only stochastic ex-post evaluation exists, *"easily causing adverse selection"*. Cross-domain: `cooperation-norms-P0090` (self-interested LLM multi-agent systems cannot agree on cooperative actions and compensation when individual and collective payoffs diverge) and `multi-agent-coordination-P0146` (RL for LLM multi-agent collaboration struggles because team contributions are hard to distinguish; member evidence notes that overall success can mask local errors). `learning-auctions-pricing-P0127` (24 papers: bid learning under censored, win-only feedback) is the main obstacle for the learning half of the idea.

**Why it matters.** The user's target is a semi-decentralized swarm: agents talk on a public channel, a lightweight platform keeps only rules and the ledger, and agents share a goal but have private information (how likely *they* are to make progress from this state) and local incentives (any private benefit from holding the turn: per-call payment to the agent's owner, visibility, the fact that in MPT an agent only receives training data on turns it wins). Self-orchestration through bidding is only useful if the bid that wins is informative about who should act. In MPT this informativeness is supplied by the *training objective* — bids are trained by counterfactual branches scored with the **team** return [fact: MPT §2.3; released code `counterfactual_collector.py`, preference rows carry zero economic credit] — not by the *settlement rule*. Once each agent optimizes its own payoff, the settlement rule must carry the burden, and it cannot.

**Key obstacle in existing methods (the diagnosis).**

Notation follows MPT Eq. (1): `v_t = r_t + b_{t+1} v_{t+1}`, winner credit `(1-b_t) v_t - rho`.

1. *Limited liability.* A winner's worst case is `-rho`: the "price" it pays is a share of its own future income, which is zero exactly when it fails. [fact: MPT Eq. (1); code `engine.py::settle_revenue_share`, `_finalize_rs` (credit = profit - rent); `chain_base.py` rent default 0.05.]
2. *Parasitic credit.* A null action at `t` (no reward, state unchanged) still earns `(1-b_t) b_{t+1} v_{t+1} - rho > 0` whenever the next winner makes progress. [derivation, directly from Eq. (1).] MPT's code comments record a related failure: when the rent was charged to losers as well, "grabbing a useless turn beat standing aside by +0.005 and ten iterations of REINFORCE duly bid it up" — in the code path where bid rows are trained on settled profit. [fact: `engine.py::_act_and_book` comment; that path is inactive in the published counterfactual-preference mode, see `chain_base.py` lines ~196–215.]
3. *Sorting depends only on the rent.* Let agent `i`'s private type be `theta` = probability that its own turn produces verifier-registered progress, `Delta` the value of that progress to the downstream chain, `D_f` the downstream value if it fails, `beta >= 0` a private per-turn benefit and `P(b)` any increasing win probability. Expected utility of bidding `b` is `U = P(b) * W(b,theta)` with `W = (1-b)(D_f + theta*Delta) + beta - rho`. Then `d^2 log W / db dtheta = -Delta (beta - rho) / W^2`. By monotone comparative statics (Milgrom–Shannon), optimal bids are **non-increasing in capability when `beta > rho`** (anti-sorting, the least capable agent wins), independent of capability when `beta = rho` (pooling), and only weakly increasing when `beta < rho`, with strength proportional to `rho - beta`. [derivation; toy check in `scripts/sorting_check.py`: with `beta = 0.3 > rho = 0.05` the best grid bid is 0.8 for `theta <= 0.4` and 0.6 for `theta >= 0.6`.] This is the ML-side counterpart of a known economics result: steeper (more success-contingent) securities are more vulnerable to adverse selection (Che & Kim 2010), and limited liability lets bidders likely to default win (Zheng 2001; Burguet, Ganuza & Hauk 2012).
4. *A flat fee cannot fix it.* Raising `rho` above every agent's private `beta` restores weak sorting, but the platform does not know the `beta_i` (they are private and heterogeneous) and a flat fee taxes capable and incapable winners equally, so it also suppresses useful participation (more all-pass turns, which MPT's code reopens at 0.2). [derivation; toy check: `rho = 0.35` only reproduces the `beta = 0` case.]
5. *Learning-side obstacle.* MPT obtains informative bids by counterfactual rollouts from restored environment and agent states; the paper lists this as a limitation for irreversible real-world interaction [fact: MPT Appendix D (2)], and it presumes agents accept a team-return objective.

**Still unsolved after the web check?** Yes for this formulation (see §6 and SEARCH_LOG). Recent LLM-market work either uses cash (non-contingent) first/second-price bids with frozen LLMs and learned MLP bid heads (Gemp et al., arXiv 2610.22201, 2026-10-15), or cooperative training (MPT). Bond / warranty / loss-sharing remedies exist in procurement and security-bid auction theory, but I found no work applying them to learned bidding in LLM agent swarms or using them to replace counterfactual bid training.

---

## 3. Mechanism

### 3.1 Settlement rule (the only change to MPT's economy)

Keep MPT's sealed-bid auction on the grid `{0, 0.2, 0.4, 0.6, 0.8}`, level 0 = pass, revenue-share recursion and rent. Add:

```
G_t      = 1  if the verifier registers a positive reward on a turn won by the same agent within [t, t+k]
           0  otherwise                                     (own-turn progress window, k small)
credit_t = (1 - b_t) * v_t  -  rho  -  kappa * b_t * (1 - G_t)
```

* The bond `kappa * b_t` is escrowed by the platform when the auction clears and released or forfeited when the window closes. It is **bid-linked**: a bid of 0.8 is, as MPT's own prompt already says, the claim "I am the bottleneck desk: the chain cannot move without my verbs right now" [fact: MPT Appendix B prompts]; WBB makes that claim costly to fake.
* `G_t` uses only quantities the platform already observes (the verifier's reward stream and the turn log), so the platform still makes no decisions. Counting only the warrantor's own turns means no other agent can make it forfeit, which removes sabotage incentives.
* Forfeited bonds are **burned** by default (pure penalty; MPT's settlement already leaks the first winner's pass-back share). Ablations: redistribute equally at episode end (budget balance), or pay the runner-up as a displacement refund (the "marginal value relative to the runner-up" idea of `learning-auctions-pricing-I0414`). [undecided]
* Turns reopened at the floor because every agent passed carry no warranty.
* Scale of `kappa`: the theory asks for `kappa >= Delta`. Two public normalizations: (a) `kappa` = `kappa0` × the largest per-event reward in the warrantor's role ladder (crafting: rewards are 1–30 per event, from MPT Appendix B.1.2), (b) `kappa` = `kappa0` × a ledger running mean of positive per-turn rewards. [undecided]
* Window `k`: navigation has dense per-turn reward, `k = 0`; crafting decisions run 40 frames each and actions such as chopping can need several decisions, so `k` around 2–3 own turns. Deep research has only a terminal reward; there WBB applies only to the answer-submitting action ("money-back guarantee" on answers), intermediate turns use `kappa = 0`. [undecided; this is the weakest task]

### 3.2 Why it works (sorting condition)

With the warranty, `W = (1-b)(D_f + theta*Delta) + beta - rho - kappa*b*(1-theta)`, and the numerator of `d^2 log W / db dtheta` is

```
(kappa - Delta) * W  +  (D_f + theta*Delta + kappa*(1-theta)) * ((1-b)*Delta + kappa*b)
```

which is strictly positive whenever `kappa >= Delta` and `W > 0`, **for every private benefit `beta`**. Hence optimal bids are non-decreasing in capability for any increasing `P(b)`, i.e. for any opponents' strategies; the turn goes to the most capable bidder up to grid resolution. [derivation; toy check: with `beta = 0.3`, `kappa = Delta = 1` gives bids 0.2 / 0.4 / 0.4 / 0.6 / 0.6 / 0.6 for `theta` = 0.05 … 0.95; `kappa = 0.5` gives a coarser but still monotone pattern.] Interpretation from marketing: a warranty is a credible quality signal because its expected cost `kappa*b*(1-theta)` is borne mostly by low-quality sellers (Grossman 1981; Moorthy & Srinivasan 1995 for money-back guarantees); a full warranty (`kappa >= Delta`) gives the cleanest separation. The bid becomes a hybrid security — equity-like on success, debt-like on failure — the direction that Che & Kim (2010) and the loss-sharing result of Abhishek, Hajek & Williams (arXiv 1102.3195) point to.

### 3.3 Training

* **Actions:** MPT's REINFORCE with per-agent mean baseline, on the WBB credit. The forfeit term gives a failure signal specific to the agent and turn that made the claim, and removes parasitic credit for null actions at high bids (relevant to `multi-agent-coordination-P0146`). [hypothesis]
* **Bids, mixed-motive (main proposal):** each agent trains its bid tokens on its **own factual payoff** `u_i = credit_t + beta_i` with REINFORCE (MPT's released code already has such a bid-row path, settled at profit − rent). No environment restore, no branches. With WBB the own-payoff gradient points toward sorting; without it, toward anti-sorting when `beta > rho`. [hypothesis]
* **Censoring (P0127):** losers observe no outcome. Mitigations: an entropy floor / epsilon-exploration on bid levels; the ledger publishes every winner's warranty record, which agents may read on the public channel. [undecided]
* **Reference arm:** MPT's counterfactual-branch Bradley–Terry on team return, used as an upper reference in the cooperative case and, in resettable simulators, as an *evaluation-only* tool to measure selection regret.

### 3.4 Where the borrowed insights enter

| Entry (domain) | What the library says | How it shaped WBB |
|---|---|---|
| `learning-auctions-pricing-I0307` (《411094》 Optimal Mechanism in a Dynamic Stochastic Knapsack Environment, arXiv 2402.14269) | Post-allocation verification plus penalties suppresses over-reporting; fails when true demand cannot be observed after allocation. | Settle the bid against an ex-post verifiable event (the verifier's reward stream) rather than trying to verify the claim ex ante; WBB is limited to tasks with such events. |
| `learning-auctions-pricing-I0088` (《73986》 Multi-armed Bandit Problems with Strategic Arms; plus 《245708》 and 《420497》, member evidence only, records not opened) | In online selection with strategic arms, monotone selection + critical payments + deviation/exclusion penalties keep truthfulness while learning keeps low regret. | Combine monotone allocation (highest bid wins) with a graded, bid-proportional penalty instead of permanent exclusion, so learning agents can recover. |
| `learning-auctions-pricing-I0397` (《206384》 FairTune Market: A Fair and Trustworthy Marketplace for Fine-Tuned LLMs via Posted-Price & Proper-Scoring Mechanisms) | Conditioning payments on verified generation performance makes truthful capability reports an equilibrium in fine-tuned-LLM markets. | The closest in-library analogue: performance-contingent payment for LLM capability claims. WBB moves it from a one-shot posted-price market to a repeated, sequential turn auction with bucket-brigade credit and learned bidders. |
| `learning-auctions-pricing-I0414` (《205969》 Test-Time Compute Games, arXiv 2601.21839) | Paying for marginal quality relative to the runner-up aligns provider compute with welfare. | Forfeit-routing ablation: pay the displaced runner-up. |
| `coalition-formation-hedonic-games-I0049` (《456712》 Learning to Resolve Alliance Dilemmas in Many-Player Zero-Sum Games, arXiv 2003.00799) and `cooperation-norms-P0090` member evidence (《98545》 CoopEval: Benchmarking Cooperation-Sustaining Mechanisms and LLM Agents in Social Dilemmas) | Environment-enforced contracts / credible commitments let self-interested learners sustain cooperation; work only where enforcement exists. | The platform-as-ledger enforces exactly one contract type (the bond), which keeps it "rules and ledger only". |
| Outside the library | Warranties as quality signals (Grossman 1981); security-bid adverse selection (Che & Kim 2010); limited liability and bonds in procurement (Zheng 2001; Calveras, Ganuza & Hauk 2004; Burguet, Ganuza & Hauk 2012). | The diagnosis (§2) and the sorting condition (§3.2) are these results re-derived for MPT's settlement. |

---

## 4. Predictions and validation sketch

Environments: MPT's released crafting (MineStudio, Iron Pickaxe) and navigation (VLN-CE R2R) setups, same three-agent roles, SFT checkpoints and FLOP accounting. Deep research only for the answer-warranty variant.

Mixed-motive instantiation: give agents a private per-won-turn benefit `beta_i` (uniform; or concentrated on the agent that is weakest for the current sub-goal; or a "hoarding" bonus such as a private reward per log beyond the cap) and train bids on own payoff. Private information is already present (each agent's own role-specific competence on the current state).

Arms: (A) MPT cooperative (counterfactual BT, `beta = 0`) — reference; (B) MPT settlement, own-payoff bids, `beta > rho`; (C) B + flat rent raised to match WBB's mean per-turn charge; (D) WBB `kappa >= Delta`; (E) WBB `kappa < Delta`; (F) WBB with factual bid learning in the cooperative case vs (A) at matched FLOPs; forfeiture-routing ablations.

Measures: **sorting index** (rank correlation between winning bid and realized own progress on contested turns); **selection regret** from evaluation-only counterfactual branches in the simulators; **parasitic-credit share** (fraction of positive action credit on turns with `G_t = 0`); **stall rate** (all-pass reopenings); **credit reach** (mean product of pass-back shares along chains); episode reward and held-out reward.

Predictions:
- P1 [hypothesis]: in (B) the sorting index falls below zero as training proceeds and team reward falls relative to (A).
- P2: (D) restores a positive sorting index and most of the reward gap; (E) partially; (C) either fails to restore sorting or does so only with a higher stall rate. The (C) vs (D) contrast at matched mean charge is the discriminating test between "failure-contingent" and "any" cost.
- P3: in the cooperative case, (F) approaches (A) at lower FLOPs because no branch rollouts are needed. If it does not, WBB's value is limited to the mixed-motive case.
- P4: WBB lowers the parasitic-credit share; whether that speeds action learning is open.
- P5: gains grow with the heterogeneity of `beta_i`; with `beta = 0` WBB and MPT should differ little in sorting.

What would change my mind: see failure conditions in `IDEAS.json` (LLM bid heads stay prompt-dominated so `beta` has no effect; warranties induce stalls; Goodhart toward quick verifiable rewards; bid depression shortening the bucket brigade; censoring makes factual bid learning fail).

Resources (rough): MPT reports four B200/H200 GPUs for RL plus environment GPUs per task; the main arms (B)–(E) are five crafting runs plus navigation, roughly 2–3× one MPT training run. [undecided]

---

## 5. Previous work and difference

See `IDEAS.json → previous_work` for read depth and source locations. Short version:

- **MPT** (arXiv 2610.22322): defines the bid = priority + revenue share mechanism, rent, counterfactual BT bid training; cooperative; its limitation (2) is the counterfactual requirement. WBB changes only the settlement and targets the mixed-motive case.
- **Gemp et al., "Decentralized LLM Workflows via Sequential Auctions"** (arXiv 2610.22201): self-interested LLM agents with cash first-price / second-price / credit-conserving Vickrey bids, frozen LLMs, learned MLP valuation and shading heads, heterogeneity in cost and transition reliability. Cash prices are paid regardless of outcome, so they do not have MPT's limited-liability structure; the paper studies imperfect competition, not adverse selection, and does not train the acting LLMs.
- **Chang et al. 2020** (arXiv 2007.02382): Vickrey sequential auctions whose Nash equilibrium matches the global optimum (with clones). Cash-price economy; no warranties.
- **Economics**: Che & Kim (2010) adverse selection of steep securities; Abhishek, Hajek & Williams (2013) profit-and-loss sharing; Zheng (2001), Calveras et al. (2004), Burguet et al. (2012) limited liability, wild bids and surety bonds; Grossman (1981) warranties. These contain the core economic logic. The increment here is the identification that MPT-style share bids are such securities, the bid-linked warranty rule for a sequential, bucket-brigade, *learning* swarm, and the learning consequences (own-payoff bid training without counterfactual branches; forfeits in action credit).
- **In-library neighbours**: 《206384》 FairTune Market: A Fair and Trustworthy Marketplace for Fine-Tuned LLMs via Posted-Price & Proper-Scoring Mechanisms (performance-contingent payment against capability misreporting; one-shot posted price); 《411094》 Optimal Mechanism in a Dynamic Stochastic Knapsack Environment (post-allocation penalties); 《73986》 Multi-armed Bandit Problems with Strategic Arms (truthful learning with strategic arms); 《458535》 Truthful Reverse Auctions for Adaptive Selection via Contextual Multi-Armed Bandits (monotone allocation + threshold payments for LLM selection, central learner); 《205969》 Test-Time Compute Games (runner-up-relative payment); 《456712》 Learning to Resolve Alliance Dilemmas in Many-Player Zero-Sum Games (environment-enforced contracts); 《189137》 Shapley-Coop: Credit Assignment for Emergent Cooperation in Self-Interested LLM Agents (Shapley-based pricing among self-interested LLM agents); 《102543》 Scaling Small Agents Through Strategy Auctions (auction routing on short strategies, central scoring). None ties a bond to a bid in a sequential share-based turn auction or analyses capability sorting under limited liability.

---

## 6. Novelty assessment (summary; details and queries in SEARCH_LOG.md)

**Already-done test.** The claimed core contribution has three parts: (i) MPT-style share bids are limited-liability, success-contingent securities, so capability sorting depends only on the rent and reverses when private act-benefits exceed it; (ii) a bid-linked, verifier-settled bond, with sorting condition `kappa >= Delta` for any private benefit, in a sequential bucket-brigade swarm; (iii) using that bond to train bids on own factual payoff instead of counterfactual branches. I checked whether any paper found already contains these parts.

- *(i)* The economic logic exists for static security-bid and procurement auctions: Che & Kim 2010; Zheng 2001; Burguet, Ganuza & Hauk 2012. OpenCitations forward-citation lists of Che & Kim (46 citing works) and Abhishek, Hajek & Williams (16) contain only economics papers. No work applies the logic to learned LLM swarms or to MPT.
- *(ii)* Bonds on agent claims exist:
  - staking/slashing protocols: arXiv 2507.00631 (bonded solver chosen first-come or at random), arXiv 2512.08737, arXiv 2511.03434;
  - slashing in MARL training: arXiv 2610.34121.

  None links the bond to the bid in a turn auction, analyses sorting, or uses share-based credit.
- *(iii)* No paper found changes MPT's settlement or removes its counterfactual bid training. Semantic Scholar lists one citing paper (arXiv 2611.30185, reward hacking in swarms), which is not a mechanism paper.

**Verdict: conditional, moderate novelty.** The parts are known and are cited; the combination and the learning question are not.

**Closest work.**
- *Outside the library:*
  - MPT itself (arXiv 2610.22322, 2026-10-15), the base system.
  - Economy of Minds (arXiv 2606.02859, 2026-06-01): a cash bucket brigade where failure costs wealth through bankruptcy, but bids are fixed and LLM weights frozen.
  - Gemp et al. (arXiv 2610.22201, 2026-10-15): cash-bid LLM markets with learned MLP bid heads.
  - Trustless verification (arXiv 2507.00631): bonded claims slashed after challenge, with no learning and no bid-linked allocation.
- *Inside the library:* 《206384》 FairTune Market: A Fair and Trustworthy Marketplace for Fine-Tuned LLMs via Posted-Price & Proper-Scoring Mechanisms (performance-contingent payment against capability misreporting; one-shot posted price).
- *Library vs. web:* both point to the same kind of remedy (performance-contingent payment, truthful bandit mechanisms). The web work (MPT, Gemp, EoM, staking protocols) is closer to the core contribution than anything in the library, partly because MPT, Gemp et al. and Chang et al. are not yet in the library.

**What remains.**
1. A testable diagnosis of MPT's settlement: anti-sorting when `beta > rho`, pooling at `beta = rho`, and parasitic credit.
2. The WBB rule with an explicit sorting condition, implementable by a ledger-only platform.
3. The empirical question whether WBB lets mixed-motive swarms learn bids without counterfactual rollouts.
4. A discriminating experiment: warranty vs. flat rent at matched mean charge.

If (3) fails, the work shrinks to a mechanism note with a diagnosis.

**Unresolved risks.**
- *OpenAlex was unavailable for the whole run.* The daily credit for this IP was exhausted (HTTP 429, `retry-after` 51,951 s).
- *Semantic Scholar was mostly rate-limited.* Only citation lookups succeeded (papers citing MPT, Gemp et al., Chang et al. 2020 and 《205969》 Test-Time Compute Games); none of the citing papers adds failure-contingent bonds. The keyword search and the citation lookups for 《73986》 and 《411094》 failed. Conference and journal work indexed mainly there (EC, AAMAS) may be missed.
- *Two possible precedents were found by title only and could not be read:*
  - Dellarocas, "Efficiency through feedback-contingent fees and rewards in auction marketplaces with adverse selection and moral hazard" (ACM EC 2003; closed access, abstract elided). It is the most likely precedent for outcome-contingent fees against adverse selection, though for human sellers.
  - Kim & Akella, "Auction-Based Task Allocation Under Untruthful Agents" (AIAA SciTech 2026; publisher page 403).
- *Economics overviews not read:* Skrzypacz 2013 on contingent-payment auctions, and "Rent extraction with securities plus cash" (JoF 2021). They may already contain the static form of the sorting condition.
- *Empirical risk:* LLM bid heads may stay prompt-dominated, so private benefits never produce anti-sorting in practice.

---

## 7. Why this was chosen as Top1

Five candidates were generated from the same diagnosis (details in SEARCH_LOG.md §5):

| Candidate | Idea | Decision |
|---|---|---|
| A — Warranty-Backed Bids | Bid-linked, verifier-settled bond in MPT's settlement; own-payoff bid learning | **Chosen** |
| B — Answer money-back guarantee | Warranty only on the final answer in deep research | Dropped as a separate idea: narrower; overlaps calibrated-abstention / confidence-penalty RL; kept as the deep-research variant of A |
| C — Warranty menu | Agents choose among (window `k`, warranty `w`) contracts as a screening menu | Deferred as an extension of A; needs A's evidence first |
| D — Displacement refund | Forfeits paid to the displaced runner-up | Folded into A as the forfeit-routing ablation |
| E — Bonded public claims | Agents post bonds on public-channel claims (costly talk vs cheap talk) | Deferred: harder to verify claims than progress; extension of A |

A wins on three counts:
- *Directness.* It addresses the user's question head-on: warranties as costly signals that separate strong from weak agents, inside MPT's bidding and settlement, under a ledger-only platform.
- *Testability.* It yields a sharp, falsifiable prediction (anti-sorting under MPT settlement when `beta > rho`) and a clean control (flat rent at matched mean charge).
- *Upside.* It may remove MPT's counterfactual requirement, its stated limitation for irreversible environments.

Its main weaknesses:
- The economic mechanism is borrowed, so novelty rests on the transfer, the sequential bucket-brigade analysis and the learning results.
- It needs verifiable intermediate progress, which deep research lacks.
