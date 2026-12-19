# Know Your Value, Not Your Rival: Leakage-Budgeted Disclosure Keeps Bids Informative in Market-Based Post-Training of Agent Swarms

*InsightPro ideate run, 2026-12-18. Single-agent protocol (web-search draft v3). Main domain: `learning-auctions-pricing`; cross-domain sources: `stackelberg-commitment-design`, `multi-agent-coordination`. Marketing concept in focus: platform-side information design / Bayesian persuasion / disclosure policy.*

---

## 0. Core contribution (two sentences)

In market-based post-training (MPT, arXiv 2610.22322) the winning bid is an **equity share** of the winner's income that is passed back to the previous actor, so one number is at once the allocation priority, the price, and the backward training credit. We argue (a short derivation plus falsifiable predictions) that when agents have mixed motives such a bid stays an *importance report*, and therefore useful credit, only while the bidder is uncertain about the competing bid. We propose a platform disclosure rule, **Leakage-Budgeted Disclosure (LBD)**: at bid time each agent privately sees a ledger-certified estimate of its *own* value and never sees information that predicts its rivals' bids (rival bid histories, public reputations or fulfillment rates, bottleneck recommendations, pre-bid announcements), with an audited cap on how much the certificate leaks about rivals. All public information is routed to the act phase instead.

What this adds to existing work: a mechanism-level account of *which* disclosures help and which hurt in a dual-role (allocation plus credit) market inside training, a concrete disclosure rule with a measurable leakage budget, and a set of predictions about sign and crossover (handoff versus contested turns; motive weight λ) that separate it from "more transparency is better" and from "less information is better".

---

## 1. Problem

### 1.1 Core problem (InsightPro)

- **`learning-auctions-pricing-P0127`** (24 supporting papers, returned by the API in this run): *"Bidders in repeated auctions struggle to learn near-optimal bids from limited feedback because bids simultaneously determine winning probabilities, payments, and feedback visibility…"* In MPT the coupling is tighter still: the bid also sets **how much training credit flows to the previous actor**. So the information the platform gives bidders decides more than bidder regret: it decides whether the swarm's credit assignment works at all.
- Designer-side counterpart, **`stackelberg-commitment-design-P0077`** (10 papers): *"When receiver types, priors, or utilities are unknown… it is difficult for the sender to learn low-regret or near-optimal disclosure schemes."* Here the receivers are LLM bidders that are **being post-trained on the very signals the platform shows them**, so their responses are unknown and non-stationary.

### 1.2 Why it matters

The user's setting is semi-decentralized and mixed-motive. Agents share a goal but hold private information and local incentives; they can talk in a public channel; a lightweight platform keeps only rules and a ledger. The platform does not choose who acts, but it does choose what each bidder sees. That choice is unavoidable: even "show nothing", which is what MPT does today, is a disclosure policy. Yet nothing in the MPT line tells a designer which disclosures improve allocation and which ones trigger herding or underbidding (压价).

### 1.3 Facts about MPT that the idea rests on (from the paper text and the released code, read in this run)

- Paper, Eq. 1: `v_t = r̂_t + b_{t+1} v_{t+1}`, credit `r̃_t = (1 − b_t) v_t`. The winner keeps `1 − b_t` of its accumulated value and passes `b_t` back. A reward k turns later reaches turn t with weight `∏ b_j`.
- Paper, §2.3: bids are trained only on *contested* turns (runner-up bid > 0). The winner's bid is resampled until it loses, two branches are compared by future environment reward, and a Bradley–Terry loss is applied. This trains *who should win*. It does not train *how high the winning bid is*, so the credit magnitude is left to the SFT prior and implicit drift (our reading of the objective).
- Paper, §3.3.4: replacing bids by U(0,1) in the credit computation lowers Iron-Pickaxe reward from about 42 to 31 at matched FLOPs. Bid magnitudes therefore carry useful credit information.
- Code (repo copy): the winner alone pays a rent of 0.05. A comment in `engine.py` records that when every bidder paid rent, REINFORCE "duly bid up" useless turns over a +0.005 margin, so bids are sensitive to small incentive changes. Action rows are trained on **own settled profit minus rent** (`profit_as_reward`). An own-profit policy-gradient path for bid tokens also exists (`cf_preference=False`).
- Code, prompts: the bid prompt contains the environment state and the agent's role only. Bidders see **no market information** (no rival bids, winners, prices, or reputations). If everyone passes, the turn reopens at the 0.2 floor (the paper instead skips the turn).

### 1.4 The obstacle

There is no criterion that separates allocation-improving information from credit-destroying information in a market where the bid doubles as credit. Existing tools fall short in different ways:

- Auction information design optimises seller revenue for fixed rational bidders.
- Empirical LLM information design (Erdogan et al. 2026) works at inference time and reports model-dependent effects.
- The bucket-brigade LLM markets either assume entry competition (Economy of Minds), add competitors per niche (Gemp et al. 2026), or disclose nothing (MPT).

### 1.5 Status after the web check

The bidder-side problem is still active in 2026 (feedback manipulation by shilling: arXiv 2605.22438; one-sided feedback: arXiv 2603.07207). We found no work that varies disclosure inside market-based **post-training**, or that links disclosure to the backward-credit role of bids (see §8 and SEARCH_LOG.md).

---

## 2. Key insight: MPT bids are equity bids, and an equity bid reports importance only under competitive uncertainty

### 2.1 Equity-bid view (cross-domain transfer, G02)

In MPT the winner commits a share `b` of its *own future income* to the previous actor. That is exactly a **security (equity/royalty) bid** in the sense of DeMarzo, Kremer and Skrzypacz (AER 2005). The previous actor is the **seller** of the state it produced. The **auction revenue** is the credit it receives. MPT's winner-paid rent plays the role of the investment cost that, in security-bid auctions, makes share bids separate bidder types. The marketing and ad-auction trade-off "disclosure raises allocation efficiency but lowers revenue" (InfoBid 2503.22726; `learning-auctions-pricing` revenue/feedback entries) becomes, inside MPT, **"disclosure raises allocation quality but can lower upstream training credit"**.

### 2.2 Bid-time objective under mixed motives

We formalise the user's mixed-motive setting with a weight `λ ∈ [0,1]` on the team objective. Our formalisation: `λ = 1` reproduces MPT's team-return bid preference, and `λ < 1` adds the own-profit term that MPT's code already uses for action rows. Let `B_{−i}` be the highest rival bid and `W_i(b | x_i) = P(b > B_{−i} | x_i) + ½ P(b = B_{−i} | x_i)` the bidder's win probability given its bid-time view `x_i`. Then

`J_i(b) = W_i(b | x_i) · [ λ Δ_i + (1 − λ)((1 − b) v_i − c) ]`,

where `Δ_i` is the team gain if i acts instead of the runner-up, `v_i` is i's income if it acts, and `c` is the rent.

### 2.3 Propositions (derived here; proofs are elementary single-crossing arguments, to be written out)

- **A (scale-free equity bids).** If `λ = 0` and `c = 0`, `argmax_b J_i` does not depend on `v_i`: a purely selfish share bid carries no value information. With `c > 0` it depends on `v_i` only through `c / v_i`. This is a known feature of equity bids (DKS 2005) and explains why MPT needs a positive rent.
- **B (importance needs uncertainty).** If `B_{−i}` is known to equal `r`, then for every `λ < 1` any winning best response equals `l⁺(r)`, the lowest grid level above `r`, whatever `Δ_i` and `v_i` are. The bid becomes a *competition report*. If `W_i` is non-degenerate, `log J_i` has increasing differences in `(b, Δ_i)`, so `b*` is non-decreasing in `Δ_i`: the bidder "buys insurance" against losing a turn it should win. The bid is then an *importance report*.
- **Corollary (credit horizon).** At an uncontested specialist handoff with full rival information, `b = 0.2` (the floor), so a reward k handoffs downstream reaches the upstream actor with weight `0.2^k`. Under uncertainty, importance-driven bids of 0.6–0.8 give `0.6^k`–`0.8^k`.

A numerical check on MPT's 5-level grid with rent 0.05 is in `tools/share_br_check.py` (CPU-only, about 10 lines of arithmetic, not an experiment):

- known uncontested ⇒ `b* = 0.2` for all λ and Δ;
- pooled uncertainty with λ = 0.5 ⇒ `b*` rises 0.2 → 0.6 → 0.8 as Δ goes 0 → 0.5 → 2;
- λ = 0 under the same uncertainty ⇒ `b* = 0.2` throughout.

### 2.4 Two consequences

1. Information that predicts rivals' bids (C-information) turns importance reports into competition reports. This holds for any `λ < 1`, and the effect is concentrated at specialist handoffs. Gemp et al. (2026) report exactly this monopsony collapse for frozen-LLM markets with MLP bidders. Our claim is that in MPT the platform's disclosure can *create or prevent* it.
2. Information about the bidder's **own** value (V_own) makes the importance report more accurate without telling the bidder what the rivals will bid. Bucket-brigade theory wants winning bids to track the buyer's value of the state; Economy of Minds Thm. 1 obtains this through entry competition, which MPT's fixed three-agent population lacks. LBD replaces entry competition with **competitive uncertainty plus self-calibration**.

---

## 3. Mechanism: Leakage-Budgeted Disclosure (LBD)

The settlement is unchanged: first-price revenue share, winner-paid rent, floor reopen. The platform still decides nothing about who acts. Only the views change.

### 3.1 Bid-phase view (private)

`x_i^bid = ( o_t, role_i, cert_i(κ_t), com(κ_t) )`, where:

- **`κ_t`** is a coarse ledger state class, for example (turn bucket, last tool or verb, progress flags). The exact features are not yet decided.
- **`cert_i(κ)`** is a **private own-value certificate** in K tiers. It is computed by the ledger from i's *own* history in κ over a sliding window:
  - (a) outcome advantage after i's wins: `ĝ_i(κ) = mean[ R_{t:t+H} | i won at κ ] − R̄(κ)`. The baseline `R̄(κ)` is actor-independent, so the certificate is absolute rather than relative to a named rival.
  - (b) fulfillment rate (兑现率) `ρ_i(κ) = P(own environment reward + team return over H turns > rent-equivalent | i won at κ)`.
  - Both statistics are built from environment outcomes, not settled profits, so that downstream shading does not contaminate them.
  - Where available they are refined with i's counterfactual-branch records, which MPT already produces for Bradley–Terry training.
- **`com(κ)`** is a **public common-value tier**: the ledger's actor-independent return-to-go `R̄(κ)`. It carries no information about who should act.

### 3.2 Never shown at bid time

Rival bids (current or past), identities of recent winners, rival reputations or fulfillment rates, platform bottleneck recommendations, and pre-bid public-channel messages.

### 3.3 Act-phase view (public)

`x_i^act = ( o_t, public channel, public ledger summary )`. This holds everything that helps the winner *act* well: others' claims and plans (advertising), recent actions, track records. Because MPT already uses separate bid and act prompts, this **phase separation** costs nothing.

### 3.4 Leakage audit and budget

For any candidate bid-time signal σ:

`Λ(σ) = E[ log q(B_{−i} | o_i, σ_i) − log q(B_{−i} | o_i) ]`,

where `q` is a small probe (for example a logistic or MLP classifier over the 5 bid levels on frozen text embeddings or κ features), trained on logged rollouts and evaluated on held-out logs. We accept certificate designs (tier count K, which statistics to include, smoothing window) with `Λ ≤ ε`, and re-audit every N iterations because policies drift. We also report the **residual leakage** `E[log q(B_{−i} | o_i)] − E[log q(B_{−i})]`. This measures how much the environment observation alone already reveals about the rival bid, and so bounds how much leverage the platform has.

### 3.5 Selecting the design

Among designs that pass the budget, choose by allocation accuracy and credit horizon (§5.2) on validation episodes.

Optional extension: **counterfactual disclosure branches**. Restore a contested turn, re-run only the bid stage under an alternative disclosure, and if the winner changes, roll out both branches. This gives a direct estimate of a disclosure's allocation effect from MPT's existing snapshot and restore machinery.

### 3.6 Mixed-motive bid training (our construct, for the user's setting)

The Bradley–Terry label from MPT's branches becomes `s_i(branch) = λ R_team(branch) + (1 − λ) Profit_i(branch)`. Both quantities are computable from the two branches; profit uses truncated settlement inside the branch window. Optionally, MPT's own-profit policy-gradient bid rows are added. `λ = 1` is MPT.

---

## 4. Borrowed insights and how each shaped the mechanism

| Entry (domain) | What the library says | How it was used |
|---|---|---|
| `learning-auctions-pricing-I0131` (17 papers; member m182587 = 《182587》 *Leveraging the Hints: Adaptive Bidding in Repeated First-Price Auctions*) | Feedback or hints about the highest competing bid let a first-price bidder approach the regret-optimal **shaded** bid; interval hints beat point hints. | Inverted: what is bidder-optimal is credit-destructive in MPT, so the platform must *not* supply competing-bid hints at bid time. The leakage probe `q(B_{−i}|·)` is literally a hint-quality meter. |
| `learning-auctions-pricing-I0343` (2 papers: 《183783》 *Learning to Mitigate AI Collusion on Economic Platforms*; 《376946》 *Price Stability and Improved Buyer Utility with Presentation Design: … Amazon Buy Box*) | A platform that does not set prices can still change learned sellers' incentives to undercut or collude by designing presentation and visibility; effects depend on feedback information and commitment. | Template for a "rules plus ledger only" platform that shapes learned bidding through what it shows. Brero et al. also motivate re-auditing after learners re-adapt. |
| `stackelberg-commitment-design-I0099` (8 papers) and `stackelberg-commitment-design-I0136` (member m408474 = 《408474》 *Revenue Enhancement via Asymmetric Signaling in Interdependent-Value Auctions*) | Private versus public signals change what is achievable. With mixed private and common values, *asymmetric* signals can raise auction revenue, while under pure common values disclosure does not raise second-price revenue. | Certificates are private and agent-specific, aimed at the "revenue" that matters here (upstream credit). The only public signal (`com`) is common-value and identity-free. Its effect on bids is treated as an open empirical question because of I0136's negative common-value result. |
| `multi-agent-coordination-I0116` (3 papers: 《204405》 *Narrowing the Collaboration Gap, Probably*; 《103095》 *Systematic Failures in Collective Reasoning under Distributed Information in Multi-Agent LLMs*) | Groups over-weight shared evidence. Communicating *calibrated probabilities* helps peers more than communicating actions, and only if calibrated. | Disclose calibrated ledger statistics (certificates), not raw actions (bid histories). Public signals crowd out private evidence, which is the herding channel; hence the conformity index. |
| Paper 《202368》 *Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions* (`multi-agent-coordination`) | Surviving bids approach the value of the state through bankruptcy and entry at "incumbent bid + ε" (App. C.1). | MPT has no entry. LBD substitutes competitive uncertainty for entry pressure. |
| Paper 《195042》 *Information Design in Multi-Agent Reinforcement Learning* (`stackelberg-commitment-design`) | A learned sender must respect obedience constraints or receivers ignore it; signalling changes receivers' trajectories (non-stationarity). | Motivates a structured, audited signal family rather than a free-form learned signaller, and the optional counterfactual-branch evaluation. |

Outside the library, read in this run:

- DeMarzo–Kremer–Skrzypacz (2005): security-bid auctions.
- Banchio–Skrzypacz (2022, arXiv 2202.05947): Q-learners tacitly collude in first-price auctions without feedback; "minimum bid to win" feedback restores competitiveness.
- Gemp et al. (2026, arXiv 2610.22201): monopsony failure.
- Bajari–Yeo (NBER w14441): FCC anonymous bidding limits tacit collusion.

---

## 5. Falsifiable predictions and measurements

### 5.1 Disclosure arms (they map onto the user's examples)

| Arm | What bidders see |
|---|---|
| D0 | MPT: nothing |
| D1 | Public last-K bids and winners (他人历史出价) |
| D2 | Public ledger bottleneck hint (瓶颈提示) |
| D3 | Public per-agent fulfillment rates (公开兑现率) |
| D4 | Private *relative* certificate (own counterfactual win-rate versus runner-up) |
| D5 | Pre-bid public-channel announcements (广告 before the auction) |
| **LBD** | Private absolute certificate, phase separation, leakage budget |

### 5.2 Measurements (all computable from MPT logs and branches)

- **Credit horizon** `H = E_t[ Σ_{k≥1} ∏_{j=t+1}^{t+k} b_j ]`.
- **Bid informativeness** `ι = Spearman(b_win, Δ̂)` on branch pairs.
- **Handoff bid**: the mean winning bid when the runner-up bid is 0.
- **Contested-turn rate**: the supply of Bradley–Terry pairs.
- **Conformity index**: the partial R² of the bid on the disclosed public statistic, controlling for own-state features.
- **Allocation accuracy**: the share of branch pairs in which the actual winner's branch scored at least as well.
- **Misalignment rate**: the share of contested turns where `sign(ΔR_team) ≠ sign(ΔProfit_i)`.
- **Leakage** Λ.

### 5.3 Predictions

- **H1 (shading at handoffs).** For λ < 1, D1, D2, D3 and D5 lower the handoff bid toward 0.2 and shorten H relative to D0 and LBD. Performance loss is larger on terminal-reward deep research than on milestone-rewarded crafting.
- **H2 (sign flip by contestedness).** On *contested* turns D1 can **raise** winning bids, consistent with Banchio–Skrzypacz. So the net effect of transparency has opposite signs on handoff and contested turns, and its sign at the task level follows the task's handoff share.
- **H3 (λ crossover).** LBD's advantage over D1 in H and ι grows with λ (the insurance motive). As λ → 0, withholding rival information can instead produce tacitly collusive low bids (Banchio–Skrzypacz), and LBD loses its advantage. The crossover λ* is itself a measurable quantity. This is the main signature that separates the mechanism from "less information is better".
- **H4 (informativeness carries the credit value).** The gain of learned-bid credit over random U(0,1) credit (MPT's own ablation) shrinks under D1 and D5 and is preserved under LBD.
- **H5 (herding).** D1 and D3 raise the conformity index and shift the contested-turn rate, starving or flooding Bradley–Terry pairs. LBD and D0 do not.
- **H6 (calibration value).** LBD's allocation accuracy is at least D0's, with the gap largest right after population changes (MPT's 3 → 6/12-agent copies and dropout), because certificates re-calibrate without weight updates.
- **H7 (advertising as a price-cutting device).** Under D5, an agent that announces "I'll take crafting" before the auction later wins at a lower bid than without the announcement. Routing announcements to the act phase removes the effect without hurting action quality.
- **H8 (rent).** With λ = 0 and c → 0, bids become value-blind under every arm (Proposition A). A rent sweep tests this.

**A competing prediction we take seriously (from marketing, read in the final search).** Zhu & Song (arXiv 2410.05535) study a search-ad platform that discloses bid recommendations. They find that many advertisers are *bid-adhering* (they follow the recommendation) and that moderately more disclosure raised both revenue and efficiency in their GSP counterfactuals. If small LLM bidders behave like bid-adherers, D2 (bottleneck hint) could *raise* allocation accuracy at contested turns. It could still shorten H at handoffs, because the hint makes the turn's contestedness public, so D2 is the arm where the allocation effect and the credit effect can diverge. We therefore measure both separately. A D2 arm that wins on allocation accuracy *and* on H would count against LBD. Note also that a platform whose recommendation is followed is in effect choosing the actor, which the user's semi-decentralized premise rules out.

---

## 6. Validation sketch (no experiments have been run; resources marked as undecided)

### Stage 0 (cheap, CPU)

A stylised handoff-chain simulator:

- K stages, three specialists with role-dependent success probabilities;
- terminal or dense reward;
- action competence that improves with credit-weighted practice;
- bandit or mirror-descent bidders with the λ-mixed objective on MPT's 5-level grid;
- arms D0, D1, D2, LBD.

This checks H1–H3 and H8 before spending GPU time.

### Stage 1

MPT deep research (3 × gemma-4-E2B, OpenResearcher, binary terminal reward), using the released code.

- Arms: D0, D1, D2, D5, LBD, with λ ∈ {1, 0.5, 0.2}.
- At least 2 seeds per arm. The seed count and budget are undecided.
- Priority order if budget is tight: (D0, D1, LBD) × λ ∈ {1, 0.5}.

### Stage 2

Embodied crafting, which has a high handoff share and milestone rewards, to test the cross-task prediction H1/H2. Plus the inference-time population-scaling and dropout tests (H6).

### What would change our judgment

- If H1 fails for LLM bidders at λ = 0.5 (handoff bids do not fall under D1), LLM bidders are not exploiting rival information and the shading channel is moot.
- If residual leakage from `o_i` alone is near-total, the platform has little leverage and settlement or rent design should be studied instead.
- If H3 shows no crossover, the insurance mechanism is not what is operating.

### Undecided

κ features, certificate window and tiers, probe architecture, ε, H for outcome windows, seed counts, and whether Stage 2 is affordable.

---

## 7. Failure conditions (observations that would overturn the core hypothesis)

1. For λ ∈ (0,1), disclosing rival bids (D1) does not lower winning bids at handoff turns relative to D0, or lowers them without shortening H or hurting returns.
2. Bid informativeness ι, or the learned-versus-random credit gap, is unchanged across arms. Then bids are not the carrier of credit information that disclosure acts on.
3. The rival bid is nearly fully predictable from the environment observation alone (residual leakage ≈ total), so disclosure cannot change bidders' competitive uncertainty. This is a concrete risk in MPT: all three agents start from the same base model, and arXiv 2607.26385 reports that two deployments of one LLM have correlated residual bid components (+0.053, versus about 0 across models). So an agent may "know its rival" by introspection, whatever the platform shows.
4. LBD's certificate leaks as much as D2 or D4 under the probe, i.e. own-value certificates are not separable from rival information in practice.
5. LBD is worse than D0 in allocation accuracy or final return at λ = 1, so certificates mislead or crowd out bidders' own reading of the state.
6. No λ crossover: LBD dominates or is dominated at all λ, which contradicts the insurance account.
7. Herding (conformity) effects dominate everything and do not depend on λ. Then a simpler "hide public statistics" rule explains the results and the equity-bid theory adds nothing.

---

## 8. Previous work and difference

Read depths are given in IDEAS.json. 《n》 marks an InsightPro paper id.

| Work | Overlap | Difference |
|---|---|---|
| **MPT**, Xu et al., arXiv 2610.22322 (full text plus code; not in InsightPro) | Setting and mechanism we build on | MPT shows bidders no market information, trains bids only on contested turns with team-return preferences, and never studies disclosure or mixed motives in bidding. |
| **Decentralized LLM Workflows via Sequential Auctions**, Gemp et al., arXiv 2610.22201 (Oct 2026) | Closest outside the library on mechanism. Shows first-price bucket-brigade markets shade bids and that monopsony collapses backward value flow | Frozen LLMs with MLP bidders, absolute prices, binary win/loss feedback. The remedy is more competitors per niche. No disclosure arms, no LLM weight training with credit, no own-value certification, no leakage budget. |
| **Who Should Know What? Empirical Information Design for Multi-Agent LLM Economies**, Erdogan et al., arXiv 2611.07667 (Nov 2026) | Closest outside the library on concept: disclosure policies compared with rules held fixed; "value discovery versus value capture" | Inference-time frontier models in trade, bargaining and double auctions. No credit chain, no training, no structural rule for what to disclose, results model-dependent. |
| 《202368》 **Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions** (Qi et al., arXiv 2606.02859) | Closest inside the library: bucket-brigade auctions among LLM agents | Each agent's bid is fixed at birth; the population evolves through prompt mutation, bankruptcy and entry, and entry competition drives surviving bids to value. Weights frozen. No disclosure design. |
| 《195042》 **Information Design in Multi-Agent Reinforcement Learning** (Lin et al., arXiv 2305.06807) | Learned signalling with obedience constraints | No auctions or credit. A sender with private state information rather than a ledger. |
| **Artificial Intelligence and Auction Design**, Banchio & Skrzypacz, arXiv 2202.05947 | Feedback design changes learned first-price bidding | Symmetric, always contested, Q-learning, no credit role. Our H2/H3 predict when their sign reverses. |
| **InfoBid**, arXiv 2503.22726 | Disclosure trade-off (efficiency versus revenue) with LLM bidders | Second-price, simulation only. |
| 《183783》 **Learning to Mitigate AI Collusion on Economic Platforms** (Brero et al., arXiv 2202.07106) | Platform-side rule learning against RL sellers | Pricing, not dual-role bids. |
| **Bidding with Securities**, DeMarzo, Kremer & Skrzypacz (2005) | Equity-bid theory (Proposition A is a known consequence) | Static rational bidders, no learning, no disclosure-to-credit link. |
| **Rules, Not Roles (AMMA)**, arXiv 2612.28492 (Dec 2026) | Evolves system rules including information disclosure; reports diversity collapse under shared reward and public history | MLE search, no auctions or credit. |
| **LLM Multi-Agent Systems Are Vulnerable to Herding and Runaway Cascades**, arXiv 2610.30769 | Herding under exposure to public cumulative counts | — |
| **AgentLance**, arXiv 2608.23867 | Repeated LLM labour market with public reputations | VCG-style payments, under which rival information cannot be used to shade. |
| **Design Information Disclosure under Bidder Heterogeneity in Online Advertising Auctions**, Zhu & Song, arXiv 2410.05535 (Oct 2024) | Marketing-side disclosure design. The platform's bid recommendations are followed by "bid-adhering" advertisers, and moderate disclosure raises revenue and efficiency | Human advertisers in GSP, structural estimation. No credit role of bids, no training loop. Provides the competing prediction for our D2 arm. |
| **Comparing Market Mechanism Efficiencies**, arXiv 2605.31072 (May 2026; finance) | Other-discipline analogue: opaque order books (dark pools) beat transparent ones in welfare because visibility creates wasteful strategic timing games | Queueing traders, no learning agents or credit. Supports "hide rival-predictive information" only by analogy. |
| **Collusion with Competitive Marginals**, arXiv 2607.26385 (Jul 2026) | LLM bidding agents from the same model have correlated residual bids that single-agent audits cannot see | Audit and collusion paper, not disclosure design. Relevant to our residual-leakage risk. |

---

## 9. Novelty check (summary; details in IDEAS.json and SEARCH_LOG.md)

**Searches.** Three rounds:

- Opening survey: 12 query groups over arXiv (API and website listing), Crossref, DataCite and a general web search.
- Cross-check after InsightPro: about 15 groups, plus forward-citation lookups for 4 papers (2 succeeded via Semantic Scholar, 2 failed).
- Final search: 16 arXiv API groups sorted by submission date (6 of them were rewrites after the first versions matched 0 papers), 2 Crossref groups, 1 DataCite group, 1 web search, 2 InsightPro semantic searches, and 2 forward-citation retries. These include neighbour-field and other-discipline phrasings from security-bid/equity auctions, FCC anonymous bidding, classifier-system bucket brigades, algorithmic collusion, and ad-auction disclosure (marketing).

Details are in SEARCH_LOG.md. Gaps, recorded as gaps and not as passes:
- OpenAlex search and citation filters returned HTTP 429 on every attempt (single-work metadata lookups did work), so Crossref and DataCite were used instead.
- Forward citations of MPT itself could not be retrieved: both OpenAlex and Semantic Scholar returned 429.
- Semantic Scholar shows 0 citers of Gemp et al.

**Already-done test.**

- "Disclosure changes LLM-agent market outcomes": done (Erdogan et al.; InfoBid).
- "First-price bucket-brigade markets shade and monopsony breaks credit": done (Gemp et al.).
- "Equity bids are value-blind without a fixed cost": known (DKS).
- "Withholding bidder information limits collusion": known in market design (FCC anonymous bidding; Bajari–Yeo).

Not found: disclosure as a design variable inside market-based *post-training*; the link from disclosure to the bid's role as backward credit; the importance-insurance account with its handoff/contested sign flip and λ crossover; an own-value certificate plus leakage budget plus phase-separated disclosure rule.

**Closest work.** Inside the library: 《202368》 Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions, and 《195042》 Information Design in Multi-Agent Reinforcement Learning. Outside the library, and closer to the core contribution than anything in the library: Gemp et al. (2610.22201) on mechanism and Erdogan et al. (2611.07667) on concept. Both are October–November 2026 and share authors or citations with the MPT line, so a near-term follow-up by those groups is a real duplication risk.

**Remaining contribution.** The diagnosis (disclosure → bid role → credit horizon, with H2/H3 as distinguishing signatures), the LBD rule, and the measurement toolkit (leakage, residual leakage, ι, H, conformity, misalignment), tested inside MPT training.

---

## 10. Honest self-assessment (scientific potential)

**If the core holds**, the field gains:

- a principled answer to "what should a market-based multi-agent training platform show its bidders?";
- an explanation of when transparency helps and when it hurts (handoff share, motive weight);
- a cheap, deployable rule plus audit metrics for MPT/EoM-style systems.

That is enough for a solid workshop or main-track paper **if** Stage 1 shows H1 and H3 with clear effect sizes.

**Strongest grounds.**

- MPT's own random-credit ablation shows bid magnitudes matter for credit.
- Gemp et al. observe monopsony collapse.
- The best-response arithmetic is simple and checked on MPT's grid.
- Herding in LLM populations under public counts is documented (2610.30769, AMMA).
- Market design already withholds rival information for anti-collusion reasons.

**Weakest links.**

1. The theory is elementary and partly known (equity bids). The novelty is the transfer and the predictions, not the lemma.
2. LLM bidders may not exploit rival information as rational bidders would. They may instead *follow* disclosed hints, like the bid-adhering advertisers in Zhu & Song (2410.05535), in which case D2 could help allocation. H1 is an empirical bet.
3. Environment observations, and a shared base model, may already reveal contestedness (residual leakage; compare 2607.26385), shrinking the platform's leverage.
4. The mixed-motive λ objective is our construct; MPT's paper uses λ = 1 for bids.
5. For λ near 0, withholding information can foster tacit collusion (Banchio–Skrzypacz), so LBD is not universally good. We state this as H3 rather than hide it.
6. Compute cost of MPT-scale arms.

**Verdict.** Conditional: a substantive and independent contribution if (i) LLM bidders' handoff bids respond to rival disclosure at intermediate λ and (ii) residual leakage leaves room for platform leverage. If (i) fails, the work reduces to a negative result about LLM bidders' strategic use of information. That is still informative but smaller.

---

## 11. Why this was chosen as Top1 among the candidates explored

| Candidate | Fate |
|---|---|
| **C1** Ledger-certified public advertising (the ledger tags public claims with track records) | Dropped as a standalone idea. Our analysis classifies public reputations and claims as rival-predictive (C-) information at bid time, and herding evidence (2610.30769) argues against it. Retained as the act-phase component of LBD. |
| **C2** Herding-aware disclosure to keep the supply of contested turns for Bradley–Terry learning (incentivized-exploration style) | Folded in as a measured channel (contested-turn rate, conformity). As a sole focus it ignores the credit role of bids, which is what makes MPT distinctive. |
| **C3** A learned platform signaller with obedience constraints (Lin et al. style) | Too close to Lin et al., and it runs straight into P0077 (unknown, non-stationary receivers). Kept only as the optional counterfactual-disclosure-branch extension. |
| **C5** Changing settlement to second-price or credit-conserving Vickrey (CCV) instead of changing information | Rejected. Gemp et al. show CCV starves upstream agents and Vickrey needs subsidies. In MPT's frequent uncontested turns second-price passes back almost nothing. |
| **C4 = LBD** | Chosen. It is the only candidate that acts on the dual role of the bid, gives distinguishing predictions (H2, H3), needs no change to the rules or settlement (so the platform stays "rules plus ledger"), and is cheap to implement on the released code. |
