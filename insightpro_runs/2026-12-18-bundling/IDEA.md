# Bundle-and-Test: Package Bids with Counterfactual-Unbundling Settlement for Market-Based Post-Training of Semi-Decentralised LLM Agent Swarms

*InsightPro ideate run 2026-12-18-bundling. Marketing concept crossed with MPT: bundling / package deals / combinatorial auctions. Single Top1 idea.*

**One-sentence summary.** MPT agents can only bid for one turn at a time, so they cannot say "this step is worth a lot only if *that* agent acts right after me". We let agents co-sign short multi-slot **package bids** (a schedule of who acts in the next k ≤ 4 turns, possibly several agents) on the public channel. Packages compete with ordinary single-turn bids under a fixed platform rule. During training, each sampled package is replayed against an **unbundled twin** from the same restored state. Non-members are held at their twin credit, and members become residual claimants of the difference. As a result, a coalition gains from bundling exactly when the bundle creates value for the swarm, and turn-hoarding cartels pay for the harm they cause.

---

## 1. Problem

**Core InsightPro problem (main domain multi-agent-coordination):** `multi-agent-coordination-P0037` (9 supporting papers): *"In tasks requiring multiple experts, LLM multi-agent systems struggle to convert member capabilities into reliable group performance; insufficient coordination among roles, information, and actions weakens complementary contributions"*. Its mechanism field reads: *"strong local capabilities do not guarantee correct role handoffs, information use, or joint actions."*

The same obstacle, stated in neighbouring domains (all returned by the API in this run):
- `coop-marl-P0059` (27 papers): decentralised policies cannot produce compatible joint behaviour; "independent sampling lacks action correlation".
- `multi-agent-coordination-P0146` (15 papers): RL for LLM multi-agent collaboration with sequential turn-taking cannot separate team contributions.
- `cooperation-norms-P0090`: self-interested LLM agents cannot agree on cooperative actions and compensation because "local rewards ignore collective externalities".
- `learning-auctions-pricing-P0312`: in sequential procurement with complementarities, an item's value depends on the whole bundle (the exposure problem).

**Why it matters.** MPT (arXiv 2610.22322) showed that letting LLM agents learn *when to participate* through bids beats fixed orchestration (41.5 vs 25.4 for Graph-of-Agents on Iron Pickaxe). Its tasks, however, are chains of prerequisites: logs, then planks/table, then pickaxe, then ore, then smelting; or search, then open, then find. The value of an enabling step depends on a specific complementary step by another agent following it.

**The obstacle in MPT-style markets (what is actually missing):**
1. *Single-turn prices cannot express complementarity across turns or agents.* At turn t every agent bids one share b ∈ {0, 0.2, ..., 0.8} for that turn only. An enabler is **exposed**: when it bids, it cannot condition on who wins turn t+1. This is the classical exposure problem of sequential single-item auctions, which combinatorial auctions remove with package bids (Ausubel and Milgrom 2002; library entries `learning-auctions-pricing-P0312` and `-I0042`, the latter stating that efficiency depends on "whether prices can express combinatorial preferences"). Observable symptoms in MPT:
   - bids saturate at the top level and ties are broken uniformly at random (MPT App. C, deep-research decision 2: Searcher 0.8 vs Opener 0.8);
   - backward credit decays as a product of bids (each ≤ 0.8).
2. *Coordination that does arise is unpriced.* EoM, the precursor market (library paper 202368), proves in its App. C.5 that colluding agents make the **cartel** the unit of selection, and that a cartel with non-negative external drift "may persist or even form a monopoly". MPT's own code had to patch a turn-grabbing incentive with a winner-only rent (comment in `src/economy_engine/engine.py`). Our target setting adds a public channel, private information and private local incentives. Letting agents coordinate there without pricing the coordination invites tying and turn hoarding.
3. *Web check: recent credit-assignment advances do not remove this obstacle.* C3 (2026), COSAC (2604.17693), LEMON/COLLATOR (2605.14483), RoleFlow-SECPO (2610.30429) and Counterfactual Supervision (ICLR 2027 submission) give much better per-turn or per-message credit. All of them take *who acts when* as given (a fixed order or an orchestrator's design). None gives decentralised agents a language for committing jointly to a multi-agent schedule.

**Status after the web check:** P0146's per-turn credit part has been advanced substantially by 2026 work, so we do not claim a new per-turn estimator. The allocation-side obstacle (no way to express or price complementarity in decentralised learned turn markets) remains open. No paper found adds package bids to MPT/EoM-type markets (details in §7).

---

## 2. Setting (semi-decentralised, mixed-motive)

- **Agents.** N agents with separate parameters, as in MPT (e.g. Logger/Miner/Smith; Searcher/Opener/Finder). Tasks are episodic with verifiable rewards.
- **Public channel C.** An append-only board that every agent reads. Messages are cheap talk unless co-signed.
- **Platform P, rules and ledger only.** P does four things and takes no task decisions:
  1. validates message formats and signatures;
  2. clears each turn with a fixed rule;
  3. keeps the ledger (credits, which are the agents' training signals);
  4. during training, samples and runs counterfactual twins.
- **Mixed motives.** Agent i's training utility = ledger credit + a private term ε_i. Examples of ε_i: a per-acted-turn bonus λ, or a role KPI such as "Miner +x per ore mined". The variant with private observations gives each agent role-specific information that the others cannot see unless it is posted on C.

---

## 3. Mechanism

### 3.1 Bid language: mixed bundling
At each turn t, agent i emits, in one bidding response:
- a **singleton bid** b_i ∈ L = {0, 0.2, 0.4, 0.6, 0.8} (exactly MPT; 0 = pass);
- optionally a **package proposal** P = (σ, β), posted on C:
  - σ = (i_1, ..., i_k) is a slot schedule, 2 ≤ k ≤ K (K = 4); its members are M(σ), and the proposer must be i_1 (single proposer per package, following the single-proposer condition of Formal Contracts);
  - β ∈ L is the entry share, i.e. the share of the package's accumulated value passed back to the agent that acted before the package;
- for every open proposal that lists i, an **endorsement**: either *accept* together with a binding internal pass-back share q_{i,j} ∈ L for each of i's slots j ≥ 2, or *decline*.

A package is **valid** iff every member endorsed. The platform checks validity, never quality. Singletons and packages coexist (mixed bundling, in marketing terms), so bundling is never forced.

### 3.2 Clearing (fixed platform rule)
- The highest of {b_i} ∪ {β_P : P valid} wins the turn. A package wins ties against singletons (this targets the random 0.8-vs-0.8 ties; it is ablated). Ties between packages are broken at random.
- A winning package reserves slots t, ..., t+k−1, and the scheduled member acts in each slot.
- At its own slot, a scheduled member may emit `RELEASE` instead of acting. The package then dissolves and singleton auctions resume. This clause implements the commit-versus-switch trade-off of `coop-marl-P0051`.
- Non-members do not bid during held slots, which saves (N−1)(k−1) bid generations per package.
- Ablation (candidate C3, "contestable packages"): outsiders keep bidding at held slots; an outsider bid above the slot's internal share takes the slot and dissolves the package.

### 3.3 Action credit: unchanged MPT bucket brigade
The bucket-brigade recursion is unchanged:
- v_t = r̂_t + β_{t+1} v_{t+1};
- r̃_t = (1 − β_t) v_t − rent.

The only change is which share β_t is used:
- the entry share β_P at the package's first slot;
- the endorsed internal share q at its later slots;
- the singleton bid at ordinary turns.

Each agent is trained with REINFORCE and a per-agent mean baseline (MPT Eq. 2). **Packages change who acts, not the meaning of credit**, so MPT's action-training path is reused as is.

### 3.4 Counterfactual-unbundling (CU) test and hold-harmless settlement
For a sampled package P that started in state s_t (training only, bid-phase iterations; MPT already snapshots and restores states for its contested-turn branches):
- **Branch A (bundle).** Restore s_t and execute P (members re-sample actions) for its realised length k' ≤ k. Then continue for H singleton MPT turns (H = 4 by default, matching MPT's `cf_p`).
- **Branch B (unbundled twin).** Restore s_t, disable package proposals, and run singleton MPT auctions for k' + H turns.
- For every agent j, U_j^X is j's total brigade credit inside branch X's window, rents included. It also includes the pass-back that the agent acting just before t (the predecessor) receives from the window's first actor. With the recursion truncated at the window end, conservation gives Σ_j U_j^X = R̂^X − rent^X, where R̂^X is the (seg-scaled) reward in the window.
- The **unbundling gap** (measured synergy) is Δ = R̂^A − R̂^B.

**Hold-harmless settlement (ledger definition of package-decision payoffs):**

    ũ_j = U_j^B                                     for every non-member j ∉ M   (held harmless at the twin)
    ũ_m = U_m^A + w_m · Σ_{j∉M} (U_j^A − U_j^B)     for every member m ∈ M      (residual claimants)

Here w_m is m's fraction of the executed slots (the default; this rule is open, see §5).

**Proposition (follows directly from conservation; to be stated and proved in the paper):**
- (a) *Budget balance:* Σ_j ũ_j = Σ_j U_j^A, so the ledger creates no credit.
- (b) *Outsider invariance:* a non-member's settled payoff does not depend on whether the package formed, so outsiders have no incentive to sabotage or block a package.
- (c) *Aligned coalition incentive:* the members' joint gain from bundling is Σ_m (ũ_m − U_m^B) = Σ_j (U_j^A − U_j^B) = Δ − (rent^A − rent^B). This equals the measured synergy up to rent differences, which vanish when both branches have the same number of won turns.

So a coalition gains from bundling iff the bundle raises swarm reward, and a hoarding package (Δ < 0) bears its full externality. This is a coalition-level Clarke/difference-reward rule made budget balanced by holding outsiders at their counterfactual. The executable twin plays the role of the "runner-up allocation" in second-price logic (`learning-auctions-pricing-I0414`). How the joint gain is split among members is left to the endorsed internal shares q, i.e. to negotiation on the channel.

### 3.5 Training the package decisions
Package decisions are trained as Bradley–Terry pairs (MPT Eq. 3), in MPT's bid phase (one bid step per four action steps):
- **Proposer pair.** The response containing P versus a re-sampled response of the same agent without a proposal (at most 3 tries, as in MPT's resampling). The pair is ordered by the proposer's **own** settled utility in each branch: ũ_{i1} + ε^A_{i1} versus U^B_{i1} + ε^B_{i1}.
- **Endorser pairs.** For each member m, *accept* versus *decline*, ordered by ũ_m + ε^A_m versus U^B_m + ε^B_m. A decline means the package does not form, so Branch B is the right counterfactual.
- Pairs with equal values are discarded.
- **Reference arm "PB-team".** All pairs are ordered by Δ instead (MPT's own convention of ordering bid pairs by branch return). This imposes alignment by fiat and serves as an upper reference for the self-interested arms.
- Singleton bids are trained exactly as in MPT, on contested turns.
- Optional variant: also add the externality term w_m · Σ_{j∉M}(U_j^A − U_j^B) to members' action rows inside the package.

### 3.6 Public channel and private information
Proposals expose information, e.g. "I hold 3 logs; Smith can craft a table next". Packages are binding and ledger-enforced, so talk on C becomes *causal* coordination rather than cheap talk. Recent work shows that much LLM "coordination talk" does not change behaviour (2612.08633). In the private-observation variant we test whether agents learn to disclose exactly when disclosure raises their settled payoff.

---

## 4. Grounds and how the borrowed insights shaped the design

| Borrowed InsightPro entry (domain) | What it says | How it shaped the mechanism |
|---|---|---|
| `learning-auctions-pricing-I0042` (learning-auctions-pricing, 12 papers) | combinatorial-auction efficiency depends on whether prices can express combinatorial preferences | diagnosis: single-turn shares cannot express complementarity → add packages; but use an agent-proposed, length-bounded language instead of central value elicitation (MLHCA/FastCombo assume a central auctioneer) |
| `learning-auctions-pricing-P0312` / paper 376967 (BAFO) | complementarity: an item's value depends on the full bundle; exits destroy bundles; price-freezing commitments coordinate partners | binding co-signed packages = commitment that removes exposure; RELEASE handles exits explicitly |
| `coop-marl-I0142` (coop-marl, 52 papers) | counterfactual, coalition and transfer rewards give individual signals; inaccurate estimates distort | coalition-level counterfactual (twin) instead of a learned critic; budget-balanced transfer to outsiders |
| `multi-agent-coordination-I0072` (4 papers) | removing or replacing agents counterfactually quantifies influence | the unbundled twin is a "replace the bundle by the market" counterfactual from the same state |
| `learning-auctions-pricing-I0414` (paper 205969) | paying relative to the runner-up aligns provider choices with welfare | settlement relative to the executable alternative allocation (twin) |
| `cooperation-norms-I0112` (3 papers) + paper 457073 (Formal Contracts) | contracts and compensation sustain cooperation only if enforceable; single proposer | ledger enforcement; one proposer per package; contract space = schedules + shares |
| `coop-marl-I0257`, `coop-marl-P0051` | macro-actions need boundary handling; persistent intentions vs timely switching | short K, settlement at the realised boundary k', RELEASE clause |
| EoM paper 202368 (multi-agent-coordination) | payments to predecessors give multistep credit; read App. C.5: cartels can persist | settlement is aimed exactly at cartel capture |

External grounds read in this run: Chang et al. 2020 (Vickrey society; options in semi-MDPs; read §4–5); EoM (read §2.2, App. C.4–C.5); MPT (read §2); AgentLance (read §3); COSAC (read intro); Shapley-Coop (read abstract and intro); Formal Contracts, Voluntary Commitment and Mediated MARL (abstracts).

---

## 5. Hypotheses, predictions and the validation sketch

**Core hypothesis H.** In MPT-style learned markets, the bottleneck in prerequisite-heavy tasks is partly the *expressiveness of the allocation language* (exposure), not only credit assignment. Packages priced by the CU hold-harmless settlement remove the exposure without inviting cartel capture under private incentives.

**Falsifiable predictions**
- **P1 (complementarity dial).** In a synthetic relay task with complementarity c and hand-off decay d, the reward gain of PB-CU over MPT increases with c and with tighter d, and is about 0 at c = 0.
- **P2 (where packages appear).** Learned packages are short (k = 2–3) and concentrate at prerequisite boundaries (Logger→Smith, Miner→Smith, Searcher→Opener→Finder). Hand-off completion rises; failed-craft and wasted-turn rates fall.
- **P3 (cartel suppression).** With a private per-turn bonus λ and self-interested ordering:
  - PB-naive (packages without settlement) shows a rising *hoarding index* (share of held slots in packages with Δ < 0) and falling team reward as λ grows;
  - PB-CU stays near PB-team until a threshold λ* ≈ E[|Δ| | Δ < 0] / k̄ and degrades only beyond it.
  The location of λ* is a quantitative test of the proposition.
- **P4 (Δ validity).** Repeated twins from the same state agree on sign(Δ) at least about 70% of the time for prerequisite-boundary packages, and package types with larger mean Δ are the ones that persist through training.
- **P5 (not just credit).** MPT with a longer counterfactual horizon, or with C3-style counterfactual action credit, does not close the gap to PB-CU at high c.
- **P6 (compute).** Bid calls saved during held slots offset part of the cost of CU twins. The net overhead at matched training FLOPs is measured, not assumed.

**Validation sketch (to be finalised; nothing has been run)**
- **Environments.**
  - E1: MPT embodied crafting (Iron Pickaxe; dense staged rewards, natural prerequisites).
  - E2: MPT deep research. The reward is terminal, so a short-horizon twin is weak; this needs a longer H or a value proxy and is an open issue.
  - E3: a cheap synthetic text relay with dials (c, d), a private-observation split and the λ sweep, run with small (1–4B) models.
- **Arms.**
  - MPT;
  - MPT + single-agent commitment windows (option-style, after Chang et al. 2020);
  - PB-naive; PB-team; **PB-CU**; PB-CU-contestable;
  - MPT + longer CF horizon; MPT + C3-style action credit;
  - a central LLM orchestrator, as a reference only.
- **Metrics.**
  - team reward / accuracy and matched-FLOP learning curves;
  - hand-off completion rate, wasted-turn rate, top-level tie rate;
  - package statistics (length, members, endorsement rate);
  - Δ distribution and its sign consistency across repeated twins;
  - hoarding index and alignment gap (team reward under λ > 0 relative to λ = 0);
  - robustness to agent dropout (MPT Fig. 10 protocol).
- **Undecided.**
  - K and H;
  - whether endorsements happen in the same turn (two-phase bidding) or the next turn;
  - the rule for w_m;
  - how to build Branch A for proposals that never formed (forced-package exploration budget);
  - SFT cold-start demonstrations of the package syntax;
  - how to treat terminal-reward tasks.

**Results that would make me revise the judgement:** see failure conditions F1–F7 in IDEAS.json. In short, the idea is in trouble if any of the following happens:
- single-agent commitment windows or longer-horizon credit match PB-CU;
- sign(Δ) is not reproducible;
- packages are rare or rubber-stamped;
- PB-CU does not reduce hoarding under λ;
- twin cost erases the gains at matched FLOPs.

---

## 6. Previous work

Library papers are written as 《numeric paper_id》 Title.

| Work | Read depth | Overlap | Difference |
|---|---|---|---|
| MPT: *Learning Self-Orchestration in Decentralized Agent Swarms* (arXiv 2610.22322; not in library) | full local text; §2 also via fetch | the base mechanism: sealed single-turn bids as revenue shares, bucket brigade, counterfactual BT bid training | single-turn bids only; no packages, no coalition pricing, no mixed-motive analysis |
| 《202368》 *Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions* (2606.02859) | fetch: abstract, §1–2.4, App. C.4–C.5 | auctions for the right to act, payments to the predecessor; identifies cartels as the unit of selection | fixed bids, frozen weights, no bundles; does not price coalitions, it only analyses their survival |
| *Decentralized Reinforcement Learning: Global Decision-Making via Local Economic Transactions* (Chang et al., ICML 2020, 2007.02382; not in library) | fetch: abstract, §4–5.4 | Vickrey auctions per state; primitives can be **options**, i.e. single-agent temporal bundles; dominant-strategy alignment | no cross-agent packages, no co-signed schedules, no counterfactual synergy settlement, not LLMs |
| 《213884》 *Learning to Negotiate via Voluntary Commitment* (AISTATS 2025, 2503.03866) | fetch: abstract; library record | agents voluntarily commit to proposed joint future plans; plans bind only with all relevant agents' agreement; incentive-compatible learning | no auction/turn market and no competition between packages and singleton bids; no bucket-brigade credit; no externality accounting for non-members; small MARL games, not LLM post-training |
| 《457027》 *Mediated Multi-Agent Reinforcement Learning* (AAMAS 2023, 2306.08419) | fetch: abstract; library record | counterfactual returns of joining vs leaving a cooperating group; voluntary delegation | a central mediator acts for delegators (our platform never acts); no market, no packages |
| 《457073》 *Get It in Writing: Formal Contracts Mitigate Social Dilemmas in Multi-Agent RL* (2208.10469) | fetch: abstract; library record | voluntary binding reward transfers align incentives; single proposer | contracts condition transfers on observed outcomes; no turn allocation, no package bids, no counterfactual twin |
| 《189137》 *Shapley-Coop: Credit Assignment for Emergent Cooperation in Self-Interested LLM Agents* (2506.07388) | fetch: abstract + intro | LLM agents negotiate prices for temporary collaborations from marginal contributions | prompt-level workflow with LLM-estimated Shapley values; no learned bidding, no measured counterfactual |
| *Markets, Not Planners: Decentralized Orchestration of LLM Agents with Private Information* (AgentLance, 2608.23867, Aug 2026) | fetch: chars 0–18000 (§1–3.4) | a market with private information; VCG-style second-score payments; complex tasks via subcontracting | task-level procurement with reported costs; a manager decomposes the task; prompt notes, no weight training; no turn-level packages or synergy test |
| *COSAC: Counterfactual Credit Assignment in Sequential Cooperative Teams* (2604.17693; NeurIPS 2026) | fetch: chars 0–18000 | counterfactual credit for sequential LLM teams, with interaction features | fixed agent order; credit estimator only, no allocation language |
| *Scaling Small Agents Through Strategy Auctions* (SALE, ICML 2026, OpenReview elXuA5wTWV) | abstract (OpenReview record) | agents bid with whole strategic plans | one agent per task, cost–value scoring, no training, no cross-agent bundles |
| *CASI: Credit Assignment via Set Intervention for Agentic Retrieval* (2610.20293, Oct 2026; found in the final search) | abstract (saved arXiv search record) | snapshot-grounded counterfactual set interventions measure the coalition-dependent (non-additive) value of jointly generated actions | within-set Shapley credit for one policy's retrieval actions; no multi-agent market, no packages competing with singletons, no outsider settlement |
| *Collusion Is a Game: LLM Agent Cartels on Day One, Without Being Asked* (2612.16607, Dec 2026) and *Is Anyone Enforcing the Cartel?* (2610.28787) | abstract / title (saved arXiv search record) | LLM agents form cartels spontaneously; text monitors fail; behavioural checks work | audits and diagnosis only; they support our premise that coordination must be priced by conduct (ledger outcomes), not by speech |
| Tomlinson & Bull, *A corporate classifier system* (PPSN 1998; Corporate XCS 2000; Soft Computing 2002) | title/venue only (Crossref) | rules linked into corporations that act and are rewarded as units: the LCS analogue of bundles | evolutionary linkage of rules, not learned bids by LLM agents; no counterfactual settlement |
| Ausubel & Milgrom, *Package Bidding: Vickrey vs. Ascending Auctions* (2002) | title only (Crossref) | package bidding as the remedy for the exposure problem | human/firm bidders with given values; no learning or credit assignment |
| MACA (*Multi-level Advantage Credit Assignment*, AISTATS 2025); C3 (*Contextual Counterfactual Credit Assignment ... LLM Collaboration*, 2026) | abstracts (OpenReview) | counterfactual credit at coalition level (MACA); exact continuation counterfactuals (C3) | credit estimation only; no package bids, no settlement between members and outsiders |

**Closest inside the library:** 《213884》 Voluntary Commitment and 《457027》 Mediated MARL (counterfactual join/leave comparisons, voluntary joint plans), plus 《202368》 EoM (the market and its cartel analysis).
**Closest outside the library:** MPT (base mechanism, Oct 2026), Chang et al. 2020 (options as single-agent bundles in an auction society) and AgentLance (Aug 2026; market with private info, VCG-style payments, subcontracting).

The two sides point to different kinds of work:
- the library side gives the commitment/coalition-incentive literature;
- the outside side gives the auction-market literature, which is closer to the *allocation* half of the contribution.

None of the works combines both halves.

---

## 7. Novelty check

**Searches.** Three web search rounds, all logged in SEARCH_LOG.md:
- opening survey: 18 query groups;
- cross-check: about 40 query groups;
- final search: 30+ query groups on arXiv (HTML, newest first), Crossref, OpenReview and InsightPro.

OpenAlex and Semantic Scholar were rate-limited for the whole run (OpenAlex `retry-after` = 52685 s), so no citation-graph lookups were possible.

**Already-done test, component by component**
- Package / combinatorial bids as such: done in economics, robotics (CBBA bundles, SSI with bundles) and electricity markets. **Not new.**
- Single-agent temporally extended bids in an RL auction society: done (Chang et al. 2020, options). **Not new.**
- Voluntary binding commitments to joint plans with counterfactual individual-rationality comparisons: done in MARL (Voluntary Commitment, 2025; Mediated MARL, 2023). **Not new.**
- Coalition-level counterfactual credit: done (MACA 2025; difference rewards; COSAC). **Not new.**
- **Not found:**
  1. a package bidding language inside a *learned turn-allocation market* (MPT/EoM-type), where co-signed cross-agent schedules compete with singleton bids under a fixed platform rule and keep bucket-brigade credit semantics;
  2. a *hold-harmless counterfactual-unbundling settlement* defined on bucket-brigade credits, which makes the coalition's joint gain equal the measured synergy and leaves outsiders invariant;
  3. the empirical program: a complementarity dial, and a cartel threshold λ* under private incentives, in LLM post-training.

**Remaining contribution.** A new allocation capability for decentralised learned agent markets: expressing and pricing complementarity, which in turn turns coalitions from a risk (EoM C.5) into a sanctioned and tested coordination tool. It comes with a simple, provable accounting property and falsifiable predictions about *when* bundling helps and *when* it gets captured.

**Honest caveat.** Each component has precedent. The increment is the integration and the predictions, not a new estimator or theorem.

**Unresolved risks**
1. Duplication not ruled out: OpenAlex/S2 citation graphs could not be queried, and late-2026 workshop papers are not indexed by arXiv search.
2. LLM agents may not learn to propose useful packages without strong SFT demonstrations.
3. The twin's Δ may be too noisy, especially for terminal-reward tasks.
4. The twin cost may cancel the gains at matched FLOPs.
5. Endorsement bargaining may stall (members veto profitable packages over the split).

---

## 8. Honest self-assessment

- **If H holds,** decentralised agent markets gain a missing primitive: they can express complementarity and price coalitions. This matters beyond MPT for any EoM-, AgentLance- or SALE-style agent economy. It would also explain *when* learned self-orchestration needs more than single-turn prices.
- **Strongest grounds:**
  - the exposure problem is canonical and MPT's tasks are prerequisite chains;
  - EoM itself predicts cartel capture;
  - the settlement property follows from brigade conservation;
  - MPT already contains the restore-and-branch machinery.
- **Weakest link:** whether the gain from packages exceeds what better credit (C3/COSAC-style) or simple single-agent commitment windows achieve (F1/F2), and whether Δ estimates are reliable enough to price packages (F3).
- **Contribution level:** substantive and independent relative to MPT, but incremental at the component level. It is paper-worthy if P1 and P3 hold with clear effect sizes on E1/E3. If the gains only appear in the synthetic E3, it is a workshop-level contribution.
- **Research potential vs experimental completeness:** these are judged separately. No experiments exist yet; the potential judgement is conditional on F1–F3 not holding.

## 9. Why this is the Top1 among the candidates explored

| Candidate | Outcome |
|---|---|
| C1 (this idea) | chosen |
| C2 single-agent commitment windows | rejected as a contribution: covered by options in the cloned Vickrey society and by macro-action MARL; kept as a baseline |
| C3 contestable packages with a self-assessed hold price | kept as an ablation; weaker grounding |
| C4 LLM-negotiated Shapley pricing inside MPT | rejected: overlaps Shapley-Coop and depends on unreliable LLM marginal-contribution estimates |
| C5 task-level VCG procurement with subcontracting | rejected: overlaps AgentLance |

C1 is the only candidate that:
- acts on both halves of the stated goal (task performance via complementarity, and incentive alignment via coalition pricing);
- uses the bundling concept in a non-cosmetic way;
- survived the overlap checks with a clearly defined increment.
