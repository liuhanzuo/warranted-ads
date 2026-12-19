# Karma-Paced Contestable Markets: endogenous market segmentation for identical generalist LLM agents in market-based post-training

*InsightPro single-agent ideation run, 2026-12-18. Top1 idea. Nothing here has been run. Every result mentioned comes from the cited literature. Predictions are marked as predictions.*

## 0. One-paragraph summary

Market-based post-training (MPT; Xu et al., arXiv 2610.22322) trains three separately parameterized LLM agents. Each turn they place sealed bids; the highest bidder acts; the winning bid is also the share of downstream value passed back to the previous actor (a bucket brigade); and bids are trained with counterfactual branches and a Bradley–Terry loss. MPT gets its gains with **hand-partitioned roles**: Logger, Miner and Smith may only use fixed verbs. We ask what happens when all agents start as the **same generalist**, and how to make a division of labor *emerge* through the auction, the way firms find market niches to avoid head-on competition. We argue that MPT has three structural features that make emergent division of labor fragile:

1. **Winner-trains coupling.** The auction decides which agent receives training data.
2. **No individual capacity constraint.** There is one body and one actor per turn, so absolute advantage decides every turn.
3. **A niche paradox.** Bids are trained only on contested turns, so bid learning starves once niches form.

We propose a **Karma-Paced Contestable Market (KPCM)**. In KPCM the lightweight platform (rules and ledger only):

- (i) clears the auction on *paced* bids b_i/λ_i;
- (ii) charges the winner, in a conserved and redistributed artificial currency ("karma"), only the critical price needed to beat its rivals, so uncontested niche wins are free;
- (iii) updates each agent's posted price level λ_i from its karma spending minus its karma income;
- (iv) runs stratified counterfactual "entry probes" at uncontested turns;
- (v) posts a market report on the public channel.

Pacing scales an agent's priority uniformly across states. Allocation therefore follows **comparative advantage**, the bang-per-buck rule of Fisher markets and first-price pacing equilibria, rather than absolute advantage. A uniformly stronger agent cedes red-ocean segments where its edge is thin and keeps its true niches untaxed. The probes keep niches contestable and keep bid learning supplied. We also give a measurement protocol that separates monopoly, mere load balancing, cosmetic segmentation and functional division of labor, and separates *earned* from *imposed* specialization.

## 1. Problem and why it matters

**Core InsightPro problem: `coop-marl-P0058`** (35 supporting papers): "Cooperative agents struggle to establish and maintain a complementary division of labor: shared feedback and uniform updates suppress behavioral differentiation, fully independent learning hinders experience reuse, and nested reward structures make the marginal benefits of specialization difficult to assess."

Secondary problems:
- `multi-agent-coordination-P0101` (49 papers): LLM multi-agent systems depend on predefined members, roles and connection structures.
- `multi-agent-coordination-P0130`: shared models with coarse role prompts cannot develop specialized capabilities.
- `sparse-mixture-of-experts-P0124` (cross-domain caution): balanced usage does not guarantee non-redundant specialization.

**Why it matters for MPT.** MPT's segmentation of the task is designed by hand, not learned. Fig. 6 of the paper shows that participation patterns evolve during RL, but always inside the role partition. Two things would make market-based post-training a general recipe for "self-organizing" swarms: removing hand roles, and showing that the market itself discovers a useful division of labor. Without that, the swarm either needs a designer or risks collapsing onto one agent. A swarm that collapses onto one agent behaves like monolithic RL, which MPT beats by a wide margin (41.5 vs 20.3 on Iron Pickaxe held-out). It also loses the redundancy that MPT shows helps under dropout and at larger inference-time populations.

**The obstacle is not the one P0058's library techniques address.** ROMA, LDSA, CDS, EOI and HPS fight homogenization caused by *shared parameters*. MPT agents already have separate parameters. In an auction swarm the obstacle is different:

- **(O1) Winner-trains coupling.** Only the acting agent gets a gradient for a turn (MPT Eq. 2, the set W_i). With identical initialization, early random advantages are amplified. An agent that is slightly better at a state type bids higher there, because the counterfactual BT update prefers its higher bid when its branch scores better. It then wins more of those states and trains more on them. LLM skills transfer across sub-tasks (reading the inventory, following formats, planning), so the leader can become better everywhere and starve the others. The result is monopoly, a "lazy agent" collapse.
- **(O2) No individual capacity constraint.** In social insects or parallel robots, each worker does one task at a time, so comparative advantage bites. In MPT, one actor per turn controls a single body, and the winner can take every turn. With no scarcity, Ricardo's logic never applies and absolute advantage decides everything.
- **(O3) Niche paradox.** Once niches form, turns become uncontested. MPT builds bid-training pairs only on *contested* turns (runner-up bid nonzero), and the code by default keeps just the earliest `cf_max_pairs = 4` contested turns per iteration. Bid learning in niches therefore freezes, is biased toward early-episode states, and inefficient lock-in becomes invisible. Under self-interested bidding, an uncontested incumbent is a monopsonist that shades its bid. Because MPT passes the winning bid share upstream, that shading cuts the credit that upstream agents receive (the monopsony failure shown for sequential auction markets by Gemp et al., arXiv 2610.22201).

**Web check (December 2026): still open in this setting.**
- Evidence that the failure mode exists in LLM multi-agent RL:
  - arXiv 2608.01425 (Aug 2026): behavioral audits show one agent running the entire task while its partner idles.
  - arXiv 2511.02303: theory and evidence for "lazy agent" dominance.
  - MPT's own Fig. 6: about 80% of turns at decision step 120 go to the Logger before RL, even with verb restrictions.
- Counter-evidence: Economy of Minds (arXiv 2606.02859 v2, App. G) finds that a full-tool generalist does *not* monopolize among pre-existing specialists under prompt evolution, because its prompt becomes diluted.
- DISCO (arXiv 2609.36770) shows specialization emerging from identical agents. However, every DISCO agent trains on all the data, so there is no winner-trains starvation.
- Whether weight-trained identical generalists in an MPT market monopolize or specialize is therefore open. That question is our first falsifiable prediction.

## 2. Mechanism: Karma-Paced Contestable Market (KPCM)

**What stays as in MPT:**
- N agents with separate weights;
- bid grid {0, 0.2, 0.4, 0.6, 0.8}, where 0 means pass;
- participation rent 0.05;
- revenue-share settlement v_t = r_t + b_{t+1} v_{t+1}, credit_t = (1 − b_t) v_t − rent, where **b_t is the winner's raw bid**;
- per-agent REINFORCE with a mean baseline;
- 4:1 alternation of action and bid updates;
- Bradley–Terry bid loss.

All agents start from one SFT checkpoint trained on the pooled demonstrations (MPT's monolithic SFT recipe) and share one prompt that allows any verb or tool. Each agent's prompt carries only its own identity.

**Platform rules.** The platform only applies published rules and keeps the ledger; it makes no task decisions.

**R1 – Paced clearing.** Each agent i has a posted price level λ_i, initialized to 1.
- Priority: q_i = b_i / λ_i (a pass counts as −∞). The winner is w_t = argmax_i q_i.
- Guardrail: λ_i is clipped to [R^{-1/2}, R^{1/2}], for example R = 2. Pacing can therefore only reorder bids whose ratio is at most R. A clear competence gap, such as 0.8 against 0.2, is never overridden.
- Credit settlement uses raw bids. MPT's validated credit-assignment semantics are unchanged; only *who acts* changes.

**R2 – Contest-weighted karma ledger.**
- The winner pays c_t = λ_w · max_{j≠w} q_j karma. This is the critical paced bid, the smallest bid with which it would still have won. It is 0 if every rival passed.
- The payment is redistributed equally to the other N − 1 agents, so karma is conserved.
- Consequences: uncontested ("blue ocean") wins cost nothing, head-to-head ("red ocean") wins are expensive, and yielding earns karma.

**R3 – Platform-side adaptive karma pacing.** After each training iteration:

  log λ_i ← clip( log λ_i + η · (E_i − I_i) / (mean_j E_j + ε) ),

where E_i is the karma agent i spent and I_i the karma it received. This is the update borrowed from karma auctions (`learning-auctions-pricing-I0359`), applied by the platform as a posted rule, in the way an ad platform's budget-management system paces bids for its advertisers (`learning-auctions-pricing-I0247`).

*Allocation property.* For fixed prices, agent i wins state s exactly when b_i(s)/b_j(s) > λ_i/λ_j for every rival j. This is a threshold on bid *ratios*: the bang-per-buck rule of Fisher markets and first-price pacing equilibria. Its consequences:
- A uniformly stronger agent keeps the segments where its relative edge is largest and cedes the segments where it is only marginally better.
- A perfectly segmented, uncontested market is a fixed point and is never taxed.
- Count-based balancing does the opposite. Auxiliary load-balancing losses, bias balancing, utilization prices and DeSieno's "conscience" all tax niche wins as well and push toward equal counts. The MoE literature finds that this suppresses functional specialization (`sparse-mixture-of-experts-P0124`; arXiv 2605.08292; 2505.22323).

**R4 – Stratified contestability probes.** These follow Baumol's idea of contestable markets.
- A fraction ρ of turns is forked. The turns are sampled uniformly over decision-step strata, not earliest-first as in MPT's code.
- At contested turns, the alternative actor is the runner-up, as in MPT.
- At uncontested turns, the alternative actor is an **entrant**: a random agent that passed.
- Both branches run H turns under the current policies (the code default is 4) and are scored by branch reward.

The probes produce:
- (a) BT pairs at uncontested turns. The entrant gets "enter vs. pass" pairs; the incumbent gets pairs over its bid level. Bid learning therefore does not starve as specialization grows.
- (b) Optional "trial experience": the entrant's branch tokens join its action batch with weight ω, so that a data monopoly alone cannot keep an incumbent in place.
- (c) The lock-in statistic L (Section 3).

**R5 – Public market report.** Each iteration the platform posts on the channel:
- λ_i and karma balances;
- win shares by decision-step decile (segments that need no labels);
- the contested-turn rate.

The report goes into the bid prompts, so agents can see where their rivals are strong (positioning). Optional one-line cheap-talk "positioning notes" from agents are an ablation, not part of the core.

**Mixed motives.**
- Each agent's actions are trained on its *own* settled credit; this is the local incentive.
- Each agent's private information, its own competence, enters only through its bid.
- Under KPCM, contesting a segment carries an individual opportunity cost: a higher λ also weakens the agent in its own niche. This aligns self-interested participation with a proportional-fair collective allocation.
- Two bid-training variants are compared: MPT's cooperative labels (team branch return) and self-interested labels (the agent's own branch credit). Their gap is the **alignment gap**.

**Marketing reading of the design.**

| Marketing concept | KPCM counterpart |
|---|---|
| Segmentation | Clusters of states revealed by who bids and what price clears (no labels needed) |
| Targeting under a budget | Karma scarcity makes each agent spend where its bang-per-buck is highest |
| Positioning / differentiation | Red-ocean wins are taxed, blue-ocean wins are free; the posted report is the market map |
| Customer acquisition cost | The bid share passed upstream |
| Antitrust | Probes keep segments contestable and expose collusive market division, which LLM agents have been shown to do spontaneously (arXiv 2410.00031) |

**Where each borrowed insight entered (all returned by the InsightPro API in this run):**
- `learning-auctions-pricing-I0247` (first-price pacing equilibria: unique, Eisenberg–Gale characterized; 《96538》 Statistical Inference and A/B Testing for First-Price Pacing Equilibria): use pacing multipliers as posted prices, and expect the bang-per-buck allocation.
- `learning-auctions-pricing-I0359` (《456204》 To Spend or to Gain: Online Learning in Repeated Karma Auctions): conserved, redistributed currency, with the multiplier updated by expenditure minus income (R2, R3).
- `learning-auctions-pricing-I0302` (《302317》 Implementing Fairness Constraints in Markets Using Taxes and Subsidies): λ is a published tax/subsidy rule, not an allocation decision, which keeps the platform decision-free.
- `coop-marl-I0167` (《457464》 Diversity Through Exclusion (DTE): Niche Identification for Reinforcement Learning through Value-Decomposition): making occupied opportunities unattractive to others creates niches. MPT already has *hard* exclusion (winner-trains), which can produce monopoly instead, so KPCM prices occupation *softly and only when it is contested*.
- `coop-marl-I0066`: specialization helps only when the task needs differentiation. This motivated the random-allocation control and the decomposability failure condition.
- `multi-agent-coordination-I0159` (《241525》 From Individual Excellence to Collective Sustainability: Seeking Strategic Equilibrium in Proactive Multi-Agent Teams): opportunity costs stop expert overload in centralized allocation. KPCM is a decentralized, price-based counterpart.

## 3. Measuring division of labor and detecting monopoly

Segments Z are defined in three ways: decision-step deciles (needs no labels); embedding clusters of the state text; and, for analysis only, task stages (the crafting tech-tree stage, or the deep-research tool phase).

- **Participation specialization** Sp = NMI(acting agent W; Z). **Utilization** U = H(W)/log N. Herfindahl index HHI = Σ share_i², with a monopoly flag when the maximum share exceeds 0.8. The Sp/U pair follows DISCO (arXiv 2609.36770) and Gorelick et al.'s normalized-mutual-entropy index of division of labor (2004).
  - High Sp, high U: division of labor.
  - Low Sp, low U: monopoly.
  - Low Sp, high U: undifferentiated rotation, i.e. load balancing only.
- **Functional specialization.** The cross-assignment matrix M[i, s] is the return-to-go when agent i is forced to act on segment-s states while the others follow their policies; it is estimated with the existing branch machinery. The **Ricardian gain** is

  G_R = Σ_s w_s max_i M[i, s] − max_i Σ_s w_s M[i, s],

  the value of the best per-segment assignment minus the value of the best single agent doing everything. High Sp with G_R ≈ 0 means cosmetic segmentation, the MoE "balanced but redundant" failure.
- **Contestability / lock-in.** L = P(entrant branch > incumbent branch) over probes. A persistently high L means inefficient lock-in or collusive division.
- **Market health:** contested-turn rate; BT pairs per decision-step stratum; dispersion of λ; upstream credit share at uncontested turns, which watches for monopsony shading.
- **Deregulation test:** at evaluation, set λ := 1 and switch probes off, then measure the allocation shift (Jensen–Shannon divergence) and the change in return. Earned specialization should survive; imposed specialization should snap back.

## 4. Predictions (all to be tested)

- **P1 (diagnosis).** Unpaced generalist MPT drifts toward a high HHI in most seeds. *Which* agent dominates depends on the seed, i.e. lock-in by early noise. The contested-turn rate and BT-pair counts in late strata fall over training. Final return is below hand-role MPT and closer to monolithic RL.
- **P2.** KPCM reaches high Sp, high U and G_R > 0, with return at least that of hand-role MPT. Count-based balancing reaches high U but lower Sp, lower G_R and lower return.
- **P3.** Capacity-matched random allocation of turns to generalists performs worse than KPCM. Specialization, not just the use of more parameters, drives the gain, as DISCO found in vision.
- **P4.** Without probes, KPCM leaves a higher lock-in rate L and lower late-stratum bid learning than full KPCM.
- **P5.** Under deregulation, a KPCM-trained swarm keeps most of its allocation and does not lose return.
- **P6.** The alignment gap (cooperative minus self-interested bid labels) is smaller under KPCM than under unpaced MPT.

## 5. Validation sketch (undecided details marked)

- **Stage 0 (CPU-only).** A stylized simulator of winner-trains learning-by-doing:
  - S segments and N agents;
  - skill grows with practice in a segment plus a transfer τ from practice elsewhere, minus an interference term β for breadth;
  - bids are noisy, monotone functions of skill;
  - sweep τ, β, N and R under unpaced, count-balanced and KPCM clearing.

  Expected outcomes: a phase diagram (monopoly above a transfer threshold τ* without pacing); stable segmentation under KPCM; G_R > 0 only when β > 0; and checks of λ stability.
- **Stage 1 (pilot, GPU training job).**
  - Setting: MPT's deep-research environment (3 gemma-4-E2B agents, OpenResearcher), all agents from one pooled-SFT checkpoint.
  - Arms: hand-role MPT; generalist MPT; + count-based balancing; KPCM without probes; full KPCM; random allocation; an EOI/CDS-style diversity reward; monolithic RL.
  - Compute is FLOP-matched as in MPT, with probe rollouts counted.
- **Stage 2.** Iron Pickaxe crafting, where the tech-tree stage provides analysis labels.
- **Metrics:** those of Section 3, plus held-out return and dropout robustness.
- **What separates the explanations:**
  - random allocation vs KPCM: capacity vs specialization;
  - count-based vs KPCM: whether contest-weighting matters;
  - deregulation: earned vs imposed specialization;
  - probes on/off: contestability;
  - seed-dependence of the dominant agent under generalist MPT: lock-in by early noise.
- **Undecided:** segment labels for deep research; H, ρ, η, R and ω; number of seeds (at least 3); whether trial experience is on by default; compute (about one MPT-scale run per arm and seed).

## 6. Previous work and what remains new

| Work | Overlap | Difference |
|---|---|---|
| MPT, arXiv 2610.22322 (Oct 2026); read in full plus code | Turn auction, bucket-brigade credit, counterfactual BT bids; KPCM keeps all of these | Hand roles; clearing on absolute bids; bids trained only on contested turns; no anti-monopoly rule |
| 《202368》 Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions (arXiv 2606.02859; abstract and App. G read) | Auctions and payments; asks whether a generalist monopolizes and finds it does not | Prompt evolution with frozen weights, population selection, pre-existing specialists. Its "dilution" result is our competing hypothesis (P1) |
| Gemp et al., Decentralized LLM Workflows via Sequential Auctions, arXiv 2610.22201 (15 Oct 2026); intro and Sec. 2 read | Self-interested bidding for the right to act; monopsony starves upstream credit; levels of competition | Given heterogeneous agents; only bids are learned; no emergent specialization or pricing of contested occupation |
| MoB: Mixture of Bidders, arXiv 2512.10969 (Nov 2025); abstract and Sec. 2–3 read | Auction routing, only the winner trains, emergent specialization | Single-step MoE continual learning (Split-MNIST); no budgets, sequential credit or monopoly analysis |
| DISCO, arXiv 2609.36770 (Sep 2026); intro and Sec. 4 read | Identical agents specialize without a gate; Sp/U metrics (adopted) | All agents train on all data, so no winner-trains starvation; no auction |
| AgentLance, arXiv 2608.23867 (Aug 2026) | Labor market, VCG payments, routing by specialization | Pre-existing specializations; allocator chooses; no weight training |
| Conitzer et al. (arXiv 1811.07166); Gaitonde et al. (arXiv 2205.08674); karma pacing 《456204》 | Pacing multipliers, EG equilibrium, liquid-welfare bounds, karma redistribution | Fixed values; no co-learning or capability formation |
| Count/utilization-price MoE balancing (arXiv 2408.15664; Price Equilibrium Routing, Springer 2025; arXiv 2611.09252) | Prices or biases updated from expert load | Charge every win toward equal counts; KPCM charges only contested wins, so niches are untaxed (baseline) |
| 《457464》 DTE; 《171627》 Celebrating Diversity in Shared Multi-Agent Reinforcement Learning; 《81811》 The Emergence of Individuality; 《94482》 ROMA: Multi-Agent Reinforcement Learning with Emergent Roles | Niche or identity mechanisms for specialization | Intrinsic or exclusion signals in shared-parameter MARL, not market prices in an auction swarm |
| Response-threshold reinforcement (Theraulaz et al., Proc. R. Soc. B 1998); wasp-like agents (Cicirello & Smith 2004) | Specialization from identical individuals through reinforcement of task performance (title-level check only) | Workers have natural capacity limits; no single-body monopoly, no learned LLM policies |

**Novelty verdict.** The individual parts are known: pacing, karma, count-based balancing, auction routing with winner-only training, and the NMI/entropy specialization metrics. The search found no work that (1) diagnoses winner-trains lock-in together with the niche paradox in auction-based post-training, (2) uses *contest-weighted, redistributed karma pacing* to convert absolute-advantage allocation into comparative-advantage segmentation of co-learning agents, or (3) uses counterfactual entry probes at uncontested turns to keep markets contestable and bid learning alive, evaluated with a Ricardian-gain and deregulation protocol.

**Unchecked sources.** OpenAlex was unavailable for the whole run: the shared IP's daily quota was exhausted, with retry-after of about 14.5 hours. Semantic Scholar also returned 429, so citation-forward checks of MPT, EoM and DTE could not be run. Duplication risk from economics/OR journals and from very recent MPT follow-ups is not ruled out.

## 7. Honest self-assessment

- **If the core holds.** Auction-based post-training would learn its own division of labor instead of inheriting roles. Beyond the method, it would establish a transferable regularity: *when allocation decides training data, the clearing rule decides which capabilities form, and pricing only contested occupation turns absolute-advantage allocation into comparative-advantage segmentation.* The measurement protocol is reusable for any routed or market-based multi-agent system.
- **Strongest grounds:**
  - documented one-agent collapses in LLM multi-agent RL;
  - the bang-per-buck property of pacing equilibria;
  - karma pacing with conserved currency;
  - MoE evidence that count balancing suppresses specialization;
  - DISCO's evidence that specialization, not population size, drives gains.
- **Weakest link.** In a single-body, unit-concurrency task, specialists bring no *execution* benefit (the parallelizability bound of arXiv 2503.15703). Any gain must come from learning-side capacity, interference or exploration effects, which are unmeasured for 2–8B LLM agents. Second, pacing theory assumes fixed values, while co-learning makes them non-stationary.
- **Contribution size.** Relative to MPT, EoM, Gemp et al., MoB and DISCO, the increment is a specific mechanism plus a diagnosis, not a new paradigm. It supports a paper if P1 and at least P2/P3 hold. If P1 fails, what remains is a smaller diagnostic paper on spontaneous specialization in MPT. Research potential and experimental completeness are judged separately: the stylized study is cheap, while the LLM study needs several MPT-scale runs.

## 8. Failure conditions

- **F1:** generalist MPT already specializes (high Sp and U, G_R > 0) without pacing.
- **F2:** KPCM raises Sp and U, but G_R ≈ 0 and return falls.
- **F3:** count-based balancing matches KPCM.
- **F4:** capacity-matched random allocation matches KPCM.
- **F5:** deregulation snaps the allocation back to one agent and raises return.
- **F6:** λ dynamics oscillate or diverge under co-learning.
- **F7:** probe cost exceeds its benefit at matched FLOPs.
- **F8:** lock-in L stays high, or specialists stop exploring (as in arXiv 2612.07273).
- **F9:** the alignment gap is not reduced by KPCM.

## 9. Why this was chosen as Top1 among the candidates explored

- **A. Second-price revenue share.** Pass back the runner-up's bid, so that profit is proportional to differentiation. Rejected as a stand-alone idea: it does not stop an absolutely stronger agent from monopolizing, it changes the credit semantics MPT validated, and Gemp et al. already benchmark 1st-price, 2nd-price and credit-conserving Vickrey protocols for sequential auctions.
- **B. Difference-reward credit.** Credit the counterfactual surplus over the runner-up. Rejected: difference rewards and COMA are well known, and this weakens learning in contested states.
- **C. Count-based load balancing.** MoE bias or aux loss, or a conscience mechanism. Kept only as a baseline: the literature shows it suppresses specialization (P0124).
- **D. Public positioning statements plus identity or diversity rewards.** Rejected as the core: Theory of Scene (arXiv 2609.32939; abstract read) shows that homogeneous LLM agents fall into a 'symmetry trap' and escape it only through a designed, training-free reasoning schema over public roles and the scene, so roles are still given, not learned. EOI/CDS already exist.
- **E. KPCM (chosen).** It acts directly on all three obstacles (O1–O3). It reuses MPT's credit and branch machinery without changing credit semantics, has a clean economic reading (comparative advantage via pacing, contestability via probes), keeps the platform decision-free, and comes with falsifiable predictions and controls that can rule it out.
