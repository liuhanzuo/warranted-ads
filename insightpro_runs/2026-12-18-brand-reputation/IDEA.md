# Brand Ledgers for Agent Swarms: counterfactual-duel reputation that breaks the learning Matthew effect in market-based post-training

*InsightPro ideate run, 2026-12-18. Research question: marketing x Market-based Post-Training (MPT, arXiv 2610.22322), focused on brand equity and reputation: a public cross-episode reputation ledger, newcomer cold start, telling same-role agents apart in larger populations (3 -> 12 agents), and the Matthew effect.*

Labels used below: **[fact]** = stated in a source I read (the depth is given in Previous work); **[inference]** = my reasoning; **[hypothesis]** = a prediction still to be tested. There are no experimental results.

---

## 1. One-paragraph summary

In MPT, winning the sealed-bid auction for a turn gives an agent three things at once: the right to act, a share of the reward passed back along the bucket brigade, and its only source of training data, because action updates use only the turns the agent won and bid-preference pairs come only from contested turns it won **[fact, paper Eq. 2 and code]**. If we add the obvious marketing device, a public cross-episode "brand" ledger that the auction rewards, winning also buys future reputation. Reputation then shapes allocation, allocation shapes evidence, and evidence shapes skill. I call the resulting loop the **learning Matthew effect**: an agent that is not chosen produces no evidence and also stops learning, so early luck can harden into a lasting capability gap **[hypothesis]**. I propose a ledger that does not feed this loop. Its evidence comes from **counterfactual duels**: the paired replica branches MPT already runs, re-targeted so that a Thompson-sampled challenger acts in the real winner's place. It is used **pessimistically on the real trajectory**: allocation by bid x exp(lambda (mu - k sigma)), with settlement unchanged. It is used **optimistically in replicas**: free trials for agents whose reputation is uncertain, and each trial also gives the challenger training data through a paired advantage. The main falsifiable claim is an interaction. Reputation weighting without replica trials should make lock-in worse. Trials without weighting should fail to keep weak or over-confident newcomers off real turns. Together they should let same-role clones settle into distinct brand niches, let newcomers onboard quickly at low real cost, and keep backup agents competent, all at matched compute.

## 2. Problem

**Core InsightPro problem: `coop-marl-P0058`** (35 supporting papers). Cooperative agents struggle to set up and keep a complementary division of labour. Uniform feedback and shared updates suppress differentiation, members with similar initial experience converge (member m91874), and lazy agents get too little incentive (m95808).

Related entries:
- `multi-agent-coordination-P0146` (15 papers): in RL for multi-agent LLM collaboration, strong members mask the others and optimisation is imbalanced. Its supporting papers include 《255522》 *Unlocking the Power of Multi-Agent LLM for Reasoning: From Lazy Agents to Deliberation*.
- `cold-start-P0020` (8 papers): under exposure budgets, exploring new items costs immediate return, while exposure itself drives an item's growth.
- `learning-auctions-pricing-P0287` (1 paper): information acquisition and competitive allocation are carried out by the same allocation action.

**How the problem shows up in MPT [fact + inference].**
- MPT trains 3 agents in complementary roles (Searcher / Reader / Writer; Miner / Crafter / Fighter). Each role's verbs give it a protected niche.
- Scaling to 12 agents happens only at inference, by copying the trained agents. Exact bid ties are broken uniformly at random (`rank_bids` in `auction.py`).
- In the released code, the counterfactual driver always pairs the winner with the runner-up. The branch result is used only for the winner's bid loss: no agent gets action data from it, and it is not public evidence.
- MPT's own limitations section names joint training of larger populations as unexplored.

The research question asks for something more: a semi-decentralised, mixed-motive swarm with a public record of who delivers. That record would be used to tell clones apart, to protect the team from newcomers that bid 0.8 without the skill to match, and to give self-interested agents a lasting reason to serve the shared objective. Every ledger I found for auction economies is built from the winner's realised outcomes only, which is censored evidence, and makes allocation steeper:
- Holland/Baum classifier strength and the Hayek machine
- 《202368》 *Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions* (wealth, bankruptcy, novice rule)
- AgentLance (records of executed tasks)

With frozen agents (EoM, AgentLance) that only wastes information. In a market that *trains* its participants it also starves the excluded agents of data **[inference]**. Expected failure modes:
- (a) one clone per role takes almost all turns and the others stay untrained, so the redundancy behind MPT's dropout robustness is lost;
- (b) a better newcomer, such as an upgraded model, cannot break in;
- (c) a newcomer that over-bids takes real turns until the ledger catches up.

**Is it already solved?**
- Dominance and lazy-agent collapse are recognised in fixed-turn multi-agent LLM RL. Dr. MAMR addresses them with causal-influence rewards, not with participation allocation.
- A November 2026 non-peer-reviewed Zenodo preprint ("Absorbing Exclusion") argues that reputation-ranked allocation makes newcomer exclusion an absorbing fixed point in generic markets.
- I found no work that measures or fixes this in a weight-training market where allocation decides training data. A search with no hits is not proof (see Section 9).

## 3. Mechanism

**Kept from MPT:**
- N agents with separate parameters (LoRA per agent on a shared base is enough). There may be several agents per role, and newcomers can be inserted mid-training.
- Sealed bids on {0, .2, .4, .6, .8}, where 0 means pass; participation rent; all-pass reopen at 0.2.
- Revenue-share settlement v_t = r_t + b_{t+1} v_{t+1}, with credit (1 - b_t) v_t to the actor of turn t.
- REINFORCE action updates on won turns; Bradley-Terry (BT) bid updates from replica branches; a 4 act : 1 bid schedule.

The platform only publishes rules and keeps the ledger. It never makes task decisions.

### 3.1 Brand ledger from counterfactual duels
The platform publishes coarse context cells c(s), for example crafting-milestone stage x "are my verbs applicable", or research step bucket x page-open flag. The exact cells are still undecided. Each agent i has a Gaussian belief over a context-conditional BT strength:

  beta_i(c) = g_i + d_i(c),  g_i ~ N(mu_i^g, sigma_i^g2),  d_i(c) ~ N(mu_i^c, sigma_i^c2), with shrinkage of d towards 0.

g_i is the global brand and d_i(c) the niche. A **duel** works like this:
1. At branch point (s_t, c), restore the snapshot.
2. In replica A the real winner i acts; in replica B challenger j acts.
3. The swarm continues for the same short horizon in both replicas, with common random numbers.
4. Outcome y = sign(G_A - G_B) on *team* return. Ties are dropped, exactly as MPT drops equal-return pairs.

The update uses online moment matching (TrueSkill/Glicko style) for P(y = 1) = Phi((beta_i(c) - beta_j(c)) / s). Each variance is inflated by q per training iteration because agents keep learning, which is the reputation analogue of brand decay.

Newcomer priors:
- A fine-tuned descendant inherits its parent's mean with inflated variance (umbrella branding).
- An unrelated newcomer starts from the population prior.

### 3.2 Exploit on the real trajectory (pessimistic)
  winner(t) = argmax over {i : b_i > 0} of  b_i * exp( lambda * (mu_i(c) - k * sigma_i(c)) )

This uses TrueSkill's conservative estimate. Exact ties are broken at random, and the all-pass fallback is as in MPT. **Settlement is unchanged:** the pass-back share is still the winner's own bid. Reputation changes *who* acts, never *how credit is split*. This is the same separation DirMoE (《258741》 *DirMoE: Dirichlet-routed Mixture of Experts*) makes between expert selection and contribution weights. Setting lambda = 0 recovers MPT exactly.

### 3.3 Explore in replicas (optimistic free trials)
MPT's per-batch branch budget stays fixed. At each branch point:
- with probability 1 - phi, the challenger is the runner-up. This is MPT's pair, and it still feeds the winner's BT bid loss and the ledger;
- with probability phi, the challenger is a Thompson draw j* = argmax over E_t = {j != i : b_j > 0} of beta~_j(c), where beta~_j(c) ~ N(mu_j(c), sigma_j(c)^2). This is double-Thompson-style dueling.

Only agents that claimed to be useful (b_j > 0) are tried, so the private information carried by bids is respected. Replicas use the same observation format as real turns (blind trials).

### 3.4 Trials buy experience as well as evidence
- The challenger's branch-point action goes into its own action-training batch with the paired advantage A_j = (G_B - G_A) / 2. This is the return-contrast estimator of Counterfactual Rollout Replay (CRR), applied to a different *agent* rather than a different action. The real winner keeps its MPT credit.
- Bid prompts show each agent its own (mu, sigma) and its rank among same-role agents in cell c. MPT's BT bid training can then learn brand-aware bidding: ceding cells to a stronger brand and entering niches.
- Agents may make claims on the public channel, but only duels move the ledger.

### 3.5 Mixed motives (career concerns)
Private bonuses never enter the ledger. An agent's future turn share, and with it its retained credit and training data, rises only if its actions raise *team* return compared with an alternative agent in the same state. This is a Holmström-style career-concerns channel aimed at the collective objective. It is not monetary like a Klein-Leffler price premium. **[inference]** One risk remains open: an agent could raise its standing by sabotaging rivals' replicas. See Section 8.

### 3.6 Dynamics sketch [inference, not a proof]
Let capability follow a saturating learning curve kappa(D_i) in the data D_i an agent receives.
- If every agent keeps a persistent per-iteration data floor, permanent capability gaps cannot form, because laggards keep climbing a concave curve.
- Ledger weighting without trials removes that floor wherever an incumbent bids 0.8 and has higher mu - k sigma: exclusion becomes absorbing.
- Replica trials restore a floor proportional to phi. They cost compute, not real return.
- If learning is context-dependent, amplification per cell (rather than globally) should drive clones to split cells, giving brand niches or positioning. The losers in each cell still get trial data, so they remain trained backups.

## 4. Borrowed insights and how they shaped the design

| InsightPro entry (domain) | What it says | What I took |
|---|---|---|
| `benchmark-validity-I0034` (benchmark validity, 32 papers; incl. 《224593》 *Better than Average: Paired Evaluation of NLP systems*) | Paired instance-level wins aggregated by BT/Elo carry more relative information than averages. **Fails when strengths vary across subsets.** | Paired replica duels as evidence; context-conditional d_i(c) because specialisation is exactly our regime |
| `partial-feedback-bandits-I0073` (48 papers; first seen in 《41484》 *Advancements in Dueling Bandits*) | Choose comparisons actively (RUCB, double Thompson sampling) | Thompson-sampled challengers |
| `cold-start-I0032` (incl. 《138005》 *Reinforcement Learning to Optimize Lifetime Value in Cold-Start Recommendation*); `learning-auctions-pricing-P0110` | Exposure decisions must count lifecycle value; discounts buy reputation | Trials as an investment in a newcomer's growth, paid in replica compute rather than real return |
| `sparse-mixture-of-experts-I0094` (incl. 《191826》 *Dense Backpropagation Improves Training for Sparse Mixture-of-Experts*; 《70000》 *Exploration-Driven Reinforcement Learning for Expert Routing Improvement in Mixture-of-Experts Language Models*) | Routers improve with signals for inactive experts and with perturbed-route rewards | Trial branches as the "supplementary gradient" for agents the auction did not select |
| `cooperation-norms-I0112` (《98545》 *CoopEval: Benchmarking Cooperation-Sustaining Mechanisms and LLM Agents in Social Dilemmas*; 《103118》 *Talk, Judge, Cooperate: Gossip-Driven Indirect Reciprocity in Self-Interested LLM Agents*; 《189137》 *Shapley-Coop: Credit Assignment for Emergent Cooperation in Self-Interested LLM Agents*) | Reputation sustains cooperation among self-interested LLM agents only with continued interaction, visibility and low turnover | Public, numeric, frequently updated ledger; lineage priors for turnover |
| `multi-agent-coordination-I0099` (《100983》 *MonoScale: Scaling Multi-Agent System with Monotonic Improvement*) | Test new agents actively, update routing conservatively, keep a fallback | Pessimistic real allocation; MonoScale warm-up as a baseline |
| `multi-agent-coordination-I0072` (《67590》 *CAIR : Counterfactual-based Agent Influence Ranker for Agentic AI Workflows*; 《418773》 *Understanding Individual Agent Importance in Multi-Agent System via Counterfactual Reasoning*) | Counterfactual removal or replacement ranks agents' influence (attribution only) | Counterfactual replacement as the evidence primitive for allocation *and* training |
| `coop-marl-I0066` (《81811》 *The Emergence of Individuality*) | Identity-conditioned intrinsic rewards drive specialisation | Contrast: here differentiation comes from market positioning on a public ledger |

Marketing and economics anchors (outside the library, bibliographic level unless stated):
- Free samples and trials, umbrella branding, Erdem & Keane (1996, Marketing Science), Bayesian brand learning
- Pallais (2014, AER): an employer who hires an inexperienced worker creates public information that it cannot capture
- A ridesharing study (arXiv 2607.05627, abstract read): newcomers face pessimistic priors, faster review accumulation helps entrants most, and entrants cut introductory prices
- TrueSkill (MSR project page read): pessimistic leaderboards, informative matchmaking

## 5. Predictions [hypotheses]

- **P1 (problem exists).** Jointly training MPT with clones (3 roles x 3) produces lock-in. Turn share concentrates within a role (Gini rises over training), clone capability gaps open up in solo-role probes, and across seeds those gaps are predicted by *early random* turn share.
- **P2 (reputation alone hurts).** A wealth ledger in the EoM/Hayek style, or our ledger with phi = 0, increases lock-in and lowers dropout robustness. Robustness may fall even below that of inference-time copies of a 3-agent swarm.
- **P3 (the combination works).** The full mechanism matches or beats MPT reward at matched FLOPs. It keeps backups competent, has the lowest newcomer onboarding regret (the dip in real return during insertion), and pushes a lemon newcomer (weak policy, always bids 0.8) off real turns within a few iterations.
- **P4 (targeting matters).** Thompson-sampled challengers beat uniform re-targeting at the same phi.
- **P5 (positioning).** Clones split context cells: mutual information I(identity; cell | role) > 0. Brand-aware bids move toward ceding cells where a stronger brand exists.

## 6. Validation sketch (to be refined; nothing run)

- **Testbeds.**
  - T0: a cheap synthetic chain-crafting simulator with small LoRA or tabular agents, used to map the phase diagram over (lambda, phi, k, N) across many seeds.
  - T1: MPT deep research, 3 roles x 3 clones = 9 LoRA agents on a shared base.
  - T2: MPT Iron Pickaxe with a newcomer inserted mid-training (a fresh SFT Miner, or a different or larger base), plus a lemon variant.
- **Arms, all at matched training FLOPs with the branch budget fixed:**
  - MPT (lambda = 0, phi = 0)
  - wealth ledger plus EoM novice rule
  - ledger only (lambda > 0, phi = 0)
  - trials only (lambda = 0, phi > 0)
  - full mechanism
  - full mechanism with uniform challengers
  - MoE-style balancing bias toward uniform turn shares
  - MonoScale-style warm-up for newcomers
- **Measures:**
  - held-out reward; within-role turn-share Gini; I(identity; cell | role)
  - solo-role capability probes with fixed partners
  - correlation between early luck and final capability gap
  - newcomer time-to-parity and onboarding regret; the lemon's share of real turns
  - reward under dropout p = 0.5 / 0.9, against inference-time copying
  - ledger calibration (predicted vs observed duel win rates); duel tie rate
- **Results that would change my judgment:**
  - no lock-in in P1, meaning the problem is absent;
  - duel tie rates so high that posteriors do not separate;
  - trial data not improving newcomers;
  - the ledger-only arm not being worse than MPT, which would falsify the interaction claim.
- **Resources (estimate, not checked):** T0 on CPUs or one GPU; T1/T2 roughly 2-4x MPT's reported 4-GPU setups, because of the extra agents.

## 7. Previous work

Library papers are cited as 《paper_id》 + full title.

- **MPT: *Learning Self-Orchestration in Decentralized Agent Swarms* (arXiv 2610.22322).** I read the full local copy, the arXiv HTML Sec. 1-2.3, and the code. It is the base mechanism. It has no ledger. Branches go only to the runner-up and feed only the winner's bid loss. Clones are added only at inference. It does not analyse onboarding or participation-driven data inequality.
- **《202368》 *Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions* (arXiv 2606.02859, NeurIPS 2026 per OpenReview).** I read Sec. 1-2.4 and Appendix A in HTML. Overlap: a persistent wealth ledger in an LLM auction economy, with rent, bankruptcy, injection, and a novice rule (bid = max competing bid + epsilon, so a newcomer wins one real auction and then has its bid frozen). Wealth-proportional bids were tried and found worse than the fixed novice rule. Difference: shared frozen backbone with evolving prompts, so there is no data starvation; winner-only (censored) evidence; the trial is spent on the real trajectory, once; no counterfactual duels, context-conditional reputation or clones. **Closest inside the library.**
- **AgentLance, *Markets, Not Planners: Decentralized Orchestration of LLM Agents with Private Information* (arXiv 2608.23867, 2026-08-24, working paper).** I read HTML Sec. 1-4.2. Overlap: bids plus public reputation records allocate tasks (S = p_hat - alpha b, with p_hat estimated by an LLM allocator from the records; VCG payment). Difference: frozen API agents, a central allocator, winner-only records, 25 warm-up tasks, no training, trials or clones. **Closest outside the library on the allocation side.**
- **《100983》 *MonoScale: Scaling Multi-Agent System with Monotonic Improvement* (arXiv 2601.23219; ICML 2026 per InsightPro record).** Abstract and library card. Covers newcomer warm-up with conservative routing as a contextual bandit, with a central router and frozen agents. Becomes a baseline.
- ***Decentralized LLM Workflows via Sequential Auctions* (arXiv 2610.22201).** Abstract and HTML Sec. 1. Bucket-brigade LLM auctions with learned bidding; analyses clones (perfect competition drives profit to zero) and monopsony. "Reputation" does not appear in the HTML text I searched. No ledger or onboarding.
- ***Counterfactual Rollout Replay: Forkable Environments as Free Process Rewards for Software Engineering Agents* (arXiv 2609.33875, NeurIPS 2026 per arXiv comment).** Abstract. Uses fork return contrasts as advantages for a single agent and alternative actions. I reuse the estimator and credit it.
- **TrueSkill (Herbrich, Minka, Graepel; MSR project page read; NeurIPS PDF unreadable here).** Covers Gaussian skills, a mu - 3 sigma leaderboard, and informative matchmaking. This is the pessimism/optimism split I borrow. It does not allocate acting rights or training data.
- **《255522》 *Unlocking the Power of Multi-Agent LLM for Reasoning: From Lazy Agents to Deliberation* (arXiv 2511.02303).** Abstract and library card. Shows dominance collapse in two-agent LLM RL and fixes it with causal influence. Fixed turn-taking, no market.
- **《224593》 *Better than Average: Paired Evaluation of NLP systems* (arXiv 2110.10746).** Abstract and library card. Paired comparison with BT. Its stated failure condition motivates d_i(c).
- **《102543》 *Scaling Small Agents Through Strategy Auctions* (arXiv 2602.02751).** Abstract. Freelancer-style strategy auctions with a shared memory of past outcomes. Frozen models and a strategy memory rather than identity reputation.
- ***When Should Agent Trust Be Conditional? Characterizing and Attacking Skill-Conditional Reputation in Agent Swarms* (arXiv 2606.14200).** Abstract. Skill-conditional trust and a cross-skill borrowing (laundering) attack, which is a risk for my g/d shrinkage.
- ***Absorbing Exclusion* (Zenodo 10.5281/zenodo.23967316, 2026-11-05; description only, files restricted).** States the diagnostic principle for non-learning participants and proposes randomness on the real allocation. **Closest statement of the diagnosis.**
- Also relevant (abstract level):
  - Ev-Trust (2512.16167): trust embedded in revenue for LLM service economies
  - CREDO (2609.24174): replay-budget allocation
  - *Cooperative agents specialize more but explore less* (2612.07273)
  - *Predicting the scale limits of social mechanisms in agent societies* (2608.22884)
  - *When Does Pairing Seeds Reduce Variance?* (2512.24145)
  - *Clone-Robust Weights in Metric Spaces* (2502.03576)
  - Chang et al. 2020, *Decentralized Reinforcement Learning: Global Decision-Making via Local Economic Transactions* (2007.02382; the clone-based auction "societal decision-making" framework)
  - 《418773》 *Understanding Individual Agent Importance in Multi-Agent System via Counterfactual Reasoning* (2412.15619)

## 8. Novelty judgment and honest self-assessment

**Not claimed, because it already exists:**
- persistent reputation or wealth in auction economies (Holland, Baum, EoM)
- bid-plus-reputation allocation (AgentLance, sponsored-search quality scores, Ev-Trust)
- conservative ranking with informative matchmaking (TrueSkill)
- counterfactual replacement to rank agents (CAIR, EMAI)
- fork return contrasts as advantages, and replay-budget allocation (CRR, CREDO)
- forced newcomer trials (EoM novice rule, MonoScale warm-up)
- the principle of absorbing exclusion (Zenodo preprint; greedy-bandit failure)
- identity-reward differentiation (EOI)

**Remaining contribution:**
1. A diagnosis and measurement of the *learning* Matthew effect specific to markets that train their participants (allocation = credit = data = evidence), with the falsifiable lambda x phi interaction.
2. Re-targeting MPT's existing replica budget so that one mechanism yields uncensored, team-aligned, context-conditional public reputations *and* trial experience for under-observed agents. Exploration moves off-trajectory and exploitation stays pessimistic, at matched FLOPs.
3. Predictions MPT did not test: joint training with more than 3 agents and clones (brand niches, competent backups, dropout robustness vs copying), and low-regret onboarding of newcomers and impostors.

The individual parts (BT ratings, dueling Thompson sampling, fork advantages, conservative ranking) are all known. The contribution rests on the diagnosis, the interaction and the population results, not on any single new estimator.

**Verdict: conditional.**
- Strongest grounds:
  - the code-level fact that MPT trains only winners and branches only against the runner-up;
  - EoM's own report that wealth-proportional allocation was unstable;
  - economics evidence that newcomers' track records are an under-produced public good (Pallais; the ridesharing study);
  - TrueSkill's split between pessimistic ranking and optimistic matchmaking.
- Weakest link: whether lock-in is large in practice, and whether short replica duels are informative.
- If P1 fails, meaning MPT's learned bids already prevent lock-in, the idea shrinks to an onboarding heuristic and would not carry a main-track paper.
- Research potential and experimental completeness are judged separately: the experiments are only sketched.

**Main risks:**
- Duel noise and ties under sparse milestone rewards.
- Redundancy with learned bids: in the cooperative 3-role case, lambda > 0 may add nothing.
- Bias in truncated-branch advantages.
- Agents detecting replicas and sabotaging rivals' branches; clone collusion.
- Reputation laundering through g/d shrinkage.
- Compute cost of jointly training 9-12 agents.

## 9. Why this was chosen as Top1

Candidates actually explored in this run:
- **C1 (chosen): counterfactual-duel brand ledger with exploit-real / explore-replica.** It addresses the core problem (`coop-marl-P0058`) at its root in MPT, where participation is data. It turns MPT's own replica machinery into the missing evidence channel, and it makes a sharp, falsifiable interaction prediction.
- **C2: quality-scored equity auction** (allocate by bid x reputation, like sponsored-search quality scores). Already done by AgentLance and sponsored search. Its premise (adverse selection by over-bidding lemons) is weak once bids are trained cooperatively by BT. Kept as the allocation sub-rule inside C1.
- **C3: transplant EoM's wealth ledger, bankruptcy and novice rule into MPT.** Mostly a transplant of EoM. Its censored, real-trajectory trials should make lock-in worse under weight training. Kept as the main baseline that C1 must beat.
- **C4: EOI-style identity rewards to differentiate clones.** Exists already, ignores newcomers and reputation, and is not a marketing or brand mechanism.
- **C5: warranty or bond bids** (agents post bonds that are refunded on success). Closer to contract design than to brand equity, and it adds a new currency to the ledger. Out of scope for the requested focus.

C1 had the best mix of problem importance, mechanism specificity, fit to the brand and reputation focus, and a remaining increment after the closest-work comparison.

## 10. What this run could not check

- **OpenAlex was unavailable for the whole run.** The shared-IP daily budget was exhausted (HTTP 429, "resets at 19:30 UTC"), and no API key was registered.
- **Semantic Scholar:** search returned 429; only citation lists for 5 papers succeeded.
- **arXiv API:** several queries failed (429) and were redone through arXiv's HTML search.
- **Read only partially:**
  - the Zenodo preprint's full text (restricted);
  - the TrueSkill NeurIPS PDF (no pdftotext);
  - Pallais 2014, DeMarzo-Kremer-Skrzypacz 2005 and Erdem-Keane 1996 (Crossref metadata only).
- **Coverage gap:** an overlapping recent paper indexed only by OpenAlex or Semantic Scholar cannot be ruled out.
