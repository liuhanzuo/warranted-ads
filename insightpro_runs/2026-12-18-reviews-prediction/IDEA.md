# Bets, Not Branches: Settled Conditional Forecasts as Amortized Counterfactuals for Bid Learning in Market-Based Agent Post-Training

## 1. One-paragraph summary

Market-based post-training (MPT, arXiv 2610.22322) lets N separately parameterized LLM agents bid every turn for the right
to act; the winning bid is also the revenue share passed back along the chain of actors (bucket brigade). Bids are
trained from counterfactual branches: for each contested turn the environment is restored and the runner-up is made to
act, and the branch with the higher return labels a Bradley–Terry (BT) preference. This needs a resettable simulator
and a verifiable reward (MPT's own limitations D(1), D(2)), and it spends a fresh rollout on every label. We propose to
make every sealed bid carry a second field, a **conditional forecast** f of "the short-horizon branch value if I act
now", and to let the platform's ledger **settle** these forecasts with an inverse-propensity-weighted (IPW) strictly
proper score against whatever evidence exists: the factual outcome for the actor, a sparse counterfactual audit or an
exploration turn for the losers, and — when no verifiable reward exists — the ex-post verdict of a recused peer
reviewer ("word-of-mouth" settlement). Bid preferences are then labelled by comparing settled forecasts, and rollouts
are spent only where forecasts are uncertain. Forecast tokens are trained only by their own score and never influence
allocation or revenue, which makes honest forecasting the best response of a self-interested agent. If it works, the
rollout budget per contested turn drops from 1 to ρ, bid learning extends to irreversible and unverifiable tasks, and
the swarm gains an audited, calibrated "who should act here" signal.

## 2. Problem

**Core problem (main domain learning-auctions-pricing): `learning-auctions-pricing-P0127`** — "Bidders in repeated
auctions struggle to learn near-optimal bids from limited feedback because bids simultaneously determine winning
probabilities, payments, and feedback visibility ... feedback is observable only upon winning or under censoring, and
exploration conflicts with immediate returns" (24 supporting papers). MPT bid learning is an instance: an agent learns
what its action would have been worth only on the turns it wins. MPT buys the missing feedback with simulation.

**Secondary problem (cross-domain): `multi-agent-coordination-P0146`** — RL for LLM multi-agent collaboration cannot
distinguish member contributions; overall reward masks individual errors (15 supporting papers). In MPT the
participation decision (who acts) is exactly such a contribution question.

**Obstacle problems used to shape the mechanism:** `stackelberg-commitment-design-P0039` (when reports decide
selection, forecasters misreport; missing outcomes leave no basis for scoring) and `stackelberg-commitment-design-P0106`
(peer prediction without ground truth admits uninformative equilibria and depends on correlation structure).

**Why it matters, and what the obstacle is in MPT specifically.**
- *Cost and applicability.* In the MPT code, each bid iteration restores a snapshot on two spare environment slots
  for up to 4 contested turns per episode, resamples the winner's bid answer (up to 6 times in the script; 3 in the
  paper) and runs both branches for 4 more turns. It requires a snapshot/restore server; the paper itself lists
  irreversible environments and settings without reliable external rewards as open (Appendix D).
- *Label noise.* A label is the sign of the difference of two single-sample short-horizon returns; ties are discarded.
  Illustration (my own calculation, not from the paper): with Bernoulli branch values Q_w = 0.6 and Q_u = 0.4, 48% of
  branch pairs tie and are discarded, and only 69% of the remaining labels point the right way.
- *Coverage.* Uncontested turns (runner-up passes) never generate bid labels, so an agent that has learned to pass
  never receives evidence that it should wake up — MPT's own analysis shows participation is initially dominated by
  one agent (Logger ~80% at step 120 before RL).

Web check (step 4): action-level credit for LLM teams has advanced (COSAC 2604.17693, TWICE 2610.31544, CoMO
2612.10834, C3 2603.06859), but no work learns *participation bids* without restores; RoboAware 2610.11480 still uses
state-locked counterfactual branching. The problem remains unsolved in this form.

## 3. Mechanism

### 3.1 Actors and roles
N agents with separate parameters θ_i, a public channel (shared transcript), and a light platform that only executes
published rules with public randomness and keeps a ledger. No central evaluator decides anything.

### 3.2 Per-turn protocol
1. **Sealed report.** Each agent i emits y_{i,t} = ⟨b_{i,t}, f_{i,t}⟩: the MPT share bid b ∈ {0, 0.2, …, 0.8} and a
   conditional forecast f ∈ {0, 0.05, …, 1} of Z_t^{(i)} — the normalized value of the branch in which *i* acts at
   turn t (verifiable mode: rewards of the action plus the next H turns, the quantity MPT uses to score branches,
   normalized by a task cap; terminal-reward tasks: eventual success). Forecasts are written to the ledger only and are
   not shown to other agents during the episode.
2. **Allocation (unchanged in spirit).** A_t = argmax_i b_{i,t} with MPT's tie-break, pass and floor rules. In the
   *irreversible mode* only, with probability ε the turn goes to a uniformly drawn non-passing bidder; the propensity
   π_t(i) is logged.
3. **Audit (resettable mode).** A contested turn is audited with probability ρ_t; audited turns run MPT's existing
   branch machinery. ρ_t is a public function of public quantities, chosen to be large where reported forecasts of
   winner and runner-up are close or historically unreliable ("audit where bets disagree", in the spirit of TWICE's
   budget rule) and small elsewhere; it is always ≥ ρ_min > 0.
4. **Act and bucket brigade** exactly as MPT: v_t = r̂_t + b_{t+1} v_{t+1}, credit (1 − b_t) v_t − rent.

### 3.3 Settlement of forecasts (ledger arithmetic)
For every agent whose branch value is observed at turn t (the actor; the audited runner-up; the explored agent):

  σ_{i,t} = λ · (o_{i,t} / p_{i,t}) · S(f_{i,t}, Ẑ_t^{(i)}),   S(f, z) = 1 − (f − z)²

where o_{i,t} ∈ {0,1} indicates observation and p_{i,t} is its probability (π_t(i) for the actor; ρ_t for the audited
runner-up). Brier is strictly proper for the mean of a [0,1]-valued Z.

*Proposition 1 (properness of side bets; proof sketch).* If p_{i,t} > 0, the observation draw is independent of
Z given public information and f, and f does not enter allocation or act credit, then
E[σ_{i,t} | info_i] = λ · E[S(f, Z^{(i)}) | info_i], uniquely maximized at f = E[Z^{(i)} | info_i, A_t = i] — for every
agent, including those who expect to lose. (Same algebra as APSM's sparse-audit identity and the decision-market IPW
scores of Chen et al. 2014; conditioning on the actor follows 186694.) To be proven formally with the bucket-brigade
outcome, where Z depends on downstream agents' behaviour.

*Proposition 2 (why forecasts must not allocate; sketch).* If instead A_t = argmax f and winning carries an expected
ledger gain G > 0, a deviation f = q + δ that flips the allocation costs λδ² of expected score and earns G, so it pays
whenever δ² < G/λ — the threshold manipulation shown for single-prize forecasting competitions (ELF, 415268) and for
Top-K allocation of LLM agents (APSM). Bets, not Branches removes the channel by construction instead of compensating it.

### 3.4 Training (MPT's 4 act : 1 bid alternation kept)
- **Action tokens:** MPT REINFORCE with bucket-brigade credit (unchanged).
- **Forecast tokens:** policy gradient with reward σ_{i,t} only (equivalently, IPW-weighted Brier regression);
  masked out of the act loss and out of the BT loss. "A forecast is paid only by its own score."
- **Bid tokens:** BT loss on pairs labelled by settled forecasts, **without environment rollouts**:
  - Each agent's forecasts are recalibrated by an IPW-weighted isotonic map ĉ_i fitted on its settled ledger history
    (IPW/doubly-robust calibration under adaptive logs, `conformal-prediction-I0157`).
  - Contested turn (winner w, runner-up u): Δ_t = ĉ_w(f_w) − ĉ_u(f_u). The "flip" bid answer is produced as in MPT by
    resampling w's bid text until it falls below b_u (generation only). Prefer the original answer if Δ_t > δ, the flip
    if Δ_t < −δ; otherwise send the turn to audit (if budget remains) or discard. Soft variant: BT target σ(Δ_t/τ).
  - Uncontested turn: if a passing agent j has ĉ_j(f_j) − ĉ_w(f_w) > δ, form a "wake-up" pair for j preferring a bid
    above b_w over its pass (MPT never produces such pairs).
  - Audited turns contribute MPT's exact branch label and are used to monitor forecast–label agreement.

### 3.5 Unverifiable mode: review settlement ("word of mouth")
- After each episode K ≥ 2 reviewers are drawn at random (from the swarm or a reviewer pool). Each reads the full public
  transcript and reports g_k = P(final output acceptable) and per-turn progress verdicts.
- **Recusal:** reviewer k's verdict never settles k's own forecasts, never scores turns k acted in, and verdicts are
  aggregated by the median (limits any one reviewer's influence, as in crowdsourced outcome determination, 408177).
- The aggregate verdict replaces the realized outcome both in forecast settlement (proxy scoring, 408221; the reviewer
  is better informed than the forecaster, the self-resolving-market argument of 2306.04305) and as the terminal reward
  of the bucket brigade.
- Reviewers are paid by a multi-task peer-prediction score across a batch (e.g., DMI/correlated agreement, ≥5 tasks per
  pair) plus IPW spot checks against ground truth on a small labelled subset at rate κ > 0, which is what breaks
  uninformative equilibria (`stackelberg-commitment-design-I0072`: limited ground-truth spot checks).
- Optional reputation: the ledger publishes each agent's running calibration score on the public channel.

### 3.6 Why this serves both the collective goal and individual incentives
- Collective: bids are taught to hand the turn to whoever's calibrated forecast is highest, which approximates the
  team-optimal allocation that MPT's branches estimate, at a fraction of the rollouts.
- Individual: an agent's ledger income is its revenue share plus λ·score; the score is maximized by honest forecasts
  and does not depend on its winning probability; inflating a forecast cannot buy a turn in the current episode.
  The remaining manipulation channel (influencing *future* bid labels) is training-time and non-myopic; it is measured,
  not assumed away (§6, F6).

## 4. Borrowed insights and how they shaped the mechanism

| Insight (source domain) | What it says | How it was used |
|---|---|---|
| `learning-auctions-pricing-I0131` (main domain) | learning bidders handle win/loss feedback through exploration and estimation of returns | exploration mode (ε) for irreversible tasks; feedback visibility treated as the central obstacle |
| `stackelberg-commitment-design-I0043` (ELF 415268, proxy scoring 408221) | proper scores are truthful only if selection is not winner-take-all on the report; proxies can score unresolved events | keep forecasts out of allocation; proxy (reviewer) settlement when Z is unobservable |
| `human-ai-decision-reliance-I0227` (SOS, 205331) | random exploration + importance weighting corrects counterfactual partial feedback without distributional assumptions | IPW settlement with audit/exploration propensities ≥ ρ_min, ε/N |
| `conformal-prediction-I0157` (204743) | IPW / doubly-robust calibration recovers counterfactual coverage under adaptive action logs | IPW isotonic recalibration ĉ_i of each agent's forecasts |
| paper 186694 (via `stackelberg-commitment-design-P0039`) | conditioning forecasts on the mediator restores properness under performative prediction; IPW score needs full support | forecast conditioned on "I act"; positivity of every agent's observation |
| `stackelberg-commitment-design-I0072` + `-P0106` | peer payments elicit truth without ground truth but admit uninformative equilibria; spot checks help | review layer = peer prediction + spot checks, used only in unverifiable mode |
| `stackelberg-commitment-design-I0229` (408177, 451815) | spread outcome-determination influence across conflicted arbiters; pay for marginal information | recusal, random reviewer draw, median aggregation |
| `adversarial-online-learning-I0117` (214490) | calibrated peer predictions can stand in for true labels as surrogate losses | justification for reviewer-settled forecast losses |

## 5. Testable predictions (hypotheses, not results)

- **H1 (efficiency).** On Iron Pickaxe with the official MPT code, Bets-not-Branches with audit rate ρ ≈ 0.1–0.25
  reaches MPT's held-out reward (reported 41.5 ± 5.9) with fewer environment steps and FLOPs; at matched FLOPs it is no
  worse than MPT. Control: MPT with branches on only a ρ-fraction of contested turns (same budget, no forecasts).
- **H2 (label fidelity).** On audited turns, agreement between forecast labels and branch labels rises during training;
  bid-learning gains track that agreement. Without IPW/audits (forecasts trained only on own wins) the runner-up's
  forecasts are biased on losing states and agreement plateaus lower.
- **H3 (signal yield).** Per unit of compute, the method yields more non-tied bid pairs than MPT (branches tie often
  under sparse short-horizon rewards) and produces wake-up pairs; starved agents (Miner/Smith) gain participation earlier.
- **H4 (incentive separation).** A forecast-as-bid variant trained with self-interested REINFORCE shows growing forecast
  inflation (mean f − mean Z > 0, larger for agents that win more) and participation concentration; the separated
  design keeps expected calibration error low.
- **H5 (comparative forecasts are easier than message credit).** Forecast-label agreement for *who-should-act*
  decisions among role-specialized agents is substantially higher than the 0.29 rank correlation reported for a learned
  critic on message-level credit (C3, 2603.06859), because role fit is largely determined by coarse state features.
- **H6 (unverifiable mode).** With ground truth hidden during training on OpenResearcher-style deep research,
  review-settled bids beat MPT trained on a single LLM-judge reward and CoMAS-style critique rewards on held-out accuracy
  scored with ground truth, and degrade less when one reviewer is adversarially fine-tuned to badmouth competitors.

## 6. Validation sketch (what is decided and what is not)

- **Platform:** the MPT repository (MineStudio crafting with snapshot server; OpenResearcher deep research); add a
  `<forecast>` field to the bid prompt, ledger settlement, masking of forecast tokens, and audit scheduling reusing
  `counterfactual_driver.py`. Irreversibility is simulated by disabling restore.
- **Arms:** MPT (full branches); MPT-ρ (branches on a ρ-fraction, no forecasts); Bets-not-Branches-audit
  (ρ ∈ {0.05, 0.1, 0.25}, uniform vs disagreement-adaptive); Bets-not-Branches-explore (ε ∈ {0.05, 0.1}, no restore);
  no-IPW; forecast-as-bid; MPT random-credit ablation; unverifiable mode: MPT + LLM judge, CoMAS-style critique reward,
  review settlement with/without peer prediction, spot checks, recusal; adversarial-reviewer stress test.
- **Measures:** held-out reward (32 seeds × 3 runs, as MPT), FLOPs and environment steps, forecast ECE/AUROC overall and
  *within state* (winner vs runner-up), forecast–label agreement on audits, non-tied pairs per FLOP, participation
  shares, inflation index by agent, reviewer accuracy vs ground truth.
- **Would revise the claim:** H1 fails at every ρ; within-state AUROC ≤ 0.6; agreement with branch labels ≤ 60%;
  review settlement no better than a single LLM judge.
- **Undecided:** horizon H and normalization of Z; λ, δ, τ; whether forecasts should target the short branch or episode
  success; the exact peer-prediction estimator; FLOP share of MPT's branch phase (not reported in the paper; to be
  measured first). Resources similar to MPT's reported setup (environment GPUs plus a 4-GPU RL node), not budgeted here.

## 7. Failure conditions
- F1: forecasts cannot rank agents within a state at 2–8B scale (2610.18614 reports that telling success from failure on
  the same task is hard) → labels near random.
- F2: IPW variance at low ρ or ε destabilizes forecast training (APSM: 15–30x transfer variance at 0.1).
- F3: exploration in irreversible tasks costs more return than the saved rollouts.
- F4: reviewers collapse to an uninformative or monocultural consensus (2606.26583, 2612.14735) even with spot checks.
- F5: MPT's branch phase is a small share of compute, so the efficiency gain is negligible.
- F6: non-myopic manipulation through future labels appears (inflation despite separation).
- F7: forecasts of Z are confounded by unobserved state features correlated with winning, so IPW recalibration does not
  remove selection bias.

## 8. Previous work and difference

| Work | Overlap | Difference |
|---|---|---|
| MPT, Xu et al., arXiv 2610.22322 (Oct 2026) | base economy, bids, bucket brigade, BT bid training | branches per contested turn, needs restore and verifiable reward; we amortize branches into settled forecasts, add explore/review modes and wake-up pairs |
| APSM, Zhou et al., arXiv 2610.33728 (Oct 2026) | IPW sparse audits + strictly proper score for LLM agents whose reports decide allocation | inference-time, fixed candidate content, Top-K allocation by the report; we keep reports out of allocation and use them at *training time* as a critic for sequential bid learning |
| Wang & Pfeiffer, arXiv 2212.00271 (2022); 2303.10857 (2023) | decision markets with strictly proper decision scoring as a multi-agent learning mechanism; deterministic rules induce manipulation; proxies via peer prediction | contextual bandits, non-LLM, information holders rather than actors; no sequential credit, no bids-as-shares |
| Chang et al., arXiv 2007.02382 (ICML 2020); Gemp et al., arXiv 2610.22201 (Oct 2026) | agents bid for the right to act; Vickrey makes bids Q-value estimates; bids learned from realized profits | bids *are* the value estimates (allocation-relevant), frozen LLMs with trainable bid networks; we keep MPT's share bids and add a separately settled, allocation-free forecast |
| Srinivasan, Karger, Chen, arXiv 2306.04305 (EC 2025) | settle forecasts against a better-informed reference agent when outcomes are unverifiable | market theory; we use it as the review layer inside a training loop with recusal and spot checks |
| ELF, 《415268》 Incentive-Compatible Forecasting Competitions (AAAI 2018) | deterministic winner selection on reports breaks truthfulness | motivates decoupling forecasts from allocation |
| 《186694》 Conditional Forecasts and Proper Scoring Rules for Reliable and Accurate Performative Predictions (NeurIPS 2025) | conditioning on the mediator and IPW give properness | theory for one forecaster; we apply it per agent to "if I act" forecasts |
| 《255562》 Truthfulness Despite Weak Supervision: Evaluating and Training LLMs Using Peer Prediction (ICLR 2026); 《254575》 CoMAS (ICLR 2026) | peer signals as training rewards without labels | single-answer truthfulness / critique rewards; not participation bids |
| Outcome-grounded confidence calibration, arXiv 2610.18614 (Oct 2026) | trains verbalized step confidence with proper scores against episode outcome | single agent, factual only; we need conditional, cross-agent comparable forecasts with IPW |
| C3, arXiv 2603.06859; COSAC 2604.17693; TWICE 2610.31544 | credit for LLM teams via counterfactual continuations or fictitious continuations | action/message credit, not bids; C3's critic result is the key risk for us |
| XCS, Wilson 1995 (Evolutionary Computation 3(2)) | classifiers keep payoff predictions; fitness is prediction accuracy (instead of bucket-brigade strength) | non-strategic rules, no IPW for winner-only feedback, no LLMs; our increment is the incentive-compatible settlement and the use for LLM bid training |

## 9. Novelty check
- **Searches:** three web phases (opening survey, cross-check, final search) over arXiv (web search, newest first),
  Crossref, DataCite, Semantic Scholar (citations) and the WebSearch tool; OpenAlex was unavailable (429, daily budget)
  and several citation lookups failed; see SEARCH_LOG.md.
- **Already done:** IPW-audited proper scoring of LLM reports that decide allocation (APSM); decision markets as a
  multi-agent learning mechanism (bandits); bids as value estimates in sequential auctions; peer-prediction rewards
  for LLMs; restore-based counterfactual credit.
- **Remaining contribution:** using settled conditional forecasts as amortized counterfactuals to train *participation
  bids* in a sequential revenue-share LLM market, with (a) forecasts decoupled from allocation and credited only by
  their own score, (b) adaptive audits where bets disagree, (c) restore-free (exploration) and verifier-free (review)
  settlement modes, and (d) wake-up pairs for uncontested turns. This is a combination-type contribution with concrete,
  falsifiable operational claims (H1–H6), not a new elicitation theorem.
- **Closest outside the library:** APSM (24 Oct 2026). Closest inside: ELF 《415268》 and 《186694》.

## 10. Self-assessment and why this is the Top1

If the core holds, the domain gains a way to learn self-orchestration in a decentralized swarm without a simulator
reset per label and without a verifier, plus a measured account of when agents' own conditional forecasts can replace
executed counterfactuals in LLM swarms — a question C3 answers negatively for message-level credit and that is open for
participation decisions. The strongest grounds are the exact IPW identity (APSM, Chen et al.), the established failure
of report-driven selection (ELF, APSM), MPT's own limitations, and evidence that LLM agents can learn outcome-grounded
confidence with proper scores (AUROC 0.68–0.85 in 2610.18614). The weakest link is forecast resolution *within a state*
across agents (F1); the paper is worth writing only if H1 or H2 holds at least in the audit mode. The unverifiable mode is
the riskiest part (F4) and should be framed as an extension.

Among the four candidates explored (§6 of SEARCH_LOG.md), this one was chosen because it attacks MPT's two stated
limitations directly, its pieces are each grounded in checked literature, and its novelty survives the closest work
found (APSM, decision-market learning, Vickrey societies); peer-review rewards alone (C2) and forecast-as-bid (C3) are
already largely covered, and the self-resolving bucket brigade (C4) is too thin on its own. Judgement: conditional
paper potential — positive if within-state forecast resolution is adequate; experimental completeness is not claimed.
