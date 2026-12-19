# Working draft (written before the final search, step 6.1) — 2026-12-18 ~05:15 UTC

Core contribution claimed (to be checked in the final search):
In market-based post-training (MPT) winning a turn allocates credit, training data and, once a public
cross-episode ledger exists, future reputation at the same time. This creates a *learning Matthew effect*
(censored evidence + data starvation -> lock-in of incumbents / one clone per role, failed onboarding of
newcomers, loss of redundancy). We propose a counterfactual-duel brand ledger for MPT:
 (i) context-conditional Bradley-Terry reputations estimated from the paired replica branches MPT already
     runs (uncensored, team-return-aligned evidence; ties dropped);
 (ii) exploit-in-reality / explore-in-replica: real turns are allocated by bid x exp(lambda*(mu - k*sigma))
      (conservative, TrueSkill-style) with settlement unchanged (pass-back = own bid), while a fraction phi of
      the fixed branch budget is re-targeted to Thompson-sampled challengers ("free trials") chosen from agents
      that bid > 0;
 (iii) the trialist's branch action is added to its own action-training batch with a paired (two-branch)
      advantage, so trials buy both evidence and experience.
Key falsifiable interaction: reputation weighting WITHOUT trials amplifies lock-in; trials WITHOUT weighting
do not stop impostors from taking real turns; both together give niche differentiation of clones and fast,
low-cost onboarding of newcomers at matched FLOPs.

Specific constructions to search for in 6.2: counterfactual/replica duels used as reputation evidence;
conservative-estimate allocation + optimistic trial scheduling in agent markets; trial data as training data
for newcomers; learning Matthew effect / participation-equals-data lock-in in multi-agent LLM training;
clone differentiation by reputation; equivalent mechanisms in labour economics (entry-level information
externality), marketing (trial / sampling and brand learning), recommender cold-start exposure, MoE routing.
