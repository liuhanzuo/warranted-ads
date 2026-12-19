# Draft of the final idea (written before the final search, step 6.1)

Working title: Bundle-and-Test: package bids with counterfactual-unbundling settlement for market-based post-training of LLM agent swarms

Core contribution (one-two sentences):
MPT-style agent markets allocate one turn at a time by sealed single-turn bids, so a swarm cannot express or price complementarity across turns and agents (the exposure problem of sequential single-item auctions), and any coordination that does arise forms as unpriced cartels. We add (i) a package bidding language in which agents co-sign, on the public channel, short multi-slot schedules of possibly different agents with an entry share and binding internal pass-back shares, cleared by a fixed platform rule alongside singleton bids (mixed bundling), and (ii) a counterfactual-unbundling (CU) hold-harmless settlement: for sampled packages the platform replays the package against an unbundled twin from the same restored state, holds non-members at their twin credit and makes members residual claimants of the difference, which is budget balanced and makes the members' joint gain from bundling equal to the measured synergy; package proposal/endorsement policies are trained with Bradley-Terry pairs ordered by each agent's own settled payoff (mixed-motive), action credit stays MPT's bucket brigade.

Specific constructions to search for in the final search:
- package / bundle / combinatorial / joint bids over multi-step turn schedules in LLM agent markets or turn-allocation auctions
- counterfactual "unbundled" twin rollouts from a restored state to price a bundle; synergy = return(package) - return(unbundled)
- coalition-level difference reward used as a settlement (residual claimant, hold-harmless outsiders, budget balance)
- cartel / collusion capture in bucket-brigade agent economies and mechanisms to sanction beneficial coalitions
- neighbouring-field phrasings: corporate classifier systems (LCS), Alchian-Demsetz team production / residual claimant, A/B-tested product bundles (marketing), SSI auctions with bundles (multi-robot), options in Vickrey societies
