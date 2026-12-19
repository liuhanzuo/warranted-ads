# Working design notes (my inferences, not literature facts)
MPT facts (read from paper.txt + repo):
- bid levels {0,.2,.4,.6,.8}; 0 = pass; all-pass -> reopen at 0.2 floor (code); winner acts.
- revenue share: v_t = r_t + b_{t+1} v_{t+1}; winner credit (1-b_t) v_t - rent(0.05, code only); losers 0.
- seg_scale (code): reward multiplied by #turns since previous reward event.
- bid learning: contested turn (runner-up nonzero) -> resample winner's bid until below runner-up (paper 3, code 6 tries),
  branch A (winner) vs B (runner-up), each runs 4 more turns (code) / to episode end (paper); BT on bid answers by branch env-return.
- bid objective = team env return from contested turn (cooperative); action objective = individual bucket-brigade credit.
- 4 act iters : 1 bid iter.
Gaps relevant to referral:
G1 expressivity: bid says only "me / not me"; cannot say "j should act".
G2 exploration lock-in: counterfactual only tests runner-up with nonzero bid; an agent that passes (0) in a state is never tested there.
G3 mixed motives: if bids/referrals trained on own ledger (private KPIs), last-touch commissions invite spam & rings.
