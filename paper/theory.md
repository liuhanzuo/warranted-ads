# Theory (draft, English, paper-ready)

## 1. Model

**Market-based credit assignment.** $N$ agents act in a shared episode of turns $t=1,\dots,T$. At each turn
every agent submits a sealed bid $b_{i,t}\in\mathcal{B}=\{0,\dots,\bar b\}$ ($\bar b<1$; $0$ = pass); the highest
bidder $w_t$ acts and pays the *share* $b_t:=b_{w_t,t}$ back to the previous actor. With rewards $r_t$, the
bucket-brigade values and credits are
$$v_t = r_t + b_{t+1} v_{t+1},\qquad \mathrm{credit}_t = (1-b_t)\,v_t-\rho ,$$
where $\rho>0$ is a participation rent (MPT, arXiv 2610.22322; Holland 1985).

**Ads.** Before a collective decision $d\in\mathcal{D}$ (e.g. a route = set of skills), each agent $i$ posts
claims $\hat c_{ik}\in\mathcal{C}=\{0,\varepsilon,2\varepsilon,\dots,1\}$ about its success probability
$p_{ik}$ on skill $k$. The platform aggregates claims by
$$d(\hat c)=\arg\max_{d}\ \sum_{k\in d}\max_j \hat c_{jk}. \tag{max-aggregation}$$

**Warranty.** A claim $(i,k)$ with $k\in d$ is *scored* with the centered Brier rule
$$S(\hat c,y)=\kappa\big[(c_0-y)^2-(\hat c-y)^2\big],$$
where $y\in\{0,1\}$ is the outcome of an attempt on $k$ by agent $i$ and $c_0$ is a platform baseline.
*Actor-only*: only the agent that actually attempts $k$ is scored (with the real outcome).
*Audited*: every other agent is scored with probability $q$ on a counterfactual attempt (an MPT-style
branch), with the payment multiplied by $1/q$.

**Objectives.** Agent $i$ is trained on $U_i=\lambda G+(1-\lambda)X_i$, where $G=\sum_t r_t$ is the team return
and $X_i$ its local credit plus warranty payments plus any private benefit. $\lambda=1$ is fully cooperative
training; $\lambda=0$ is the self-interested regime (e.g. agents owned and trained by different parties).

---

## 2. Allocation: when do share bids sort by ability?

Consider one contested turn. The winner's success probability $p$ is private; success pays $R$. Let $\beta\ge 0$
denote any part of the winner's credit that does not depend on its own success (e.g. the pass-back it collects
from downstream when subtasks are independent, or an action-level side reward).

**Proposition 1 (pooling of share bids).** Let $\lambda=0$ and let the winner's surplus be
$s(b,p)=(1-b)\,pR+\beta-\rho$. In the second-price share auction with cap $\bar b$, the dominant strategy is
$b^*(p)=\min\{\bar b,\ 1-(\rho-\beta)/(pR)\}$. Hence
(i) if $\beta\ge\rho$, every type bids $\bar b$ and the allocation is uniformly random;
(ii) if $\beta<\rho$, the allocation is efficient among types $p<\bar p:=(\rho-\beta)/((1-\bar b)R)$ and pooled
above $\bar p$.

*Proof.* Winning at price $b$ is profitable iff $s(b,p)\ge 0$, i.e. $b\le 1-(\rho-\beta)/(pR)$; with a cap the
standard second-price argument gives $b^*(p)$. If $\beta\ge\rho$ the bound is $\ge 1>\bar b$ for every $p$. Otherwise
$b^*$ is strictly increasing on $\{p:b^*(p)<\bar b\}=\{p<\bar p\}$ and constant above. $\square$

*Remark.* Under bucket-brigade credit, a failed actor still collects $(1-b_t)b_{t+1}v_{t+1}$, which acts as
$\beta$. This is why share bids trained on local credit stop sorting (Route Relay: allocation accuracy 0.60;
toy E1: efficiency drops to the random level 0.667 once $\beta>\rho$).

**Proposition 2 (a bid bond restores sorting).** Add a bond: the winner forfeits $\kappa_b\,b$ if it fails, so
$s(b,p)=(1-b)(pR+\beta)-\rho-\kappa_b\,b\,(1-p)$. The zero-surplus bid
$$b^*(p)=\frac{pR+\beta-\rho}{pR+\beta+\kappa_b(1-p)}$$
is strictly increasing in $p$ on $\{s>0\}$ for every $\kappa_b>0$, and the pooling threshold rises to
$$\bar p_{\kappa}=\frac{\bar b\kappa_b+\rho-(1-\bar b)\beta}{(1-\bar b)R+\bar b\kappa_b}.$$

*Proof.* With $n=pR+\beta-\rho$ and $m=pR+\beta+\kappa_b(1-p)$,
$\partial_p b^*=(R(m-n)+n\kappa_b)/m^2=(R(\rho+\kappa_b(1-p))+n\kappa_b)/m^2>0$ when $n>0$. Setting $b^*=\bar b$
and solving for $p$ gives $\bar p_\kappa$. $\square$

(Route Relay, fully local market: bond $\kappa_b=2$ lifts allocation accuracy from 0.60 to 0.998. Toy E1: the
efficiency jump occurs where $\bar p_\kappa\gtrsim0.4$.)

**Proposition 3 (hold-up and reserve shares).** In a two-step chain where upstream effort $e$ costs $c\,e$, pays
$a\,e$ immediately and raises downstream success by $g\,e$, a self-interested upstream agent with share
$b_U$ invests iff the downstream pass-back share exceeds
$r^*=(c/(1-b_U)-a)/(gR_2)$; a monopolist downstream bids the floor, so a reserve share $r\ge r^*$ (or
downstream competition, or $\lambda\ge\lambda^*$) restores investment. (Toy E2 matches $r^*$ and $\lambda^*$ exactly.)

---

## 3. Communication: when are ads credible?

**Lemma 1 (proper, centered).** $\mathbb{E}_{y\sim\mathrm{Bern}(p)}S(\hat c,y)=\kappa[(c_0-p)^2-(\hat c-p)^2]$.
It is uniquely maximised at $\hat c=p$, is non-negative at the truth, and a misreport by $\delta$ costs exactly
$\kappa\delta^2$ in expectation.

**Theorem 1 (actor-only warranties do not deter steering).** Suppose an agent can gain from the decision
without acting on the skill it misreports: there are types and claims of others such that inflating
$\hat c_{ik}$ moves the decision from $d$ to $d'$ with $k\in d'$, agent $i$ does not attempt $k$ under $d'$,
and $X_i(d')>X_i(d)$ (net of the expected scores of its truthful claims). Then under actor-only scoring,
truthful reporting is not a best response for any $\kappa$.

*Proof.* Under actor-only scoring, the misreported claim on $k$ is scored only if $i$ attempts $k$; by
assumption it does not, so the misreport costs nothing and strictly increases $X_i$. $\square$

Such steering arises *endogenously* under bucket-brigade credit: agents earn credit by acting, so each agent
prefers decisions that need it (it inflates the one missing skill on "its" route, then lets others attempt
that skill). It also arises from explicit decision-specific benefits (pet routes, side rewards).

**Theorem 2 (audited warranties make truth-telling an equilibrium).** Assume *monotone bias*: an agent's
non-warranty payoff can increase only through decisions that contain the skills it inflates (true for
acting-driven credit). Let $\bar\Delta$ bound the change of $X_i$ (excluding warranty payments) across
decisions. Under audited scoring with any $q\in(0,1]$, truthful reporting is a Bayes–Nash equilibrium of the
claim stage whenever
$$\kappa\,\varepsilon^2\ \ge\ \bar\Delta ,$$
where $\varepsilon$ is the claim grid spacing. The expected payment does not depend on $q$; its variance
scales as $1/q$.

*Proof.* Fix the others' truthful claims and consider an inflation of $\hat c_{ik}$ by $\delta\ge\varepsilon$.
On the event that the decision does not change, the gain is $0$ and the cost is $\ge 0$. On the event $F$ that it
changes, monotone bias implies $k\in d'$, so the claim is scored (actor or audit; the $1/q$ scaling keeps the
expectation), costing $\kappa\delta^2\ge\kappa\varepsilon^2$ by Lemma 1, while the gain is at most $\bar\Delta$.
So the expected net gain is at most $P(F)(\bar\Delta-\kappa\varepsilon^2)\le 0$. Deflations only remove decisions
containing $k$ and cannot help under monotone bias. $\square$

*Remarks.* (i) The bound is uniform in $P(F)$, so it does not depend on $N$ or on how rarely a single claim is
pivotal. (ii) With a continuum of claim levels, small misreports near ties are profitable
(gain $O(\delta)$ vs. cost $O(\delta^2)$), so truthfulness is only approximate; a discrete grid makes it
exact. (iii) "Score whoever benefits": the audit must cover every agent whose payoff the decision affects,
not just the one who executes.

**Theorem 3 (vanishing communication credit under team signals).** Let every agent's claim policy put
probability at least $\mu>0$ on the top level $1$ for every skill, independently (e.g. the uniform initialisation,
$\mu=1/|\mathcal{C}|$). Then for any agent $i$,
$$\Pr\big[\text{$i$'s claims can change } d(\hat c)\big]\ \le\ K(1-\mu)^{N-1}.$$
Consequently the expected policy gradient of $i$'s claim policy under the team signal $G$, and under the
difference reward $G-G_{-i}$, is at most $K(1-\mu)^{N-1}\,G_{\max}\,\|\nabla\log\pi\|_\infty$ in norm, while the
team signal's variance stays $\Theta(1)$. Under audited warranties the expected gradient of each claim is
$\Theta(\kappa)$, independent of $N$.

*Proof.* If for every skill some other agent claims $1$, then $\max_j\hat c_{jk}=1$ regardless of $i$'s claims, so
$d$, and therefore $G$ and $G-G_{-i}$, do not depend on $i$'s claims; the score-function gradient then has zero
mean on that event. A union bound over the $K$ skills gives the probability. For the warranty, Lemma 1 gives each
scored claim an expected advantage of $\kappa[(\hat c'-p)^2-(\hat c-p)^2]$ between levels, and every skill is
scored whenever it is on the chosen route (probability bounded away from 0). $\square$

*Empirical check (Route Relay, uniform initialisation, $K=6$, 5 claim levels).* The measured probability that
zeroing agent $i$'s claims changes the route is 0.339, 0.170, 0.050, 0.0035, 0.0000 for $N=3,6,12,24,48$, which
tracks $(4/5)^{N-1}$ (0.64, 0.33, 0.086, 0.0059, 0.0000) up to a constant. Team-signal and difference-reward
training fail to leave the babbling initialisation at $N\ge12$; warranted ads do not.

*Scope.* Theorem 3 concerns learning communication *from scratch*. From an honest, pretrained-like start,
team signals preserve honesty; there the relevant failure is drift under self-interested (local) training,
which Theorem 2 addresses.

**Proposition 4 (sandbagging when warranties touch actions).** If the actor's real outcome is used for its
warranty payment and that payment enters the action-training signal, the payment difference between success
and failure is $S(\hat c,1)-S(\hat c,0)=2\kappa(\hat c-c_0)$. For claims below the baseline, failing pays more,
which rewards deliberately confirming a low claim. Routing the warranty only to the ad (and bid) heads, or
scoring the actor on an independent audit attempt, removes the incentive. (Route Relay chain environment:
return 2.54 with the payment in the action signal vs 2.70 without; oracle 2.71.)
