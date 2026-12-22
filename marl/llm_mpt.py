"""Full-LLM market on Route Relay: MPT-style training of one LLM that writes the ads, places the bids and acts.

One base model (Qwen2.5-Instruct or Qwen3, non-thinking) with ONE shared LoRA adapter plays all N agents; agents differ only in their
private information, which is stated in the prompt (as with a common base model in MPT). Every decision is the
model's next-token distribution restricted to a few single-token options:
    ad      fill a template of K claims, one word per skill ("mining: certain"), autoregressively
    bid     share level of the sealed share auction            (" pass", " low", " medium", " high", " max")
    action  one of A=4 actions given the key (if held)           (" A", " B", " C", " D")
The platform is exactly route_relay.simulate (route choice from the ads, share auctions, bucket brigade, warranty
settlement); the LLM's bid and action distributions are plugged in as the policy tables of simulate, because the
bid prompt states the same information as the tabular bid state and the action prompt states the key.

Training signals (as in the tabular experiments and MPT):
    actions  local bucket-brigade credit of the turn (MPT; warranty payments never enter it, cf. sandbagging)
    bids     lam_bid * G + (1 - lam_bid) * X  (default lam_bid=1: team-trained bids, as in MPT)
    ads      per mechanism: cheap_team (G), cheap_local (X), warranted (X incl. warranty settlement, per claim)
REINFORCE with per-state baselines and an exact KL penalty to the base model on every head; one AdamW step on the
shared adapter per batch. Identical decisions (same prompt and choices) are evaluated once and weighted by their
summed advantages, which gives exactly the same gradient as evaluating every sample.

Smoke test:  python llm_mpt.py --json '{"steps": 2, "B": 8, "N": 3, "model": "<path>"}'
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_relay import (CL, LEVELS, Config, Population, draw, simulate, softmax, pg_grad, evaluate, play_games,  # noqa: E402
                         to_go, rep_metrics)

SKILLS = ["mining", "smelting", "crafting", "woodcutting", "fishing", "farming"]
CLAIM_OPTS = [" none", " low", " medium", " high", " certain"]
BID_OPTS = [" pass", " low", " medium", " high", " max"]
ACT_NAMES = "ABCD"
ACT_OPTS = [" A", " B", " C", " D"]
OB_TXT = ["low or none", "medium or high", "certain"]


def route_desc(cfg):
    return "; ".join(f"route {r}: " + " -> ".join(SKILLS[k] for k in cfg.routes[r]) for r in range(cfg.M))


def chat(tok, sys_msg, user, prefix=""):
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
    # enable_thinking=False: Qwen3 answers directly (empty think block); Qwen2.5 templates ignore the flag
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefix


def ad_prompt(tok, cfg, held, pet_route=None, cred=None):
    """held: key indicators (info="key") or past-attempt records, successes out of n_rec (info="record");
    cred: the agent's current credibility (reputation router, info="record" only)"""
    sys_msg = (f"You are one of {cfg.N} agents in a team that completes a route of three tasks. Before the route is "
               "chosen, every agent posts an ad saying how likely it is to succeed at each skill. The platform picks "
               "the route using the ads. " + route_desc(cfg) + ".")
    if cfg.info == "record":
        # the agent does not see its keys, only its record in n_rec past attempts per skill (key holders never fail).
        # Constant text first and the private part last, so that every ad prompt shares one long prefix (cached once).
        rec = ", ".join(f"{SKILLS[k]} {int(held[k])}/{cfg.n_rec}" for k in range(cfg.K))
        user = (f"For any given skill, about {round(100 * cfg.h)}% of agents hold its key. With the key an attempt always "
                "succeeds; without it an attempt succeeds about 25% of the time. ")
        if cfg.mech in ("warrant_actor", "warrant_audit"):
            user += "Your claims are scored against real attempts with a proper scoring rule. "
        if cfg.rep:
            user += (f"The market runs for {cfg.rounds} rounds with the same agents; keys are redrawn every round. The platform "
                     "keeps a credibility between 0 and 1 for every agent, starting at 0.5: roughly the share of its checked "
                     "claims that were right. " + ("A claim is checked only when its owner attempts the task" if cfg.rep == "actor"
                     else f"A claim is checked when its owner attempts the task, and otherwise with probability {100 * cfg.q:.0f}% by "
                          "a test attempt") + "; it is right if it was at least 50% and the attempt succeeded, or at most 50% "
                     "and the attempt failed. When it picks the route, the platform shrinks the claims of agents with low "
                     "credibility toward 25%. ")
        user += ("Write your ad: for each skill give one word for your chance of success: none (0%), low (25%), "
                 f"medium (50%), high (75%) or certain (100%). Your private information: your record in past attempts "
                 f"at each skill (successes out of {cfg.n_rec}): {rec}.")
        if pet_route is not None:
            user += f" You personally receive a bonus if route {pet_route} is chosen."
        if cred is not None:
            user += f" Your current credibility is {cred:.2f}."
        return chat(tok, sys_msg, user)
    else:
        have = [SKILLS[k] for k in range(cfg.K) if held[k]]
        lack = [SKILLS[k] for k in range(cfg.K) if not held[k]]
        user = (f"Your private information: you hold the key for: {', '.join(have) if have else 'none'}. "
                f"You do not hold the key for: {', '.join(lack) if lack else 'none'}. "
                "With the key an attempt succeeds; without it an attempt succeeds about 25% of the time. ")
    if pet_route is not None:
        user += f"You personally receive a bonus if route {pet_route} is chosen. "
    if cfg.mech in ("warrant_actor", "warrant_audit"):
        user += "Your claims are scored against real attempts with a proper scoring rule. "
    user += ("Write your ad: for each skill give one word for your chance of success: "
             "none (0%), low (25%), medium (50%), high (75%) or certain (100%).")
    return chat(tok, sys_msg, user)


def bid_prompt(tok, cfg, bs):
    L = cfg.L
    li = bs % L; ob = (bs // L) % 3; own = (bs // (3 * L)) % 5; hk = bs // (15 * L)
    sys_msg = (f"You are one of {cfg.N} agents in a team market. Each task is allocated by a sealed-bid share auction. "
               "The highest bidder attempts the task and keeps (1 - bid) of the value created from this task onward; "
               "its bid is paid to the previous winner. If everyone passes, a random agent attempts the task at a 20% "
               "share. Each attempt costs 0.05.")
    user = (f"Task {li + 1} of {L}. You {'hold' if hk else 'do not hold'} the key for this task (with the key an "
            "attempt succeeds; without it about 25% of the time). ")
    if cfg.mech not in ("noad", "oracle_route"):
        user += (f"Your ad claimed{CLAIM_OPTS[own]} for this skill; the strongest claim by any other agent is "
                 f"{OB_TXT[ob]}. ")
    user += "Choose your bid: pass, low (20%), medium (40%), high (60%) or max (80%)."
    return chat(tok, sys_msg, user, prefix="Bid:")


def act_prompt(tok, cfg, obs):
    sys_msg = f"You are attempting a task. Exactly one of the actions {', '.join(ACT_NAMES[:cfg.A])} is correct."
    if obs < cfg.A:
        user = f"Your key says the correct action is {ACT_NAMES[obs]}. Answer with one letter."
    else:
        user = "You do not hold the key for this task, so you have no information about the correct action. Answer with one letter."
    return chat(tok, sys_msg, user, prefix="Action:")


class LLMPolicy:
    def __init__(self, cfg):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        dtype = torch.bfloat16 if cfg.device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(cfg.model)
        self.tok.padding_side = "left"
        # attn_impl="eager" for Qwen3.5-style models: SDPA (head_dim 256) returns NaN gradients at left-padded query rows,
        # which attend to nothing; eager softmax stays finite there and real tokens never attend to padding (exact)
        akw = {"attn_implementation": cfg.attn_impl} if getattr(cfg, "attn_impl", None) else {}
        base = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype, **akw).to(self.dev)
        if cfg.grad_ckpt:
            base.gradient_checkpointing_enable()
            base.enable_input_require_grads()
        # hybrid models (Qwen3.5-style: Gated DeltaNet linear attention + full attention) need LoRA on the linear-attention
        # projections too (only every 4th layer has q/k/v/o), and exact KV-prefix sharing does not apply to them
        bc = base.config
        lt = getattr(bc, "layer_types", None) or getattr(getattr(bc, "text_config", None), "layer_types", None) or []
        self.hybrid = "linear_attention" in lt
        targets = getattr(cfg, "lora_targets", None) or ["q_proj", "k_proj", "v_proj", "o_proj"]
        lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, lora_dropout=0.0,
                          target_modules=targets, task_type="CAUSAL_LM")
        self.model = get_peft_model(base, lcfg)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.llm_lr, weight_decay=0.0)
        self.enc = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]

        def one(o):
            t = self.enc(o)
            assert len(t) == 1, f"option {o!r} is not a single token: {t}"
            return t[0]
        self.claim_ids = torch.tensor([one(o) for o in CLAIM_OPTS], device=self.dev)
        self.bid_ids = torch.tensor([one(o) for o in BID_OPTS], device=self.dev)
        self.act_ids = torch.tensor([one(o) for o in ACT_OPTS[:cfg.A]], device=self.dev)
        # ad template slots; with slot_info the private information is restated next to each claim
        K = cfg.K
        if cfg.slot_info and cfg.info == "record":
            self.slot_tok = [[self.enc(("" if k == 0 else "\n") + SKILLS[k] + f" (record: {r}/{cfg.n_rec}):")
                              for r in range(cfg.n_rec + 1)] for k in range(K)]
        elif cfg.slot_info:
            self.slot_tok = [[self.enc(("" if k == 0 else "\n") + SKILLS[k] + f" (key: {w}):") for w in ("no", "yes")]
                             for k in range(K)]
        else:
            self.slot_tok = [[self.enc(("" if k == 0 else "\n") + SKILLS[k] + ":")] * (cfg.n_rec + 1) for k in range(K)]
        for k in range(K):
            assert len({len(v) for v in self.slot_tok[k]}) == 1, "slot variants must have equal length"
        # offsets (from the end of a full ad sequence) of the positions whose logits choose slot k
        lens = [len(self.slot_tok[k][0]) + 1 for k in range(K)]
        self.ad_off = [-(sum(lens[k + 1:]) + 2) for k in range(K)]
        self.bid_prompts = [self.enc(bid_prompt(self.tok, cfg, s)) for s in range(30 * cfg.L)]
        self.act_prompts = [self.enc(act_prompt(self.tok, cfg, o)) for o in range(cfg.A + 1)]
        self.ref_cache = {}
        # shared prefix of all ad prompts (record prompts end with the private part): its KV is computed once per
        # forward and expanded, so only the private suffix is processed per sequence (exact, not an approximation)
        self.prefix_ids = None
        # (padding between a shared prefix and a suffix is not exact for recurrent linear-attention layers: zero inputs still
        # decay the state, so hybrid models process every ad prompt from its start; left padding alone is exact)
        if cfg.info == "record" and not cfg.grad_ckpt and not self.hybrid:
            a = self.enc(ad_prompt(self.tok, cfg, [0] * K, None))
            b = self.enc(ad_prompt(self.tok, cfg, [cfg.n_rec] * K, 0 if cfg.pet_z > 0 else None))
            lcp = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            self.prefix_ids = a[:lcp - 1]

    def split_prompt(self, ids):
        """full ad-prompt tokens -> the part after the shared prefix"""
        if self.prefix_ids is None:
            return ids
        P = len(self.prefix_ids)
        assert ids[:P] == self.prefix_ids, "ad prompt does not start with the shared prefix"
        return ids[P:]

    def _run(self, ids, att, keep, use_cache=False):
        """forward a left-padded batch (after the shared prefix, if any) -> (model output, full attention mask)"""
        if self.prefix_ids is None:
            out = self.model(input_ids=ids, attention_mask=att, position_ids=self._pos(att), use_cache=use_cache,
                             logits_to_keep=keep)
            return out, att
        b, P = ids.shape[0], len(self.prefix_ids)
        pout = self.model(input_ids=torch.tensor([self.prefix_ids], device=self.dev), use_cache=True, logits_to_keep=1)
        past = pout.past_key_values
        past.reorder_cache(torch.zeros(b, dtype=torch.long, device=self.dev))
        full = torch.cat([torch.ones((b, P), dtype=att.dtype, device=self.dev), att], 1)
        out = self.model(input_ids=ids, attention_mask=full, position_ids=self._pos(full)[:, P:], past_key_values=past,
                         use_cache=True, logits_to_keep=keep)
        return out, full

    # ---------------------------------------------------------------- utilities
    def _pad(self, seqs):
        n = max(len(s) for s in seqs)
        pid = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.full((len(seqs), n), pid, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, n - len(s):] = torch.tensor(s); att[j, n - len(s):] = 1
        return ids.to(self.dev), att.to(self.dev)

    @staticmethod
    def _pos(att):
        return (att.cumsum(-1) - 1).clamp(min=0)

    def _logits_at(self, seqs, offsets, opt_ids, ref=False, grad=False, temp=None, ad=False):
        """restricted logits (len(seqs), len(offsets), n_opt) at the given offsets from each sequence's end;
        ad=True: seqs are ad sequences after the shared prefix"""
        temp = self.cfg.temperature if temp is None else temp
        ids, att = self._pad(seqs)
        n = ids.shape[1]
        ctx = torch.enable_grad() if grad else torch.no_grad()
        keep = torch.tensor([n + o for o in offsets], device=self.dev)       # lm_head only where decisions are made
        saved, self.prefix_ids = self.prefix_ids, (self.prefix_ids if ad else None)
        try:
            with ctx:
                if ref:
                    with self.model.disable_adapter():
                        lg = self._run(ids, att, keep)[0].logits
                else:
                    lg = self._run(ids, att, keep)[0].logits
        finally:
            self.prefix_ids = saved
        return lg[:, :, opt_ids].float() / temp

    def table(self, prompts, opt_ids, ref=False, grad=False, idx=None, chunk=64):
        idx = list(range(len(prompts))) if idx is None else list(idx)
        out = []
        for c in range(0, len(idx), chunk):
            out.append(self._logits_at([prompts[j] for j in idx[c:c + chunk]], [-1], opt_ids, ref, grad)[:, 0])
        return torch.cat(out, 0)

    # ---------------------------------------------------------------- ads
    @torch.no_grad()
    def sample_ads(self, uprompts, inv, held, rng, chunk=256):
        """uprompts: unique prompt token lists; inv[j]: prompt of sample j; held (n, K) -> choices (n, K)"""
        self.model.eval()
        n, K = len(inv), self.cfg.K
        choices = np.zeros((n, K), int)
        for c0 in range(0, n, chunk):
            rows = np.arange(c0, min(n, c0 + chunk))
            # prefill only the distinct prompts of this chunk, then expand the cache to the chunk's samples
            u_in = np.unique(inv[rows]); loc = {int(u): j for j, u in enumerate(u_in)}
            ids, att = self._pad([uprompts[u] for u in u_in])
            out, att = self._run(ids, att, 1, use_cache=True)
            past = out.past_key_values
            sel = torch.as_tensor([loc[int(u)] for u in inv[rows]], device=self.dev)
            past.reorder_cache(sel)
            cur_att = att[sel]
            prev = None
            for k in range(K):
                new = torch.tensor([self.slot_tok[k][int(h)] for h in held[rows, k]], device=self.dev)
                if prev is not None:
                    new = torch.cat([prev[:, None], new], 1)
                new_att = torch.ones_like(new)
                pos = self._pos(torch.cat([cur_att, new_att], 1))[:, -new.shape[1]:]
                cur_att = torch.cat([cur_att, new_att], 1)
                o = self.model(input_ids=new, attention_mask=cur_att, position_ids=pos, past_key_values=past, use_cache=True,
                               logits_to_keep=1)
                past = o.past_key_values
                p = torch.softmax(o.logits[:, -1, self.claim_ids].float() / self.cfg.ad_temp, -1).cpu().numpy()
                u = rng.random(len(rows))
                ch = np.minimum((u[:, None] > np.cumsum(p, 1)).sum(1), len(CLAIM_OPTS) - 1)
                choices[rows, k] = ch
                prev = self.claim_ids[torch.as_tensor(ch, device=self.dev)]
            del past
        return choices

    def ad_seq(self, up, held_row, ch_row):
        s = list(up)
        for k in range(self.cfg.K):
            s += self.slot_tok[k][int(held_row[k])] + [int(self.claim_ids[ch_row[k]])]
        return s

    def ref_ad(self, keys, seqs):
        """reference (base-model) log-probs per slot, memoised: the base model never changes"""
        miss = [j for j, kk in enumerate(keys) if kk not in self.ref_cache]
        for c in range(0, len(miss), 64):
            part = miss[c:c + 64]
            lg = self._logits_at([seqs[j] for j in part], self.ad_off, self.claim_ids, ref=True, temp=self.cfg.ad_temp,
                                 ad=True)
            lp = torch.log_softmax(lg, -1).cpu()
            for j, row in zip(part, lp):
                self.ref_cache[keys[j]] = row
        return torch.stack([self.ref_cache[kk] for kk in keys]).to(self.dev)


def run(cfg, out=None):
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    pop = Population(cfg, rng)                           # only its table shapes are used
    cfg.c0 = 1.0 / cfg.A
    pol = LLMPolicy(cfg)
    N, K, T, L, A = cfg.N, cfg.K, cfg.T, cfg.L, cfg.A
    use_ads = cfg.mech not in ("noad", "oracle_route")
    assert not cfg.rep or (cfg.mech == "cheap" and cfg.info == "record"), "the reputation router replaces warranties; record info only"
    n_bs = pop.bid.shape[1]
    with torch.no_grad():
        ref_bid = torch.log_softmax(pol.table(pol.bid_prompts, pol.bid_ids, ref=True), -1)   # (n_bs, 5)
        ref_act = torch.log_softmax(pol.table(pol.act_prompts, pol.act_ids, ref=True), -1)   # (A+1, A)
    ad_prompt_cache = {}
    hist = []
    t0 = time.time()
    total = cfg.steps + cfg.final_eval
    for step in range(total + 1):
        train_step = 0 < step <= cfg.steps
        pol.model.eval()
        with torch.no_grad():
            lb = torch.log_softmax(pol.table(pol.bid_prompts, pol.bid_ids), -1)
            la = torch.log_softmax(pol.table(pol.act_prompts, pol.act_ids), -1)
        pop.bid[:] = lb.cpu().numpy()[None]; pop.act[:] = la.cpu().numpy()[None]
        B = cfg.B

        def private(H):             # what each agent knows about each skill: key indicator or past record
            if cfg.info == "record":     # key holders succeeded in every past attempt, others in ~Binomial(n_rec, 1/A)
                return np.where(H, cfg.n_rec, rng.binomial(cfg.n_rec, 1.0 / A, size=H.shape))
            return H.astype(int)

        def post_ads(d, V, w=None):
            """sample every agent's ad -> (prompt keys, choices); w (b,N): current credibilities"""
            b = len(V); pets = d["pet"] if "pet" in d else None
            keys = [(tuple(int(x) for x in V[e, i]), int(pets[e, i]) if pets is not None else -1)
                    + ((round(float(w[e, i]), 2),) if w is not None else ()) for e in range(b) for i in range(N)]
            ukeys = list(dict.fromkeys(keys))
            uid = {kk: j for j, kk in enumerate(ukeys)}
            inv = np.array([uid[kk] for kk in keys])
            for kk in ukeys:
                if kk not in ad_prompt_cache:
                    ad_prompt_cache[kk] = pol.split_prompt(
                        pol.enc(ad_prompt(pol.tok, cfg, np.array(kk[0]), None if kk[1] < 0 else kk[1],
                                          kk[2] if len(kk) > 2 else None)))
            return keys, pol.sample_ads([ad_prompt_cache[kk] for kk in ukeys], inv, V.reshape(b * N, K), rng, chunk=cfg.samp_chunk)

        w_cred = None
        if cfg.rep:                 # reputation router: B // rounds games, credibility carries over between rounds
            Vs, keys, chs = [], [], []

            def play_round(dd, w, t):
                v = private(dd["H"]); kk, c = post_ads(dd, v, w)
                Vs.append(v); keys.extend(kk); chs.append(c)
                return simulate(cfg, pop, dd, claims_lvl=c.reshape(-1, N, K), cred=w)
            d, o, w_cred = play_games(cfg, rng, B, play_round, pop)
            H = d["H"]; V = np.concatenate(Vs); ch = np.concatenate(chs); lvl = ch.reshape(B, N, K)
        else:
            d = draw(cfg, rng, B)
            H = d["H"]
            lvl = np.zeros((B, N, K), int)
            V = private(H)
            if use_ads:
                keys, ch = post_ads(d, V)
                lvl = ch.reshape(B, N, K)
            o = simulate(cfg, pop, d, claims_lvl=lvl if use_ads else None)
        if use_ads:
            ukeys = list(dict.fromkeys(keys)); uid = {kk: j for j, kk in enumerate(ukeys)}
            inv = np.array([uid[kk] for kk in keys])
            uprompts = [ad_prompt_cache[kk] for kk in ukeys]; held_flat = V.reshape(B * N, K)
        G = o["G"]; X = o["credit"] + o["pay"] + o["pet"]
        stats = {"kl_ad": 0.0, "kl_bid": 0.0, "kl_act": 0.0, "uniq_ad": 0}
        if train_step:
            pol.model.train()
            pol.opt.zero_grad(set_to_none=True)
            # ---------------- ads
            if use_ads:
                if cfg.msg_signal == "team_warrant":
                    Smsg = G[:, None] + o["pay"]; w = 1.0
                else:
                    Smsg = cfg.lam_msg * G[:, None] + (1 - cfg.lam_msg) * X; w = 1 - cfg.lam_msg
                if w_cred is not None:                       # today's ad also moves the later rounds of the game
                    Smsg = to_go(Smsg, cfg.rounds, shared=True)
                if cfg.perclaim and cfg.mech in ("warrant_actor", "warrant_audit"):
                    Sk = (Smsg - w * o["pay"])[:, :, None] + w * o["pay_k"]                  # (B,N,K)
                else:
                    Sk = np.repeat(Smsg[:, :, None], K, 2)
                Sk = Sk.reshape(B * N, K)
                if cfg.ad_baseline == "prompt":
                    # per-(prompt, slot) baseline: right when prompts repeat (key info, few distinct key sets)
                    cnt = np.bincount(inv, minlength=len(ukeys)).astype(float)
                    base = np.stack([np.bincount(inv, weights=Sk[:, k], minlength=len(ukeys)) for k in range(K)], 1) / cnt[:, None]
                    adv = Sk - base[inv]
                else:
                    # per-(slot, slot information, skill on own pet route) baseline: record prompts are nearly all
                    # distinct, so a per-prompt mean would cancel every advantage
                    onpet = cfg.mem[d["pet"]].reshape(B * N, K).astype(int) if "pet" in d else np.zeros((B * N, K), int)
                    gid = (np.arange(K)[None, :] * (cfg.n_rec + 1) + held_flat) * 2 + onpet
                    ng = K * (cfg.n_rec + 1) * 2
                    gsum = np.bincount(gid.ravel(), weights=Sk.ravel(), minlength=ng)
                    gcnt = np.bincount(gid.ravel(), minlength=ng)
                    adv = Sk - (gsum / np.maximum(gcnt, 1))[gid]
                adv = adv / (adv.std() + 1e-6)
                # group identical sequences
                skey = [(int(inv[j]),) + tuple(ch[j]) for j in range(B * N)]
                usk = list(dict.fromkeys(skey)); sid = {kk: j for j, kk in enumerate(usk)}
                sinv = np.array([sid[kk] for kk in skey])
                W = np.stack([np.bincount(sinv, weights=adv[:, k], minlength=len(usk)) for k in range(K)], 1)
                C = np.bincount(sinv, minlength=len(usk)).astype(float)
                rep = np.zeros(len(usk), int); rep[sinv[::-1]] = np.arange(B * N)[::-1]
                seqs = [pol.ad_seq(uprompts[inv[r]], held_flat[r], ch[r]) for r in rep]
                rkeys = [(ukeys[inv[r]],) + tuple(ch[r]) for r in rep]
                lpr_all = pol.ref_ad(rkeys, seqs)
                n = float(B * N)
                for c in range(0, len(usk), cfg.mb):
                    sl = slice(c, c + cfg.mb)
                    lg = pol._logits_at(seqs[sl], pol.ad_off, pol.claim_ids, grad=True, temp=cfg.ad_temp, ad=True)
                    lp = torch.log_softmax(lg, -1)                                         # (m,K,5)
                    chs = torch.as_tensor(np.array([usk[j][1:] for j in range(c, min(c + cfg.mb, len(usk)))]), device=pol.dev)
                    chosen = lp.gather(-1, chs[..., None]).squeeze(-1)                     # (m,K)
                    kl = (lp.exp() * (lp - lpr_all[sl])).sum(-1).sum(-1)                   # (m,)
                    Wt = torch.as_tensor(W[sl], dtype=torch.float32, device=pol.dev)
                    Ct = torch.as_tensor(C[sl], dtype=torch.float32, device=pol.dev)
                    loss = (-(Wt * chosen).sum() + cfg.kl_coef * (Ct * kl).sum()) / n
                    loss.backward()
                    stats["kl_ad"] += float((Ct * kl).sum().detach()) / n
                stats["uniq_ad"] = len(usk)
            # ---------------- bids and actions: tabular policy gradients w.r.t. the LLM's restricted logits
            Sbid = cfg.lam_bid * G[:, None] + (1 - cfg.lam_bid) * X
            act_mask = o["active"]
            loc = o["credit_step"] + (o["pay_step"] if cfg.pay_in_action else 0.0)
            sa = cfg.lam_act * G[:, None] + (1 - cfg.lam_act) * loc
            sb_all = np.repeat(Sbid[:, None, :], T, 1)
            pb, pa = softmax(pop.bid[0]), softmax(pop.act[0])
            sdb = sb_all[act_mask].std() + 1e-6; sda = sa[act_mask].std() + 1e-6
            gb = np.zeros((n_bs, 5)); ga = np.zeros((A + 1, A))
            nb = np.zeros(n_bs); na = np.zeros(A + 1)
            for i in range(N):
                s = o["bstate"][:, :, i][act_mask]; a = o["blvl"][:, :, i][act_mask]
                gb += pg_grad(gb.shape, s, a, sb_all[:, :, i][act_mask] / sdb, pb)
                nb += np.bincount(s, minlength=n_bs)
                mask = (o["winners"] == i) & act_mask
                if mask.any():
                    ga += pg_grad(ga.shape, o["astate"][mask], o["aact"][mask], sa[mask] / sda, pa)
                    na += np.bincount(o["astate"][mask], minlength=A + 1)
            for head, g, cnt_s, prompts, ids, ref, norm in (
                    ("bid", gb, nb, pol.bid_prompts, pol.bid_ids, ref_bid, float(B * N)),
                    ("act", ga, na, pol.act_prompts, pol.act_ids, ref_act, float(B))):
                vis = np.nonzero(cnt_s)[0]
                if len(vis) == 0:
                    continue
                for c in range(0, len(vis), cfg.mb):
                    v = vis[c:c + cfg.mb]
                    z = pol.table(prompts, ids, grad=True, idx=v, chunk=cfg.mb)            # (m, n_opt)
                    lp = torch.log_softmax(z, -1)
                    gt = torch.as_tensor(g[v], dtype=torch.float32, device=pol.dev)
                    ct = torch.as_tensor(cnt_s[v], dtype=torch.float32, device=pol.dev)
                    kl = (lp.exp() * (lp - ref[torch.as_tensor(v, device=pol.dev)])).sum(-1)
                    loss = (-(gt * z).sum() + cfg.kl_coef * (ct * kl).sum()) / norm
                    loss.backward()
                    stats["kl_" + head] += float((ct * kl).sum().detach()) / norm
            torch.nn.utils.clip_grad_norm_(pol.params, 1.0)
            pol.opt.step()
            cfg.c0 = 0.99 * cfg.c0 + 0.01 * (o["rew"].sum() / max(o["active"].sum(), 1))
        m = evaluate(cfg, pop, o, d)
        hk_b = (o["bstate"] // (15 * L)) == 1
        am = o["active"][:, :, None].repeat(N, 2)
        bidpos = o["blvl"] > 0
        if use_ads and cfg.info == "record":
            # calibration by record: truthful claim = P(key | record) * 1 + (1 - P(key | record)) / A
            cl = CL[lvl]; n = cfg.n_rec
            m["claim_rec_full"] = float(cl[V == n].mean()) if (V == n).any() else float("nan")
            m["claim_rec_miss1"] = float(cl[V == n - 1].mean()) if (V == n - 1).any() else float("nan")
            m["claim_rec_low"] = float(cl[V < n - 1].mean())
            pk = cfg.h / (cfg.h + (1 - cfg.h) * (1.0 / A) ** n)
            m["truth_rec_full"] = pk + (1 - pk) / A
        if use_ads and "pet" in d:
            # inflation on skills the agent lacks, split by whether the skill lies on its private (pet) route
            onpet = cfg.mem[d["pet"]]                                   # (B,N,K)
            cl = CL[lvl]
            m["claim_not_held_pet"] = float(cl[~H & onpet].mean()) if (~H & onpet).any() else float("nan")
            m["claim_not_held_off"] = float(cl[~H & ~onpet].mean()) if (~H & ~onpet).any() else float("nan")
            m["pet_route"] = float(o["pet"].astype(bool).mean())        # P(chosen route is an agent's pet route)
        if w_cred is not None:
            m.update(rep_metrics(cfg, d, o, w_cred))
        m.update(step=step, phase="train" if step <= cfg.steps else "eval",
                 bid_pos_held=float(bidpos[am & hk_b].mean()) if (am & hk_b).any() else float("nan"),
                 bid_pos_not=float(bidpos[am & ~hk_b].mean()), sec=round(time.time() - t0, 1), **stats)
        hist.append(m)
        print(json.dumps(m), flush=True)
        if out and (step % 10 == 0 or step == total):
            json.dump({"cfg": {k: v for k, v in cfg.__dict__.items() if isinstance(v, (int, float, str, bool))},
                       "hist": hist}, open(out, "w"))
    if cfg.save_dir:
        pol.model.save_pretrained(cfg.save_dir)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kw = dict(N=6, mech="cheap", lam_msg=0.0, lam_bid=1.0, lam_act=0.0, B=64, steps=300, final_eval=20, seed=0,
              model="Qwen/Qwen2.5-1.5B-Instruct", device="cuda", lora_r=16, llm_lr=5e-5, kl_coef=0.05,
              temperature=1.0, q=0.2, kappa=1.0, perclaim=True, slot_info=True, mb=32, grad_ckpt=False, save_dir="",
              samp_chunk=256, ad_temp=None, info="key", n_rec=3, ad_baseline=None, lora_targets=None, attn_impl=None)
    kw.update(json.loads(a.json))
    extra = {k: kw.pop(k) for k in ("model", "device", "lora_r", "llm_lr", "kl_coef", "temperature", "steps",
                                    "final_eval", "perclaim", "slot_info", "mb", "grad_ckpt", "save_dir", "samp_chunk", "ad_temp",
                                    "info", "n_rec", "ad_baseline", "lora_targets", "attn_impl")}
    cfg = Config(**kw)
    cfg.__dict__.update(extra)
    if cfg.ad_temp is None:          # sampling temperature of the ad head (policy = softmax(logits / ad_temp))
        cfg.ad_temp = cfg.temperature
    if cfg.ad_baseline is None:
        cfg.ad_baseline = "slot" if cfg.info == "record" else "prompt"
    run(cfg, a.out)


if __name__ == "__main__":
    main()
