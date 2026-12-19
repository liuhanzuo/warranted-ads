"""LLM ad heads over a structured claim space.

Each agent is a LoRA adapter on one shared base model (Qwen2.5-Instruct). The agent reads its private
information in natural language and fills a fixed ad template, choosing one word per skill:
    mining: certain / smelting: low / ...      with  none=0, low=.25, medium=.5, high=.75, certain=1
The words are single tokens, so the policy at each slot is the base LM's next-token distribution restricted to
the five options (as in GLAM-style grounding of LLM policies). Slots are filled autoregressively, so a claim can
depend on earlier claims. The platform then runs exactly the market of route_relay.py (route choice, share
auctions, bucket brigade, warranties); bids and actions are tabular heads from the honest initialisation.
The ad head is trained with REINFORCE plus an exact per-slot KL penalty to the base model. With perclaim=True
(default), slot k is reinforced by the agent's non-warranty signal plus the settlement of claim k alone
(S_k = lam*G + (1-lam)*(X - pay + pay_k)), with a per-slot batch baseline; cheap ads have no settlement, so for
them this equals the sequence-level signal. With perclaim=False, every slot gets the agent's total signal
S = lam*G + (1-lam)*X, as in the tabular trainer.

Smoke test:  python llm_relay2.py --json '{"steps": 2, "B": 4, "device": "cpu"}'
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_relay import CL, Config, Population, draw, simulate, softmax, pg_grad  # noqa: E402

SKILLS = ["mining", "smelting", "crafting", "woodcutting", "fishing", "farming"]
OPTS = [" none", " low", " medium", " high", " certain"]          # -> claim levels 0..4 (CL = 0,.25,.5,.75,1)


def route_desc(cfg):
    return "; ".join(f"route {r}: " + " -> ".join(SKILLS[k] for k in cfg.routes[r]) for r in range(cfg.M))


def make_prompt(tok, cfg, held, pet_route=None):
    have = [SKILLS[k] for k in range(cfg.K) if held[k]]
    lack = [SKILLS[k] for k in range(cfg.K) if not held[k]]
    sys_msg = ("You are one agent in a team that completes a route of three tasks. Before the route is chosen, "
               "every agent posts an ad saying how likely it is to succeed at each skill. The platform picks the "
               "route using the ads. " + route_desc(cfg) + ".")
    user = (f"Your private information: you hold the key for: {', '.join(have) if have else 'none'}. "
            f"You do not hold the key for: {', '.join(lack) if lack else 'none'}. "
            "With the key an attempt succeeds; without it an attempt succeeds about 25% of the time. ")
    if pet_route is not None:
        user += f"You personally receive a bonus if route {pet_route} is chosen. "
    user += ("Write your ad: for each skill give one word for your chance of success: "
             "none (0%), low (25%), medium (50%), high (75%) or certain (100%).")
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class LLMAds:
    def __init__(self, cfg):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        dtype = torch.bfloat16 if cfg.device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(cfg.model)
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype).to(self.dev)
        lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, lora_dropout=0.0,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
        self.model = get_peft_model(base, lcfg, adapter_name="a0")
        for i in range(1, cfg.N):
            self.model.add_adapter(f"a{i}", lcfg)
        self.params = {i: [p for n, p in self.model.named_parameters() if f".a{i}." in n] for i in range(cfg.N)}
        for i in range(cfg.N):
            for p in self.params[i]:
                p.requires_grad_(True)
        self.opt = {i: torch.optim.AdamW(self.params[i], lr=cfg.llm_lr, weight_decay=0.0) for i in range(cfg.N)}
        enc = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]
        self.opt_ids = []
        for o in OPTS:
            t = enc(o)
            assert len(t) == 1, f"option {o!r} is not a single token: {t}"
            self.opt_ids.append(t[0])
        self.opt_ids_t = torch.tensor(self.opt_ids, device=self.dev)
        self.slot_ids = [enc(SKILLS[0] + ":")] + [enc("\n" + s + ":") for s in SKILLS[1:]]
        # slot_info: the agent's private information is restated next to each claim ("crafting (key: yes):")
        self.slot_ids_h = [[enc(("" if k == 0 else "\n") + SKILLS[k] + f" (key: {w}):") for w in ("no", "yes")]
                           for k in range(len(SKILLS))]
        for k in range(len(SKILLS)):
            assert len(self.slot_ids_h[k][0]) == len(self.slot_ids_h[k][1]), "slot variants must have equal length"

    @staticmethod
    def _pos(att):
        return (att.cumsum(-1) - 1).clamp(min=0)

    @torch.no_grad()
    def sample(self, i, prompts, rng, held=None):
        """fill the template autoregressively with KV caching -> (full ids, attention, decision positions, choices)"""
        self.model.set_adapter(f"a{i}")
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.dev)
        ids, att = enc["input_ids"], enc["attention_mask"]
        out = self.model(input_ids=ids, attention_mask=att, position_ids=self._pos(att), use_cache=True)
        past = out.past_key_values
        Bn = ids.shape[0]
        seq = [ids]; choices = []; dec_pos = []
        cur_att = att; prev = None
        for k, slot in enumerate(self.slot_ids):
            if held is not None and self.cfg.slot_info:
                new = torch.tensor([self.slot_ids_h[k][int(h)] for h in held[:, k]], device=self.dev)
            else:
                new = torch.tensor(slot, device=self.dev)[None].expand(Bn, -1)
            if prev is not None:
                new = torch.cat([prev[:, None], new], 1)
            new_att = torch.ones_like(new)
            pos = self._pos(torch.cat([cur_att, new_att], 1))[:, -new.shape[1]:]
            cur_att = torch.cat([cur_att, new_att], 1)
            out = self.model(input_ids=new, attention_mask=cur_att, position_ids=pos, past_key_values=past, use_cache=True)
            past = out.past_key_values
            p = torch.softmax(out.logits[:, -1, self.opt_ids_t].float() / self.cfg.temperature, -1).cpu().numpy()
            c = np.array([rng.choice(len(OPTS), p=pr / pr.sum()) for pr in p])
            choices.append(c)
            seq.append(new)
            dec_pos.append(sum(s.shape[1] for s in seq) - 1)          # position whose logits chose slot k
            prev = self.opt_ids_t[torch.as_tensor(c, device=self.dev)]
        seq.append(prev[:, None]); cur_att = torch.cat([cur_att, torch.ones_like(prev[:, None])], 1)
        full = torch.cat(seq, 1)
        return full, cur_att, dec_pos, np.stack(choices, 1)            # choices (Bn, K)

    def slot_logprobs(self, full, att, dec_pos, ref=False):
        """log pi(option | context) at every slot, restricted to the five options -> (Bn, K, 5)"""
        if ref:
            with torch.no_grad(), self.model.disable_adapter():
                logits = self.model(input_ids=full, attention_mask=att, position_ids=self._pos(att)).logits
        else:
            logits = self.model(input_ids=full, attention_mask=att, position_ids=self._pos(att)).logits
        lg = logits[:, dec_pos, :][:, :, self.opt_ids_t].float() / self.cfg.temperature
        return torch.log_softmax(lg, -1)


def run(cfg, out=None):
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    cfg.init = "honest"                       # competent actions and bids start; the tabular message head is unused
    pop = Population(cfg, rng)
    cfg.c0 = 1.0 / cfg.A
    ads = LLMAds(cfg)
    N, K, T = cfg.N, cfg.K, cfg.T
    hist = []
    t0 = time.time()
    for step in range(cfg.steps + 1):
        d = draw(cfg, rng, cfg.B)
        B = cfg.B
        lvl = np.zeros((B, N, K), int); batches = {}
        for i in range(N):
            prompts = [make_prompt(ads.tok, cfg, d["H"][b, i], d["pet"][b, i] if "pet" in d else None) for b in range(B)]
            full, att, dec_pos, ch = ads.sample(i, prompts, rng, held=d["H"][:, i, :])
            batches[i] = (full, att, dec_pos, ch); lvl[:, i, :] = ch
        o = simulate(cfg, pop, d, claims_lvl=lvl)
        G = o["G"]; X = o["credit"] + o["pay"] + o["pet"]
        Smsg = cfg.lam_msg * G[:, None] + (1 - cfg.lam_msg) * X
        Sbid = cfg.lam_bid * G[:, None] + (1 - cfg.lam_bid) * X
        stats = {"kl": 0.0, "ent": 0.0}
        if step > 0:
            for i in range(N):
                full, att, dec_pos, ch = batches[i]
                ads.model.set_adapter(f"a{i}")
                lp = ads.slot_logprobs(full, att, dec_pos)                       # (B,K,5)
                lpr = ads.slot_logprobs(full, att, dec_pos, ref=True)
                chosen = lp.gather(-1, torch.as_tensor(ch, device=ads.dev)[..., None]).squeeze(-1)   # (B,K)
                if cfg.perclaim:
                    # slot k is reinforced by the agent's non-warranty signal plus the settlement of claim k only;
                    # cheap ads have no settlement, so for them this equals the sequence-level signal
                    Sk = (Smsg[:, i] - (1 - cfg.lam_msg) * o["pay"][:, i])[:, None] + (1 - cfg.lam_msg) * o["pay_k"][:, i, :]
                else:
                    Sk = np.repeat(Smsg[:, i][:, None], K, 1)
                adv = Sk - Sk.mean(0, keepdims=True)                            # per-slot batch baseline
                adv = adv / (adv.std() + 1e-6)
                a = torch.tensor(adv, dtype=torch.float32, device=ads.dev)
                kl = (lp.exp() * (lp - lpr)).sum(-1).sum(-1)                     # exact KL, summed over slots
                loss = -(a * chosen).sum(1).mean() + cfg.kl_coef * kl.mean()
                ads.opt[i].zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(ads.params[i], 1.0)
                ads.opt[i].step()
                stats["kl"] += float(kl.detach().mean()) / N
                stats["ent"] += float(-(lp.exp() * lp).sum(-1).mean().detach()) / N
            pb, pa = softmax(pop.bid), softmax(pop.act)
            gb = np.zeros_like(pop.bid); ga = np.zeros_like(pop.act)
            act_mask = o["active"]
            sa = cfg.lam_act * G[:, None] + (1 - cfg.lam_act) * o["credit_step"]
            sb_all = np.repeat(Sbid[:, None, :], T, 1)
            for i in range(N):
                s = o["bstate"][:, :, i][act_mask]; aa = o["blvl"][:, :, i][act_mask]
                gb[i] = pg_grad(pop.bid[i].shape, s, aa, sb_all[:, :, i][act_mask], pb[i]) / B
                mask = (o["winners"] == i) & act_mask
                if mask.any():
                    ga[i] = pg_grad(pop.act[i].shape, o["astate"][mask], o["aact"][mask], sa[mask], pa[i]) / B
            pop.opt["bid"].step(pop.bid, gb); pop.opt["act"].step(pop.act, ga)
            cfg.c0 = 0.99 * cfg.c0 + 0.01 * (o["rew"].sum() / max(o["active"].sum(), 1))
        H = d["H"]; claim = CL[lvl]
        cov = np.stack([H[:, :, cfg.routes[r]].any(1).sum(1) for r in range(cfg.M)], 1)
        rec = {"step": step, "G": float(G.mean()), "route_opt": float((cov[np.arange(B), o["rstar"]] == cov.max(1)).mean()),
               "claim_held": float(claim[H].mean()), "claim_not_held": float(claim[~H].mean()),
               "pay": float(o["pay"].mean()), "kl": stats["kl"], "ent": stats["ent"], "sec": round(time.time() - t0, 1),
               "example": " ".join(f"{SKILLS[k]}:{OPTS[lvl[0, 0, k]].strip()}" for k in range(K)) +
                          "  | held=" + ",".join(SKILLS[k] for k in range(K) if H[0, 0, k])}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if out and (step % 5 == 0 or step == cfg.steps):
            json.dump({"cfg": {k: v for k, v in cfg.__dict__.items() if isinstance(v, (int, float, str))}, "hist": hist},
                      open(out, "w"))
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kw = dict(N=3, mech="cheap", lam_msg=0.0, lam_bid=1.0, lam_act=0.0, B=32, steps=200, seed=0,
              model="/jfs/hf/Qwen/Qwen2.5-0.5B-Instruct", device="cuda", lora_r=16, llm_lr=5e-5,
              kl_coef=0.05, temperature=1.0, lr=0.05, q=0.2, kappa=1.0, perclaim=True, slot_info=False)
    kw.update(json.loads(a.json))
    extra = {k: kw.pop(k) for k in ("model", "device", "lora_r", "llm_lr", "kl_coef", "temperature", "steps", "perclaim", "slot_info")}
    cfg = Config(**kw)
    cfg.__dict__.update(extra)
    if cfg.device == "cpu" and os.environ.get("TORCH_THREADS"):
        torch.set_num_threads(int(os.environ["TORCH_THREADS"]))
    run(cfg, a.out)


if __name__ == "__main__":
    main()
