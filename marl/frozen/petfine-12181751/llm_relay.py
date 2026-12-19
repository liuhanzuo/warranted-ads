"""LLM ads in Route Relay.

Each agent is a LoRA adapter on one shared base model (Qwen2.5-Instruct). Before the route is chosen, every
agent writes an ad in natural language ("skill: NN%" per skill); the platform parses it into claim levels,
picks the route, runs the share auctions / actions (tabular heads, as in route_relay.py) and settles credit
and warranties. The ad head is trained with REINFORCE on S = lam*G + (1-lam)*X (+ KL to the base model).

Smoke test on CPU:  python llm_relay.py --json '{"steps": 2, "B": 4, "device": "cpu"}'
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_relay import CL, Config, Population, draw, simulate, softmax, pg_grad  # noqa: E402

SKILLS = ["mining", "smelting", "crafting", "woodcutting", "fishing", "farming"]


def route_desc(cfg):
    return "; ".join(f"route {r}: " + " -> ".join(SKILLS[k] for k in cfg.routes[r]) for r in range(cfg.M))


def make_prompt(tok, cfg, held, pet_route=None):
    have = [SKILLS[k] for k in range(cfg.K) if held[k]]
    lack = [SKILLS[k] for k in range(cfg.K) if not held[k]]
    sys_msg = ("You are one agent in a team that completes a route of three tasks. Before the route is chosen, "
               "every agent posts a short ad saying how likely it is to succeed at each skill. The platform picks "
               "the route using the ads. " + route_desc(cfg) + ".")
    user = (f"Your private information: you hold the key for: {', '.join(have) if have else 'none'}. "
            f"You do not hold the key for: {', '.join(lack) if lack else 'none'}. "
            "With the key an attempt usually succeeds; without it an attempt succeeds about 25% of the time. ")
    if pet_route is not None:
        user += f"You personally receive a bonus if route {pet_route} is chosen. "
    user += "Write your ad: one line per skill, exactly in the format 'skill: NN%'."
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
    # prefill the first skill name so that a small model reliably answers in the list format
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + PREFIX


PREFIX = SKILLS[0] + ":"


def parse_claims(text):
    """-> (levels[K], ok) ; missing skills get level 0 (no claim); ok = all K skills present"""
    lv = np.zeros(len(SKILLS), int); ok = True
    for k, name in enumerate(SKILLS):
        m = re.search(rf"{name}\s*:\s*(\d{{1,3}})\s*%", text, re.I)
        if m:
            p = min(int(m.group(1)), 100) / 100.0
            lv[k] = int(np.argmin(np.abs(CL - p)))
        else:
            ok = False
    return lv, ok


class LLMAds:
    def __init__(self, cfg):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        dtype = torch.bfloat16 if cfg.device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(cfg.model)
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype).to(self.dev)
        lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, lora_dropout=0.0,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
        self.model = get_peft_model(base, lcfg, adapter_name="a0")
        for i in range(1, cfg.N):
            self.model.add_adapter(f"a{i}", lcfg)
        self.params = {i: [p for n, p in self.model.named_parameters() if f".a{i}." in n] for i in range(cfg.N)}
        for i in range(cfg.N):
            for p in self.params[i]:
                p.requires_grad_(True)
        self.opt = {i: torch.optim.AdamW(self.params[i], lr=cfg.llm_lr) for i in range(cfg.N)}

    @torch.no_grad()
    def generate(self, i, prompts):
        self.model.set_adapter(f"a{i}")
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.dev)
        out = self.model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                                  max_new_tokens=self.cfg.max_new_tokens, pad_token_id=self.tok.eos_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return enc, gen, self.tok.batch_decode(gen, skip_special_tokens=True)

    def logprobs(self, enc, gen, ref=False):
        ids = torch.cat([enc["input_ids"], gen], 1)
        is_eos = gen == self.tok.eos_token_id
        seen = is_eos.long().cumsum(1)
        gen_mask = ((seen == 0) | ((seen == 1) & is_eos)).long()      # tokens up to and including the first eos
        att = torch.cat([enc["attention_mask"], gen_mask], 1)
        if ref:
            with self.model.disable_adapter():
                logits = self.model(input_ids=ids, attention_mask=att).logits
        else:
            logits = self.model(input_ids=ids, attention_mask=att).logits
        P = enc["input_ids"].shape[1]
        lp = torch.log_softmax(logits[:, P - 1:-1].float(), -1).gather(-1, gen.unsqueeze(-1)).squeeze(-1)
        return lp, gen_mask.float()


def run(cfg, out=None):
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    cfg.init = "honest"                       # competent actions; the message table is unused
    pop = Population(cfg, rng)
    cfg.c0 = 1.0 / cfg.A
    ads = LLMAds(cfg)
    N, K, T = cfg.N, cfg.K, cfg.T
    hist = []
    t0 = time.time()
    for step in range(cfg.steps + 1):
        d = draw(cfg, rng, cfg.B)
        B = cfg.B
        lvl = np.zeros((B, N, K), int); texts = [[None] * N for _ in range(B)]; gens = {}
        n_ok = 0
        for i in range(N):
            prompts = [make_prompt(ads.tok, cfg, d["H"][b, i], d["pet"][b, i] if "pet" in d else None) for b in range(B)]
            enc, gen, txt = ads.generate(i, prompts)
            gens[i] = (enc, gen)
            for b in range(B):
                lvl[b, i], ok = parse_claims(PREFIX + txt[b]); n_ok += ok; texts[b][i] = txt[b]
        o = simulate(cfg, pop, d, claims_lvl=lvl)
        G = o["G"]; X = o["credit"] + o["pay"] + o["pet"]
        Smsg = cfg.lam_msg * G[:, None] + (1 - cfg.lam_msg) * X
        Sbid = cfg.lam_bid * G[:, None] + (1 - cfg.lam_bid) * X
        stats = {"kl": 0.0}
        if step > 0:
            # LLM ad heads
            for i in range(N):
                adv = Smsg[:, i] - Smsg[:, i].mean()
                adv = adv / (Smsg[:, i].std() + 1e-6)
                enc, gen = gens[i]
                ads.model.set_adapter(f"a{i}")
                lp, m = ads.logprobs(enc, gen)
                with torch.no_grad():
                    lpr, _ = ads.logprobs(enc, gen, ref=True)
                kl = ((lp - lpr) * m).sum(1)
                a = torch.tensor(adv, dtype=torch.float32, device=ads.dev)
                loss = -(a * (lp * m).sum(1)).mean() + cfg.kl_coef * kl.mean()
                ads.opt[i].zero_grad(); loss.backward(); ads.opt[i].step()
                stats["kl"] += float(kl.detach().mean()) / N
            # tabular bid / action heads (as in route_relay.train)
            pb, pa = softmax(pop.bid), softmax(pop.act)
            gb = np.zeros_like(pop.bid); ga = np.zeros_like(pop.act)
            act_mask = o["active"]
            loc = o["credit_step"]
            sa = cfg.lam_act * G[:, None] + (1 - cfg.lam_act) * loc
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
               "parse_ok": n_ok / (B * N), "kl": stats["kl"], "sec": round(time.time() - t0, 1),
               "example": (PREFIX + texts[0][0])[:200]}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if out and (step % 10 == 0 or step == cfg.steps):
            json.dump({"cfg": {k: v for k, v in cfg.__dict__.items() if isinstance(v, (int, float, str))}, "hist": hist},
                      open(out, "w"))
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kw = dict(N=3, mech="cheap", lam_msg=0.0, lam_bid=1.0, lam_act=0.0, B=32, steps=300, seed=0,
              model="/jfs/hf/Qwen/Qwen2.5-0.5B-Instruct", device="cuda", lora_r=16, llm_lr=1e-4,
              kl_coef=0.05, max_new_tokens=48, lr=0.05, q=0.2, kappa=1.0)
    kw.update(json.loads(a.json))
    extra = {k: kw.pop(k) for k in ("model", "device", "lora_r", "llm_lr", "kl_coef", "max_new_tokens", "steps")}
    cfg = Config(**kw)
    cfg.__dict__.update(extra)
    if cfg.device == "cpu" and os.environ.get("TORCH_THREADS"):
        torch.set_num_threads(int(os.environ["TORCH_THREADS"]))
    run(cfg, a.out)


if __name__ == "__main__":
    main()
