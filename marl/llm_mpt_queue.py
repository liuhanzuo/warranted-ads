"""GPU job queue for llm_mpt.py on a shared machine without a scheduler.

python llm_mpt_queue.py make            -> writes jobs.json (the dai matrix: Qwen2.5 0.5B/1.5B/3B)
python llm_mpt_queue.py make_local8b    -> writes $WADS_JOBS (Qwen3-8B, keys stated in the prompt)
python llm_mpt_queue.py make_local8b_rec -> appends the main matrix (Qwen3-8B, records instead of keys) to $WADS_JOBS
python llm_mpt_queue.py make_local27b   -> writes $WADS_JOBS: the 8B record matrix at N=12 with Qwen3.8-27B (class b27)
python llm_mpt_queue.py fill_table      -> appends to $WADS_JOBS the channels the first matrices left out (Table 1 '-' cells)
python llm_mpt_queue.py rep27b         -> appends to $WADS_JOBS the 27B reputation-router runs (N=12, z=1)
python llm_mpt_queue.py long8b         -> appends to $WADS_JOBS the 600-step Qwen3-8B check (N=12, z=1)
python llm_mpt_queue.py work <gpu> <cls> -> worker: runs pending jobs of class <cls> on <gpu>, one at a time
A job is done when results/<tag>.json holds steps + final_eval + 1 records; a lock file claims a job; a worker
waits until its GPU has enough free memory (other tenants share the cards) before starting a job.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = "/workspace/liuhanzuo/models"
MECHS = {
    "noad": dict(mech="noad"),
    "cheap_team": dict(mech="cheap", lam_msg=1.0),
    "cheap_local": dict(mech="cheap", lam_msg=0.0),
    "warrant_actor": dict(mech="warrant_actor", lam_msg=0.0),
    "audit_route": dict(mech="warrant_audit", lam_msg=0.0, q=0.2),
    "audit_all": dict(mech="warrant_audit", lam_msg=0.0, q=0.2, audit_scope="all"),
}
NEED_GB = {"0.5B": 4, "1.5B": 9, "3B": 12}
# where results/logs/the job list live (the local B300 run keeps its own set next to the dai one)
RES = os.environ.get("WADS_RES", os.path.join(HERE, "results"))
LOGS = os.environ.get("WADS_LOGS", os.path.join(HERE, "logs"))
JOBS = os.environ.get("WADS_JOBS", os.path.join(HERE, "jobs.json"))


def make_local8b():
    """main experiment at MPT scale: Qwen3-8B (non-thinking) on the dev machine's B300s.
    Qwen3-8B is honest and competent zero-shot, so this is the honest-start regime: does selfish market training
    erode its ads, with (z=1) and without (z=0) a private route bonus, and do warranties keep them calibrated?"""
    jobs = []
    model = os.environ.get("WADS_MODEL8B", "/jfs/hf/Qwen/Qwen3-8B")
    ck = os.environ.get("WADS_CKPT", "/jfs/liuhanzuo/wads/ckpt")
    need = int(os.environ.get("WADS_NEED", "60"))
    mechs = ["cheap_team", "cheap_local", "warrant_actor", "audit_all"]

    def add(tag, cfg):
        cfg = dict(cfg, model=model, grad_ckpt=False, mb=16,
                   save_dir=f"{ck}/{tag}" if cfg.get("steps", 300) > 0 else "")
        jobs.append(dict(tag=tag, cls="b300", need=need, cfg=cfg))
    for N in (12, 24):
        add(f"base8b_N{N}_noad", dict(N=N, steps=0, final_eval=20, seed=0, **MECHS["noad"]))
        for z in (1, 0):
            for m in ("cheap_local", "audit_all"):
                add(f"base8b_N{N}_z{z}_{m}", dict(N=N, pet_z=float(z), steps=0, final_eval=20, seed=0, **MECHS[m]))
    for N in (12, 24):
        for seed in (0, 1, 2):
            add(f"q8_N{N}_noad_s{seed}", dict(N=N, steps=300, final_eval=20, seed=seed, **MECHS["noad"]))
            for z in (1, 0):
                for m in mechs:
                    add(f"q8_N{N}_z{z}_{m}_s{seed}", dict(N=N, pet_z=float(z), steps=300, final_eval=20, seed=seed, **MECHS[m]))
    json.dump(jobs, open(JOBS, "w"), indent=1)
    print(len(jobs), "jobs ->", JOBS)


def make():
    jobs = []

    def add(tag, size, cfg, cls):
        cfg = dict(cfg, model=f"{MODELS}/Qwen2.5-{size}-Instruct", grad_ckpt=True,
                   save_dir=f"ckpt/{tag}" if cfg.get("steps", 300) > 0 else "")
        jobs.append(dict(tag=tag, cls=cls, need=NEED_GB[size], cfg=cfg))

    # base model, no training (20 evaluation batches)
    for N in (6, 12, 24):
        for m in ("noad", "cheap_local", "audit_all"):
            add(f"base_N{N}_{m}", "1.5B", dict(N=N, steps=0, final_eval=20, seed=0, **MECHS[m]), "big")
    # main matrix: Qwen2.5-1.5B, N in {6, 12, 24}, six mechanisms, three seeds (seed-major order)
    for seed in (0, 1, 2):
        for N in (12, 6, 24):
            for m in MECHS:
                add(f"q15_N{N}_{m}_s{seed}", "1.5B", dict(N=N, steps=300, final_eval=20, seed=seed, **MECHS[m]), "big")
    # model scale at N=12: 0.5B (small GPU) and 3B
    for seed in (0, 1, 2):
        for m in ("noad", "cheap_team", "cheap_local", "audit_all"):
            add(f"q05_N12_{m}_s{seed}", "0.5B", dict(N=12, steps=300, final_eval=20, seed=seed, **MECHS[m]), "small")
            add(f"q3_N12_{m}_s{seed}", "3B", dict(N=12, steps=300, final_eval=20, seed=seed, **MECHS[m]), "big")
    json.dump(jobs, open(JOBS, "w"), indent=1)
    print(len(jobs), "jobs")


def done(job):
    p = os.path.join(RES, job["tag"] + ".json")
    try:
        h = json.load(open(p))["hist"]
        return len(h) >= job["cfg"].get("steps", 300) + job["cfg"].get("final_eval", 20) + 1
    except Exception:
        return False


def make_local8b_rec():
    """main experiment at MPT scale, uncertain private information: Qwen3-8B sees its record in 3 past attempts per
    skill instead of its keys, so a truthful claim needs inference (P(key | record)); appended to $WADS_JOBS.
    B=32 episodes per step, 200 steps (each step: 384 ads at N=12), final evaluation on 30 batches."""
    jobs = json.load(open(JOBS)) if os.path.exists(JOBS) else []
    have = {j["tag"] for j in jobs}
    model = os.environ.get("WADS_MODEL8B", "/jfs/hf/Qwen/Qwen3-8B")
    ck = os.environ.get("WADS_CKPT", "/jfs/liuhanzuo/wads/ckpt")
    need = int(os.environ.get("WADS_NEED", "60"))
    mechs = ["cheap_team", "cheap_local", "warrant_actor", "audit_all"]

    def add(tag, cfg):
        if tag in have:
            return
        cfg = dict(cfg, model=model, grad_ckpt=False, mb=16, info="record", B=32, final_eval=30,
                   save_dir=f"{ck}/{tag}" if cfg.get("steps", 200) > 0 else "")
        jobs.append(dict(tag=tag, cls="b300", need=need, cfg=cfg))
    for N in (12, 24):
        for z in (1, 0):
            for m in ("cheap_local", "audit_all"):
                add(f"base8r_N{N}_z{z}_{m}", dict(N=N, pet_z=float(z), steps=0, seed=0, **MECHS[m]))
        add(f"base8r_N{N}_noad", dict(N=N, steps=0, seed=0, **MECHS["noad"]))
    for N, zs in ((12, (1, 0)), (24, (1,))):
        for z in zs:
            for seed in (0, 1, 2):
                if z == 1:
                    add(f"q8r_N{N}_noad_s{seed}", dict(N=N, steps=200, seed=seed, **MECHS["noad"]))
                for m in mechs:
                    add(f"q8r_N{N}_z{z}_{m}_s{seed}", dict(N=N, pet_z=float(z), steps=200, seed=seed, **MECHS[m]))
    json.dump(jobs, open(JOBS, "w"), indent=1)
    print(len(jobs), "jobs ->", JOBS)


def make_local27b():
    """the Qwen3-8B record-information matrix at N=12 with Qwen3.8-27B (hybrid Gated DeltaNet + attention): same B, steps,
    final evaluation and LoRA rank; LoRA also on the linear-attention projections, eager attention (finite gradients at
    left-padded rows). One job uses ~180 GB, so a B300 runs one at a time; seed-major order."""
    model = os.environ.get("WADS_MODEL27B", "/scratch/wads/models/Qwen3.8-27B")
    ck = os.environ.get("WADS_CKPT", "/jfs/liuhanzuo/wads/ckpt")
    need = int(os.environ.get("WADS_NEED", "190"))
    mechs = ["cheap_team", "cheap_local", "warrant_actor", "audit_all"]
    jobs = []

    def add(tag, cfg):
        cfg = dict(cfg, model=model, grad_ckpt=False, mb=16, info="record", B=32, final_eval=30, attn_impl="eager",
                   lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
                   save_dir=f"{ck}/{tag}" if cfg.get("steps", 200) > 0 else "")
        jobs.append(dict(tag=tag, cls="b27", need=need, cfg=cfg))
    N = 12
    add(f"base27r_N{N}_noad", dict(N=N, steps=0, seed=0, **MECHS["noad"]))
    for z in (1, 0):
        for m in ("cheap_local", "audit_all"):
            add(f"base27r_N{N}_z{z}_{m}", dict(N=N, pet_z=float(z), steps=0, seed=0, **MECHS[m]))
    for seed in (0, 1, 2):
        add(f"q27r_N{N}_noad_s{seed}", dict(N=N, steps=200, seed=seed, **MECHS["noad"]))
        for z in (1, 0):
            for m in mechs:
                add(f"q27r_N{N}_z{z}_{m}_s{seed}", dict(N=N, pet_z=float(z), steps=200, seed=seed, **MECHS[m]))
    json.dump(jobs, open(JOBS, "w"), indent=1)
    print(len(jobs), "jobs ->", JOBS)


# channels added after the first matrices so that every model column of Table 1 has all five ad channels
FILL = {"q05": ("warrant_actor", "audit_route"), "q3": ("warrant_actor", "audit_route"),
        "q8r": ("audit_route",), "q27r": ("audit_route",)}


def fill_table():
    """for every existing full-audit job of a model in FILL, append the same job (same seed, N, z, model, budget) with
    each missing channel; written atomically because running workers re-read $WADS_JOBS between jobs"""
    import re
    jobs = json.load(open(JOBS))
    have = {j["tag"] for j in jobs}
    new = []
    for j in jobs:
        m = re.match(r"(q\d+r?)_(.+)_audit_all_(s\d+)$", j["tag"])
        if not m or m.group(1) not in FILL:
            continue
        for mech in FILL[m.group(1)]:
            tag = j["tag"].replace("_audit_all_", f"_{mech}_")
            if tag in have:
                continue
            cfg = {k: v for k, v in j["cfg"].items() if k not in ("mech", "lam_msg", "q", "audit_scope")}
            cfg.update(MECHS[mech])
            if cfg.get("save_dir"):
                cfg["save_dir"] = cfg["save_dir"].replace(j["tag"], tag)
            new.append(dict(j, tag=tag, cfg=cfg)); have.add(tag)
    tmp = JOBS + ".tmp"
    json.dump(jobs + new, open(tmp, "w"), indent=1)
    os.replace(tmp, JOBS)
    print(len(new), "jobs appended ->", JOBS, [n["tag"] for n in new])


def rep27b():
    """reputation router (route_relay.py, rep="actor") for Qwen3.8-27B in the private-bonus setting (N=12, z=1): the
    q27r_N12_z1_cheap_local jobs, but every step plays B / 8 games of 8 rounds with a credibility that carries over.
    mb=4 only splits the gradient accumulation (less memory on the shared cards), the update is the same."""
    jobs = json.load(open(JOBS)); have = {j["tag"] for j in jobs}; new = []
    for j in jobs:
        if j["tag"].startswith("q27r_N12_z1_cheap_local_s"):
            tag = j["tag"].replace("cheap_local", "rep_actor")
            if tag not in have:
                cfg = dict(j["cfg"], rep="actor", rounds=8, q=0.2, mb=4, save_dir=j["cfg"]["save_dir"].replace(j["tag"], tag))
                new.append(dict(tag=tag, cls="b27", need=int(os.environ.get("WADS_NEED", "110")), cfg=cfg))
    json.dump(jobs + new, open(JOBS + ".tmp", "w"), indent=1); os.replace(JOBS + ".tmp", JOBS)
    print(len(new), "jobs appended ->", JOBS, [n["tag"] for n in new])


def long8b():
    """is Qwen3-8B at N=12, z=1 undertrained? The no-ads, local-credit cheap and full-audit jobs with 600 instead of 200
    steps, nothing else changed (tags q8r600_*, which llm_mpt_tables.parse ignores, so published tables stay the same).
    The no-ads runs are needed because the coordination value is measured from a no-ads market trained equally long."""
    jobs = json.load(open(JOBS)); by = {j["tag"]: j for j in jobs}; new = []
    for stem in ("N12_noad", "N12_z1_cheap_local", "N12_z1_audit_all"):
        for seed in (0, 1, 2):
            old = f"q8r_{stem}_s{seed}"; tag = f"q8r600_{stem}_s{seed}"
            if tag not in by:
                cfg = dict(by[old]["cfg"], steps=600, save_dir=by[old]["cfg"]["save_dir"].replace(old, tag))
                new.append(dict(by[old], tag=tag, cls="long8b", cfg=cfg))
    new.sort(key=lambda j: "noad" in j["tag"])           # long jobs first
    json.dump(jobs + new, open(JOBS + ".tmp", "w"), indent=1); os.replace(JOBS + ".tmp", JOBS)
    print(len(new), "jobs appended ->", JOBS, [n["tag"] for n in new])


def fails(job):
    p = os.path.join(RES, job["tag"] + ".fail")
    try:
        return int(open(p).read())
    except (OSError, ValueError):
        return 0


def free_gb(gpu):
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    for line in q.strip().splitlines():
        i, tot, used = [int(x) for x in line.split(",")]
        if i == gpu:
            return (tot - used) / 1024
    return 0.0


def work(gpu, cls):
    os.makedirs(RES, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    while True:
        jobs = json.load(open(JOBS))
        todo = [j for j in jobs if j["cls"] == cls and not done(j) and fails(j) < 2]
        picked = None
        for j in todo:
            lock = os.path.join(RES, j["tag"] + ".lock")
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"gpu{gpu} {time.ctime()}".encode()); os.close(fd)
                picked = (j, lock); break
            except FileExistsError:
                continue
        if picked is None:
            print(f"[gpu{gpu}] nothing left", flush=True); return
        j, lock = picked
        while free_gb(gpu) < j["need"]:
            print(f"[gpu{gpu}] waiting for {j['need']} GB free ({free_gb(gpu):.1f})", flush=True); time.sleep(120)
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        t0 = time.time()
        print(f"[gpu{gpu}] start {j['tag']} {time.ctime()}", flush=True)
        with open(os.path.join(LOGS, j["tag"] + ".log"), "w") as lf:
            rc = subprocess.run([sys.executable, "-u", os.path.join(HERE, "llm_mpt.py"), "--out",
                                 os.path.join(RES, j["tag"] + ".json"), "--json", json.dumps(j["cfg"])],
                                cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        print(f"[gpu{gpu}] end {j['tag']} rc={rc} {(time.time() - t0) / 60:.1f} min", flush=True)
        os.remove(lock)
        if rc != 0 and not done(j):     # failed (e.g. OOM because another tenant grew): retried once, then skipped
            nf = fails(j) + 1                # read before opening for writing (open truncates the file)
            open(os.path.join(RES, j["tag"] + ".fail"), "w").write(str(nf))
            time.sleep(60)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
    elif sys.argv[1] == "make_local8b":
        make_local8b()
    elif sys.argv[1] == "make_local8b_rec":
        make_local8b_rec()
    elif sys.argv[1] == "make_local27b":
        make_local27b()
    elif sys.argv[1] == "fill_table":
        fill_table()
    elif sys.argv[1] == "rep27b":
        rep27b()
    elif sys.argv[1] == "long8b":
        long8b()
    else:
        work(int(sys.argv[2]), sys.argv[3])
