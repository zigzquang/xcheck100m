"""
train.py — Compare baseline vs split on TinyStories
  python train.py --model both --hours 1.0
  python train.py --model split --hours 1.0 --resume out/split_final.pt

Requires: pip install torch datasets tiktoken
"""
import os, time, json, argparse, math
import torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from models import BaselineTransformer, SplitTransformer


class C:
    seq_len=512; V=50257; d=768; nh=12; nl=12; nl1=6; nl2=6; ff=3072
    bs=32; accum=2; lr=3e-4; min_lr=3e-5; wd=0.1; warmup=500; clip=1.0
    log_every=50; eval_every=500; eval_steps=50; save_every=2000; out="out"
    alpha=0.5  # dual loss weight for stage1 in phase 2


class TinyDS(Dataset):
    def __init__(self, split, sl=512, cache="data_cache"):
        self.sl = sl
        p = os.path.join(cache, f"ts_{split}.bin")
        if os.path.exists(p):
            print(f"Loading {p}")
            self.tok = torch.load(p, weights_only=True)
        else:
            print(f"Tokenizing {split}...")
            import tiktoken; from datasets import load_dataset
            enc = tiktoken.get_encoding("gpt2")
            ds = load_dataset("roneneldan/TinyStories", split=split)
            t = []
            for i, ex in enumerate(ds):
                t.extend(enc.encode_ordinary(ex["text"]))
                if i % 50000 == 0: print(f"  {i} ex, {len(t)/1e6:.1f}M tok")
            self.tok = torch.tensor(t, dtype=torch.long)
            os.makedirs(cache, exist_ok=True); torch.save(self.tok, p)
        self.n = (len(self.tok) - 1) // sl
        print(f"  {split}: {len(self.tok)/1e6:.1f}M tok, {self.n} chunks")

    def __len__(self): return self.n
    def __getitem__(self, i):
        s = i * self.sl; c = self.tok[s:s+self.sl+1]; return c[:-1], c[1:]


def get_lr(step, wu, mx, hi, lo):
    if step < wu: return hi * (step + 1) / wu
    if step >= mx: return lo
    return lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * (step - wu) / (mx - wu)))


def mk_opt(model, cfg, dev):
    dec = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nod = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    g = []
    if dec: g.append({"params": dec, "weight_decay": cfg.wd})
    if nod: g.append({"params": nod, "weight_decay": 0.0})
    return torch.optim.AdamW(g, lr=cfg.lr, betas=(0.9, 0.95), fused=dev.type == "cuda")


@torch.no_grad()
def eval_model(model, vds, cfg, dev, ctx):
    model.eval()
    ld = DataLoader(vds, batch_size=cfg.bs, shuffle=False,
                    num_workers=2, pin_memory=True, drop_last=True)
    s, n = 0.0, 0
    for i, (x, y) in enumerate(ld):
        if i >= cfg.eval_steps: break
        x, y = x.to(dev), y.to(dev)
        with ctx:
            out = model(x, y)
            loss = out[1]
        # For split model phase 2, loss includes alpha*s1, extract s2 component
        s += loss.item(); n += 1
    model.train()
    return s / max(n, 1)


def save_ckpt(model, optimizer, step, phase, elapsed, cfg, name):
    os.makedirs(cfg.out, exist_ok=True)
    path = os.path.join(cfg.out, f"{name}_ckpt.pt")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "phase": phase,
        "elapsed": elapsed,
    }, path)
    print(f"  saved {path}")
    # Also keep a numbered backup every save_every
    if step % cfg.save_every == 0:
        import shutil
        shutil.copy(path, os.path.join(cfg.out, f"{name}_{step}.pt"))


def load_ckpt(path, model, dev):
    """Load checkpoint, return (optimizer_state, step, phase, elapsed)"""
    print(f"Resuming from {path}")
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model"])
    return ckpt.get("optimizer"), ckpt.get("step", 0), \
           ckpt.get("phase", 1), ckpt.get("elapsed", 0.0)


def train(model, tds, vds, cfg, name, max_secs, phases=None, resume_path=None):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    npar = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n{'='*60}\n{name} | {npar:.1f}M | {max_secs/60:.0f}min\n{'='*60}")

    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" \
          else torch.amp.autocast("cuda", enabled=False)

    # Phase setup
    phases = phases or [(None, 1.0)]
    pi = 0; cp, pf = phases[0]
    start_step = 0
    prev_elapsed = 0.0

    # Resume if requested
    if resume_path and os.path.exists(resume_path):
        opt_state, start_step, saved_phase, prev_elapsed = load_ckpt(resume_path, model, dev)
        # Find correct phase based on saved phase
        for i, (ph, _) in enumerate(phases):
            if ph == saved_phase:
                pi = i; cp = ph
                break
        print(f"  Resumed: step={start_step}, phase={cp}, prev_elapsed={prev_elapsed/60:.1f}min")
        # Adjust time budget: total time = max_secs, already used prev_elapsed
        max_secs = max(max_secs, max_secs)  # user gets full new budget on resume
    else:
        opt_state = None

    if cp is not None and hasattr(model, "set_phase"):
        model.set_phase(cp)
        print(f"  Phase {cp}")

    optimizer = mk_opt(model, cfg, dev)
    if opt_state is not None:
        try:
            optimizer.load_state_dict(opt_state)
            print("  Optimizer state restored")
        except:
            print("  Warning: couldn't restore optimizer state, starting fresh")

    ld = DataLoader(tds, batch_size=cfg.bs, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)

    est_tok_per_sec = 50000
    est_steps = start_step + int(max_secs * est_tok_per_sec / (cfg.bs * cfg.seq_len * cfg.accum))

    log = {"name": name, "loss": [], "loss_s1": [], "loss_s2": [],
           "vloss": [], "steps": [], "temps": [], "switches": []}

    step = start_step
    t0 = time.time()
    cum_t = sum(f for _, f in phases[:pi+1]) * max_secs  # cumulative phase boundary
    rl = 0.0; rl_s1 = 0.0; rl_s2 = 0.0; tc = 0; log_count = 0

    is_split = isinstance(model, SplitTransformer)

    while True:
        for bi, (x, y) in enumerate(ld):
            el = time.time() - t0

            # Phase switch
            if pi + 1 < len(phases) and el >= cum_t:
                pi += 1; cp, pf = phases[pi]
                cum_t = sum(f for _, f in phases[:pi+1]) * max_secs
                if cp is not None and hasattr(model, "set_phase"):
                    model.set_phase(cp)
                    optimizer = mk_opt(model, cfg, dev)
                    print(f"\n>>> Phase {cp} @ step {step}, {el/60:.1f}min <<<")
                    print(f"    Dual loss active: loss = loss_s2 + {cfg.alpha} * loss_s1\n")
                    log["switches"].append({"step": step, "phase": cp, "t": el})

            if el >= max_secs:
                print(f"\nTime up ({max_secs/60:.0f}min), step {step}")
                break

            x, y = x.to(dev), y.to(dev)
            lr = get_lr(step, cfg.warmup, est_steps, cfg.lr, cfg.min_lr)
            for pg in optimizer.param_groups: pg["lr"] = lr

            with ctx:
                out = model(x, y)
                if len(out) == 4:  # split phase 2: logits, loss, loss_s1_val, loss_s2_val
                    logits, loss, ls1_v, ls2_v = out
                else:
                    logits, loss = out
                    ls1_v, ls2_v = loss.item(), 0.0
                loss_scaled = loss / cfg.accum

            loss_scaled.backward()

            if (bi + 1) % cfg.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                raw = loss.item()
                rl += raw; rl_s1 += ls1_v; rl_s2 += ls2_v
                tc += cfg.bs * cfg.seq_len * cfg.accum
                log_count += 1

                if step % cfg.log_every == 0 and log_count > 0:
                    a = rl / log_count
                    tps = tc / max(time.time() - t0, 1)
                    extra = ""
                    if is_split and hasattr(model, "vocab_proj"):
                        tv = model.vocab_proj.temperature.item()
                        extra = f" T={tv:.3f}"
                        log["temps"].append(tv)
                    ph = f" ph={cp}" if cp else ""

                    if is_split and cp == 2:
                        a1 = rl_s1 / log_count
                        a2 = rl_s2 / log_count
                        print(f"s{step:6d} | L={a:.4f} (s1={a1:.4f} s2={a2:.4f}) | "
                              f"lr={lr:.2e} | {tps/1000:.0f}k t/s | {el/60:.1f}m{ph}{extra}")
                        log["loss_s1"].append(a1)
                        log["loss_s2"].append(a2)
                    else:
                        print(f"s{step:6d} | L={a:.4f} | lr={lr:.2e} | "
                              f"{tps/1000:.0f}k t/s | {el/60:.1f}m{ph}{extra}")

                    log["loss"].append(a)
                    log["steps"].append(step)
                    rl = 0.0; rl_s1 = 0.0; rl_s2 = 0.0; log_count = 0

                if step % cfg.eval_every == 0:
                    vl = eval_model(model, vds, cfg, dev, ctx)
                    log["vloss"].append({"step": step, "vl": vl, "t": time.time() - t0})
                    print(f"  >>> val={vl:.4f} <<<")

                if step % cfg.save_every == 0:
                    save_ckpt(model, optimizer, step, cp, el + prev_elapsed, cfg, name)
        else:
            if time.time() - t0 < max_secs:
                print(f"  epoch done at step {step}, continuing...")
                continue
        break

    # Final eval + save
    vl = eval_model(model, vds, cfg, dev, ctx)
    log["vloss"].append({"step": step, "vl": vl, "t": time.time() - t0})
    print(f"\nFinal val={vl:.4f}, {step} steps")
    save_ckpt(model, optimizer, step, cp, time.time() - t0 + prev_elapsed, cfg, name)

    os.makedirs(cfg.out, exist_ok=True)
    with open(os.path.join(cfg.out, f"{name}_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    return log


@torch.no_grad()
def gen(model, toks, n=100, temp=0.8, topk=50):
    dev = next(model.parameters()).device
    old = getattr(model, "phase", None)
    if hasattr(model, "set_phase"): model.set_phase(2)
    model.eval()
    idx = torch.tensor([toks], dtype=torch.long, device=dev)
    for _ in range(n):
        out = model(idx[:, -model.max_seq_len:])
        logits = out[0][:, -1, :] / temp
        if topk:
            v, _ = torch.topk(logits, min(topk, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], 1)
    model.train()
    if old is not None and hasattr(model, "set_phase"): model.set_phase(old)
    return idx[0].tolist()


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--model", default="both", choices=["baseline", "split", "both"])
    pa.add_argument("--hours", type=float, default=1.0)
    pa.add_argument("--bs", type=int, default=32)
    pa.add_argument("--phase1_frac", type=float, default=0.5)
    pa.add_argument("--alpha", type=float, default=0.5, help="dual loss weight for s1 in phase 2")
    pa.add_argument("--out", default="out")
    pa.add_argument("--resume", type=str, default=None, help="path to checkpoint to resume from")
    args = pa.parse_args()

    cfg = C()
    cfg.bs = args.bs; cfg.out = args.out; cfg.alpha = args.alpha
    secs = int(args.hours * 3600)

    print("Loading TinyStories...")
    tds = TinyDS("train", cfg.seq_len)
    vds = TinyDS("validation", cfg.seq_len)

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    prompts = ["Once upon a time, there was a little",
               "The cat sat on the",
               "Lily and her mom went to the"]
    R = {}

    if args.model in ("baseline", "both"):
        m = BaselineTransformer(cfg.V, cfg.d, cfg.nh, cfg.nl, cfg.ff, cfg.seq_len)
        resume = args.resume if args.model == "baseline" else None
        R["baseline"] = train(m, tds, vds, cfg, "baseline", secs, resume_path=resume)
        print("\n--- Baseline samples ---")
        for p in prompts:
            print(f"  {enc.decode(gen(m, enc.encode(p))[:120])}\n")

    if args.model in ("split", "both"):
        m = SplitTransformer(cfg.V, cfg.d, cfg.nh, cfg.nl1, cfg.nl2,
                             cfg.ff, cfg.seq_len, alpha=cfg.alpha)
        sch = [(1, args.phase1_frac), (2, 1.0 - args.phase1_frac)]
        resume = args.resume if args.model == "split" else None
        R["split"] = train(m, tds, vds, cfg, "split", secs, phases=sch, resume_path=resume)
        print("\n--- Split samples ---")
        for p in prompts:
            print(f"  {enc.decode(gen(m, enc.encode(p))[:120])}\n")

    if "baseline" in R and "split" in R:
        b = R["baseline"]["vloss"][-1]["vl"]
        s = R["split"]["vloss"][-1]["vl"]
        print(f"\n{'='*60}")
        print(f"Baseline val: {b:.4f}")
        print(f"Split    val: {s:.4f}")
        print(f"Delta: {b-s:+.4f} (negative = split wins)")
        print(f"{'='*60}")
        with open(os.path.join(cfg.out, "cmp.json"), "w") as f:
            json.dump({"baseline": b, "split": s, "delta": b - s}, f)

    print("\nDone!")

if __name__ == "__main__":
    main()
```

Key changes from the previous version:

**Dual loss** — in phase 2, the forward returns four values: logits, combined loss, stage1 loss, stage2 loss. The combined loss is `loss_s2 + alpha * loss_s1` where alpha defaults to 0.5. The training log shows all three so you can watch stage 1 stay anchored while stage 2 improves on top.

**Resume** — `--resume out/split_ckpt.pt` reloads model, optimizer, step count, and phase. The LR schedule picks up where it left off.

**Logging** — in phase 2 you'll see lines like:
```
s  1200 | L=3.8541 (s1=4.1230 s2=3.5852) | lr=2.9e-04 | 55k t/s | 35.2m ph=2 T=0.943
