"""Math/code library: LoRA (or full) training at a fixed token budget, and loss scoring of adapters on held-out answers.
train: python mc.py train --model M --data D --src NAME --out O [--budget 1000000] [--lr 5e-4] [--seed 0] [--full]
       (--src may be a comma list: a mixture trained on the union, same budget)
score: python mc.py score --model M --data D --adapters DIR --out O   (scores __base__ and every DIR/*/adapter.pt on every target)"""
import argparse, json, os, glob, math, random, time
import numpy as np, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--src", default=""); ap.add_argument("--out", required=True); ap.add_argument("--adapters", default="")
ap.add_argument("--budget", type=int, default=1_000_000); ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rank", type=int, default=16); ap.add_argument("--full", action="store_true"); ap.add_argument("--maxlen", type=int, default=1024)
ap.add_argument("--step_tokens", type=int, default=16384); ap.add_argument("--micro_tokens", type=int, default=4096); ap.add_argument("--ntest", type=int, default=200)
ap.add_argument("--max_examples", type=int, default=0, help="use only this many distinct training examples (then repeat to the token budget)")
ap.add_argument("--only", default="", help="comma list of adapters to score (parallel scoring)")
ap.add_argument("--domain", default="", help="score only targets and adapters of this domain")
ap.add_argument("--save_at", default="", help="comma list of token fractions at which to also save (early records)")
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
tok = AutoTokenizer.from_pretrained(a.model); eos = tok.eos_token_id
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda()
TGT = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
CAP = getattr(model.config, "final_logit_softcapping", None)
def head(h):
    lg = model.lm_head(h).float()
    return torch.tanh(lg / CAP) * CAP if CAP else lg

def encode(p, ans):
    pi = tok("Question:\n" + p.strip() + "\n\nAnswer:\n", add_special_tokens=False)["input_ids"]
    ai = tok(ans.strip(), add_special_tokens=False)["input_ids"] + [eos]
    ai = ai[: a.maxlen // 2] if len(pi) + len(ai) > a.maxlen else ai
    pi = pi[-(a.maxlen - len(ai)):]
    return pi + ai, len(pi)
def load(name, split): return [json.loads(l) for l in open(f"{a.data}/{name}.{split}.jsonl")]
def batches(seqs, budget):
    """group (ids, n_prompt) into micro-batches of about budget tokens (padded)"""
    seqs = sorted(seqs, key=lambda s: len(s[0])); out, cur, mx = [], [], 0
    for s in seqs:
        L = len(s[0])
        if cur and max(mx, L) * (len(cur) + 1) > budget: out.append(cur); cur, mx = [], 0
        cur.append(s); mx = max(mx, L)
    if cur: out.append(cur)
    return out
def tensors(b):
    L = max(len(s[0]) for s in b); x = torch.full((len(b), L), eos); y = torch.full((len(b), L), -100); m = torch.zeros((len(b), L), dtype=torch.long)
    for r, (ids, np_) in enumerate(b):
        x[r, :len(ids)] = torch.tensor(ids); m[r, :len(ids)] = 1; y[r, np_:len(ids)] = torch.tensor(ids[np_:])
    return x.cuda(), y.cuda(), m.cuda()

class LoRA(nn.Module):
    def __init__(s, base, r):
        super().__init__(); s.base = base; s.A = nn.Parameter(torch.randn(r, base.in_features, device="cuda") / math.sqrt(base.in_features)); s.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda")); s.sc = 2.0
    def forward(s, x): return s.base(x) + ((x @ s.A.T.to(x.dtype)) @ s.B.T.to(x.dtype)) * s.sc

if a.cmd == "train":
    os.makedirs(a.out, exist_ok=True)
    srcs = a.src.split(","); rows = [r for s in srcs for r in load(s, "train")]; random.shuffle(rows)
    if a.max_examples: rows = rows[: a.max_examples]
    seqs, tot = [], 0                         # fixed token budget: take examples until the budget is reached, repeating if needed
    i = 0
    while tot < a.budget and rows:
        ids, np_ = encode(rows[i % len(rows)]["prompt"], rows[i % len(rows)]["answer"]); seqs.append((ids, np_)); tot += len(ids); i += 1
    if a.full:
        params = [p for p in model.parameters()]; model.gradient_checkpointing_enable()
    else:
        for p in model.parameters(): p.requires_grad_(False)
        mods = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in TGT}
        for n, m in mods.items():
            parent = model.get_submodule(n.rsplit(".", 1)[0]); setattr(parent, n.rsplit(".", 1)[1], LoRA(m, a.rank))
        params = [p for n, p in model.named_parameters() if p.requires_grad]
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    mb = batches(seqs, a.micro_tokens); random.shuffle(mb)
    steps, acc, done, t0, logs = 0, 0, 0, time.time(), []
    save_at = sorted(float(x) for x in a.save_at.split(",") if x); saved = set()
    def save(tag):
        d = os.path.join(a.out, tag); os.makedirs(d, exist_ok=True)
        if a.full: torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, f"{d}/full.pt")
        else: torch.save({n: (m.A.detach().cpu(), m.B.detach().cpu(), m.sc) for n, m in model.named_modules() if isinstance(m, LoRA)}, f"{d}/adapter.pt")
    model.train(); ntok_step = 0
    for k, b in enumerate(mb):
        x, y, m = tensors(b); h = model.model(input_ids=x, attention_mask=m).last_hidden_state[:, :-1]; yy = y[:, 1:]; sel = yy != -100
        lg = head(h[sel]); loss = nn.functional.cross_entropy(lg, yy[sel], reduction="sum")
        n = sel.sum(); (loss / max(1, a.step_tokens // 8)).backward(); ntok_step += int(m.sum()); done += int(m.sum())
        logs.append(float(loss) / max(1, int(n)))
        if ntok_step >= a.step_tokens or k == len(mb) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); steps += 1; ntok_step = 0
            for f in save_at:
                if f not in saved and done >= f * tot: save(f"frac{f}"); saved.add(f)
            if steps % 10 == 0: print(f"step {steps} tok {done} loss {np.mean(logs[-20:]):.3f} {time.time()-t0:.0f}s", flush=True)
    save("adapter" if not a.full else "full")
    json.dump(dict(src=srcs, tokens=done, examples=len(seqs), steps=steps, final_loss=float(np.mean(logs[-20:])), sec=time.time() - t0), open(f"{a.out}/train.json", "w"))
    print("done", a.src, done, steps, f"{time.time()-t0:.0f}s", "peak_GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)

elif a.cmd == "score":
    os.makedirs(a.out, exist_ok=True)
    man = json.load(open(f"{a.data}/manifest.json")); targets = [t for t in man if man[t].get("test") and (not a.domain or man[t].get("domain") == a.domain)]
    seqs = []
    for t in targets:
        for e in load(t, "test")[: a.ntest]: ids, np_ = encode(e["prompt"], e["answer"]); seqs.append((ids, np_, t))
    json.dump(dict(targets=targets, items=[s[2] for s in seqs]), open(f"{a.out}/meta.json", "w"))
    order = list(range(len(seqs))); mbs = batches([(seqs[i][0], seqs[i][1], i) for i in order], 8000)
    params = dict(model.named_parameters()); orig = {}
    @torch.no_grad()
    def run():
        model.eval(); S = np.zeros(len(seqs), dtype=np.float32)
        for b in mbs:
            x, y, m = tensors([(s[0], s[1]) for s in b]); h = model.model(input_ids=x, attention_mask=m).last_hidden_state[:, :-1]; yy = y[:, 1:]; sel = yy != -100
            tok_nll = nn.functional.cross_entropy(head(h[sel]), yy[sel], reduction="none")
            nll = torch.zeros(yy.shape, device=yy.device); nll[sel] = tok_nll
            per = nll.sum(1) / sel.sum(1).clamp(min=1)
            for r, s in enumerate(b): S[s[2]] = float(per[r])
        return S
    def restore():
        for n, w in orig.items(): params[n].data.copy_(w)
    srcs = ["__base__"] + sorted(os.path.basename(os.path.dirname(os.path.dirname(p))) for p in glob.glob(f"{a.adapters}/*/adapter/adapter.pt"))
    if a.domain: srcs = [x for x in srcs if x == "__base__" or man.get(x, {}).get("domain") == a.domain]
    if a.only: srcs = [x for x in srcs if x in a.only.split(",")]
    for s in srcs:
        o = f"{a.out}/{s}.npy"
        if os.path.exists(o): continue
        t0 = time.time(); restore()
        if s != "__base__":
            sd = torch.load(f"{a.adapters}/{s}/adapter/adapter.pt")
            for n, (A, B, sc) in sd.items():
                w = n + ".weight"
                if w not in orig: orig[w] = params[w].data.clone()
                params[w].data = (params[w].data.float() + sc * (B.float().cuda() @ A.float().cuda())).to(torch.bfloat16)
        np.save(o, run()); print(s, f"{time.time()-t0:.0f}s", flush=True)
