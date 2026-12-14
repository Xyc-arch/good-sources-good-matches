"""Accuracy matrix for the math library: every model on every gradable target.
Free-form targets: greedy generation + answer grading. Multiple-choice targets: rank classification over option texts (as in the paper).
python mc_accmat.py --model M --data D --adapters DIR --only a,b --out OUT.json [--n 100]"""
import argparse, json, os, re, time, numpy as np, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--data"); ap.add_argument("--adapters"); ap.add_argument("--only"); ap.add_argument("--out")
ap.add_argument("--n", type=int, default=100); ap.add_argument("--max_new", type=int, default=400); ap.add_argument("--bs", type=int, default=48)
a = ap.parse_args()
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mc_gen.py")).read()
exec("def boxed" + src.split("def boxed")[1].split("probs = []")[0])
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
def load(n): return [json.loads(l) for l in open(f"{a.data}/{n}.test.jsonl")][: a.n]
def after(s, key): return s.split(key)[-1].strip() if key in s else None
FREE = {"GSM8K": lambda e: ("num", num(e["answer"].split("####")[-1])),
        "SVAMP": lambda e: ("num", num(e["answer"].split("=")[-1])),
        "ASDiv": lambda e: ("num", num(after(e["answer"], "Answer:") or "")),
        "MetaMathQA": lambda e: ("str", after(e["answer"], "The answer is:") or after(e["answer"], "The answer is"))}
for t in ["MATH-algebra", "MATH-counting", "MATH-geometry", "MATH-interalgebra", "MATH-numtheory", "MATH-prealgebra", "MATH-precalc", "NuminaMath"]:
    FREE[t] = lambda e: ("box", e["answer"])
def opts(t, p):
    o = p.split("Options:")[-1]
    if t == "AQuA": return [x.strip() for x in re.split(r"[A-E]\)", o)[1:]]
    if t == "MathQA": return re.findall(r"'([^']*)'", o)
    if t == "TAL-SCQ": return [x.strip() for x in re.findall(r"'content': '([^']*)'", o)]
MC = ["AQuA", "MathQA", "TAL-SCQ"]
def grade(kind, gold, g):
    if kind == "num": return correct_numeric(g, gold)
    if kind == "box": return correct_math(g, gold)
    if gold is None: return False
    gp = num(gold); pp = pred_numeric(g)
    if gp is not None and pp is not None and re.fullmatch(r"-?[\d.,]+", gold.strip()): return abs(gp - pp) <= 1e-4 * max(1, abs(gp))
    pb = norm(boxed(g)) or (norm(re.search(r"answer is[:\s]*\$?([^\n$]+)", g, re.I).group(1)) if re.search(r"answer is[:\s]*\$?([^\n$]+)", g, re.I) else None)
    return pb is not None and pb == norm(gold)
free = [(t, e["prompt"]) + FREE[t](e) for t in FREE for e in load(t)]
enc = [tok("Question:\n" + p.strip() + "\n\nAnswer:\n", add_special_tokens=False)["input_ids"][-768:] for _, p, _, _ in free]
order = sorted(range(len(free)), key=lambda i: len(enc[i]))
mc = []
for t in MC:
    for e in load(t):
        o = opts(t, e["prompt"]); g = after(e["answer"], "Answer:")
        if not o or g is None or not g[:1].isalpha(): continue
        gi = ord(g[0].upper()) - 65
        if 0 <= gi < len(o): mc.append((t, e["prompt"], o, gi))
mcseq = []
for k, (t, p, o, gi) in enumerate(mc):
    pi = tok("Question:\n" + p.strip() + "\n\nAnswer:\n", add_special_tokens=False)["input_ids"][-700:]
    for oi, x in enumerate(o):
        xi = tok(x, add_special_tokens=False)["input_ids"][:60] or [tok.eos_token_id]; mcseq.append((k, oi, pi + xi, len(pi)))
params = dict(model.named_parameters()); orig = {}
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for s in a.only.split(","):
    if s in res: continue
    t0 = time.time()
    for n, w in orig.items(): params[n].data.copy_(w)
    if s != "__base__":
        sd = torch.load(f"{a.adapters}/{s}/adapter/adapter.pt")
        for n, (A, B, sc) in sd.items():
            w = n + ".weight"
            if w not in orig: orig[w] = params[w].data.clone()
            params[w].data = (params[w].data.float() + sc * (B.float().cuda() @ A.float().cuda())).to(torch.bfloat16)
    outs = [None] * len(free)
    with torch.no_grad():
        for b in range(0, len(order), a.bs):
            idx = order[b:b + a.bs]; L = max(len(enc[i]) for i in idx)
            x = torch.full((len(idx), L), tok.pad_token_id); m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx): x[r, L - len(enc[i]):] = torch.tensor(enc[i]); m[r, L - len(enc[i]):] = 1
            g = model.generate(input_ids=x.cuda(), attention_mask=m.cuda(), max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for r, i in enumerate(idx): outs[i] = tok.decode(g[r, L:], skip_special_tokens=True).split("\n\nQuestion:")[0]
        sc_mc = np.zeros(len(mcseq)); so = sorted(range(len(mcseq)), key=lambda i: len(mcseq[i][2]))
        for b in range(0, len(so), 16):
            idx = so[b:b + 16]; L = max(len(mcseq[i][2]) for i in idx)
            x = torch.full((len(idx), L), tok.pad_token_id); m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx): x[r, :len(mcseq[i][2])] = torch.tensor(mcseq[i][2]); m[r, :len(mcseq[i][2])] = 1
            h = model.model(input_ids=x.cuda(), attention_mask=m.cuda()).last_hidden_state
            for r, i in enumerate(idx):
                ids, np_ = mcseq[i][2], mcseq[i][3]; tgt = torch.tensor(ids[np_:]).cuda()
                lp = model.lm_head(h[r, np_ - 1:len(ids) - 1]).float().log_softmax(-1)
                sc_mc[i] = lp.gather(1, tgt[:, None]).mean().item()
    acc = {}
    for t in FREE:
        c = [grade(k, gold, outs[i]) for i, (tt, _, k, gold) in enumerate(free) if tt == t]; acc[t] = 100 * float(np.mean(c))
    for t in MC:
        ks = [k for k, x in enumerate(mc) if x[0] == t]
        c = [int(np.argmax([sc_mc[i] for i, q in enumerate(mcseq) if q[0] == k])) == mc[k][3] for k in ks]; acc[t] = 100 * float(np.mean(c)) if c else float("nan")
    res[s] = dict(acc=acc, sec=time.time() - t0); json.dump(res, open(a.out, "w"))
    print(s, {k: round(v, 1) for k, v in acc.items()}, f"{time.time()-t0:.0f}s", flush=True)
