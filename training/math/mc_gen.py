"""Accuracy check: greedy generation with base and adapters on GSM8K, MATH (30 per subject) and SVAMP; grade final answers.
python mc_gen.py --model M --data D --adapters DIR --only a,b,c --out OUT.json"""
import argparse, json, os, re, time, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--data"); ap.add_argument("--adapters"); ap.add_argument("--only"); ap.add_argument("--out")
ap.add_argument("--max_new", type=int, default=400); ap.add_argument("--bs", type=int, default=48)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
def load(n): return [json.loads(l) for l in open(f"{a.data}/{n}.test.jsonl")]
def boxed(s):
    i = s.rfind("\\boxed")
    if i < 0: return None
    j = s.find("{", i)
    if j < 0: return None
    d, k = 0, j
    while k < len(s):
        d += s[k] == "{"; d -= s[k] == "}"
        if d == 0: return s[j + 1:k]
        k += 1
    return None
def num(s):
    s = s.replace(",", "").replace("$", "")
    m = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
    if not m: return None
    x = m[-1]
    try: v = float(eval(x)) if "/" in x else float(x)
    except Exception: return None
    return v if np.isfinite(v) and abs(v) < 1e15 else None
def norm(s):
    if s is None: return None
    for t in ["\\left", "\\right", "\\!", "\\,", "\\;", " ", "$", "^\\circ", "^{\\circ}", "\\%", "%", "\\$"]: s = s.replace(t, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    return s
def pred_numeric(g):
    if "####" in g: return num(g.split("####")[-1])
    b = boxed(g)
    if b is not None: return num(b)
    m = re.search(r"answer is[:\s]*([^\n]+)", g, re.I)
    if m: return num(m.group(1))
    m = re.search(r"Answer:\s*([^\n]+)", g)
    if m: return num(m.group(1))
    return num(g)
def correct_numeric(g, gold):
    p = pred_numeric(g); return p is not None and gold is not None and abs(p - gold) <= 1e-4 * max(1, abs(gold))
def correct_math(g, gold_sol):
    gb = norm(boxed(gold_sol)); pb = norm(boxed(g))
    if pb is None:
        m = re.search(r"answer is[:\s]*\$?([^\n$]+)", g, re.I)
        if m: pb = norm(m.group(1))
    if pb is None:
        ms_ = re.findall(r"\$([^$]+)\$", g)
        if ms_: pb = norm(ms_[-1])
    if pb is None:
        x = num(g); pb = None if x is None else (str(int(x)) if x == int(x) else str(x))
    if gb is None or pb is None: return False
    if gb == pb: return True
    x, y = num(gb), num(pb)
    return x is not None and y is not None and gb.replace(".", "").lstrip("-").isdigit() and abs(x - y) < 1e-6
probs = []
for e in load("GSM8K"): probs.append(("GSM8K", e["prompt"], num(e["answer"].split("####")[-1])))
for sub in ["MATH-algebra", "MATH-counting", "MATH-geometry", "MATH-interalgebra", "MATH-numtheory", "MATH-prealgebra", "MATH-precalc"]:
    for e in load(sub)[:30]: probs.append(("MATH", e["prompt"], e["answer"]))
for e in load("SVAMP"): probs.append(("SVAMP", e["prompt"], num(e["answer"].split("=")[-1])))
enc = [tok("Question:\n" + p.strip() + "\n\nAnswer:\n", add_special_tokens=False)["input_ids"][-768:] for _, p, _ in probs]
order = sorted(range(len(probs)), key=lambda i: len(enc[i]))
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
    outs = [None] * len(probs)
    with torch.no_grad():
        for b in range(0, len(order), a.bs):
            idx = order[b:b + a.bs]; L = max(len(enc[i]) for i in idx)
            x = torch.full((len(idx), L), tok.pad_token_id); m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx): x[r, L - len(enc[i]):] = torch.tensor(enc[i]); m[r, L - len(enc[i]):] = 1
            g = model.generate(input_ids=x.cuda(), attention_mask=m.cuda(), max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for r, i in enumerate(idx):
                txt = tok.decode(g[r, L:], skip_special_tokens=True); outs[i] = txt.split("\n\nQuestion:")[0]
    acc = {}
    for k in ["GSM8K", "MATH", "SVAMP"]:
        c = [(correct_math(outs[i], gold) if k == "MATH" else correct_numeric(outs[i], gold)) for i, (kk, _, gold) in enumerate(probs) if kk == k]
        acc[k] = dict(acc=100 * float(np.mean(c)), n=len(c), per=[bool(v) for v in c])
    res[s] = dict(acc=acc, sample=outs[:2] + outs[200:202], sec=time.time() - t0)
    json.dump(res, open(a.out, "w"))
    print(s, {k: round(v["acc"], 1) for k, v in acc.items()}, f"{time.time()-t0:.0f}s", flush=True)
