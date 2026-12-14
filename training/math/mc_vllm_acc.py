"""Fast accuracy matrix with vLLM multi-LoRA. Same prompts, problems and graders as mc_accmat.py.
python mc_vllm_acc.py --model M --data D --adapters DIR --only a,b --out OUT.json [--n 100] [--mem 0.35]
Converts our adapter.pt (custom format) to PEFT files under DIR/<src>/peft/ on first use."""
import argparse, json, os, re, time, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--data"); ap.add_argument("--adapters"); ap.add_argument("--only"); ap.add_argument("--out")
ap.add_argument("--n", type=int, default=100); ap.add_argument("--max_new", type=int, default=400); ap.add_argument("--mem", type=float, default=0.35)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "mc_gen.py")).read(); exec("def boxed" + src.split("def boxed")[1].split("probs = []")[0])   # graders
acc_src = open(os.path.join(HERE, "mc_accmat.py")).read()
exec("def after" + acc_src.split("def after")[1].split("free = [")[0])                                                   # FREE, opts, MC, grade
from safetensors.torch import save_file
def to_peft(s):
    d = f"{a.adapters}/{s}/peft"
    if os.path.exists(f"{d}/adapter_model.safetensors"): return d
    os.makedirs(d, exist_ok=True); sd = torch.load(f"{a.adapters}/{s}/adapter/adapter.pt", map_location="cpu"); out = {}; r = None; mods = set()
    for n, (A, B, sc) in sd.items():
        out[f"base_model.model.{n}.lora_A.weight"] = A.to(torch.bfloat16).contiguous(); out[f"base_model.model.{n}.lora_B.weight"] = B.to(torch.bfloat16).contiguous()
        r = A.shape[0]; mods.add(n.split(".")[-1]); scale = sc
    save_file(out, f"{d}/adapter_model.safetensors")
    json.dump(dict(peft_type="LORA", r=r, lora_alpha=int(round(scale * r)), target_modules=sorted(mods), lora_dropout=0.0, bias="none",
                   base_model_name_or_path=a.model, task_type="CAUSAL_LM", fan_in_fan_out=False, inference_mode=True), open(f"{d}/adapter_config.json", "w"))
    return d
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
def load(n): return [json.loads(l) for l in open(f"{a.data}/{n}.test.jsonl")][: a.n]
free = [(t, e["prompt"]) + FREE[t](e) for t in FREE for e in load(t)]
P = lambda p: "Question:\n" + p.strip() + "\n\nAnswer:\n"
mc = []
for t in MC:
    for e in load(t):
        o = opts(t, e["prompt"]); g = after(e["answer"], "Answer:")
        if o and g and g[:1].isalpha() and 0 <= ord(g[0].upper()) - 65 < len(o): mc.append((t, e["prompt"], o, ord(g[0].upper()) - 65))
llm = LLM(model=a.model, enable_lora=True, max_lora_rank=16, max_loras=2, gpu_memory_utilization=a.mem, max_model_len=2048, dtype="bfloat16", seed=0, enforce_eager=True, max_num_seqs=64, max_num_batched_tokens=2048)
tok = llm.get_tokenizer()
gen = SamplingParams(temperature=0.0, max_tokens=a.max_new, stop=["\n\nQuestion:"], truncate_prompt_tokens=768)
score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
fprompts = [P(p) for _, p, _, _ in free]
mcq = [(k, oi, P(p), x) for k, (t, p, o, gi) in enumerate(mc) for oi, x in enumerate(o)]
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for li, s in enumerate(a.only.split(",")):
    if s in res: continue
    t0 = time.time(); lr = None if s == "__base__" else LoRARequest(s, li + 1, to_peft(s))
    outs = [o.outputs[0].text for o in llm.generate(fprompts, gen, lora_request=lr, use_tqdm=False)]
    # multiple choice: mean log-prob of option tokens after the prompt
    full = [pp + x for _, _, pp, x in mcq]; plen = [len(tok(pp, add_special_tokens=False)["input_ids"]) for _, _, pp, _ in mcq]
    sc = []
    souts = [o for c in range(0, len(full), 16) for o in llm.generate(full[c:c+16], score, lora_request=lr, use_tqdm=False)]
    for o, n0 in zip(souts, plen):
        ids = o.prompt_token_ids; lps = [o.prompt_logprobs[i][ids[i]].logprob for i in range(n0, len(ids)) if o.prompt_logprobs[i] and ids[i] in o.prompt_logprobs[i]]
        sc.append(np.mean(lps) if lps else -1e9)
    acc = {}
    for t in FREE:
        c = [grade(k, gold, outs[i]) for i, (tt, _, k, gold) in enumerate(free) if tt == t]; acc[t] = 100 * float(np.mean(c))
    for t in MC:
        ks = [k for k, x in enumerate(mc) if x[0] == t]
        c = [int(np.argmax([sc[i] for i, q in enumerate(mcq) if q[0] == k])) == mc[k][3] for k in ks]; acc[t] = 100 * float(np.mean(c)) if c else float("nan")
    res[s] = dict(acc=acc, sec=time.time() - t0); json.dump(res, open(a.out, "w"))
    print(s, {k: round(v, 1) for k, v in acc.items()}, f"{time.time()-t0:.0f}s", flush=True)
