"""Fetch the math library. ModelScope where available, a Hugging Face mirror otherwise.
Writes OUT/<name>.train.jsonl and OUT/<name>.test.jsonl as {"prompt","answer"}, plus OUT/manifest.json."""
import json, os, sys, random, io, re, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
OUT = sys.argv[1]; RAW = OUT + "/raw"; os.makedirs(RAW, exist_ok=True)
NTR, NTE = 4000, 200
def ms(repo, path): o, n = repo.split("/"); return f"https://www.modelscope.cn/api/v1/datasets/{o}/{n}/repo?" + urllib.parse.urlencode(dict(Revision="master", FilePath=path))
def hf(repo, path): return f"https://hf-mirror.com/datasets/{repo}/resolve/main/{path}"
def fetch(url, dst, rng=None):
    if os.path.exists(dst) and os.path.getsize(dst) > 0 and rng is None: return dst
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=600) as r, open(dst + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b)
            os.replace(dst + ".part", dst); return dst
        except Exception as e: err = e; time.sleep(3 + 5 * k)
    raise err
def read(path):
    if path.endswith(".parquet"): return pd.read_parquet(path).to_dict("records")
    if path.endswith(".csv"): return pd.read_csv(path).fillna("").to_dict("records")
    if path.endswith(".zip"):
        import zipfile; z = zipfile.ZipFile(path); names = sorted(x for x in z.namelist() if x.endswith(".json")); random.Random(0).shuffle(names)
        return [json.loads(z.read(x)) for x in names[:6000]]
    if path.endswith((".jsonl", ".jsonl.gz")):
        import gzip; f = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
        res, rng_ = [], random.Random(0)                       # reservoir sample of 20k lines (files may be sorted by origin)
        for i, l in enumerate(f):
            if not l.strip(): continue
            if len(res) < 20000: res.append(l)
            else:
                k = rng_.randrange(i + 1)
                if k < 20000: res[k] = l
        return [json.loads(l) for l in res]
    d = json.load(open(path)); return d if isinstance(d, list) else d.get("data", d)
def json_slices(url, tag, total_mb=7000, n=6, mb=5, seed=0):
    """random byte slices of a big JSON array file; parse the complete objects inside each slice"""
    rng = random.Random(seed); rows = []; dec = json.JSONDecoder()
    for k in range(n):
        off = rng.randrange(0, (total_mb - mb) * 10**6); p = fetch(url, f"{RAW}/{tag}.slice{k}", (off, off + mb * 10**6))
        s = open(p, encoding="utf-8", errors="ignore").read()
        for m in re.finditer(r'\{"id"', s):
            try: o, _ = dec.raw_decode(s, m.start()); rows.append(o)
            except Exception: pass
    return rows
def j(*xs): return "\n\n".join(str(x).strip() for x in xs if isinstance(x, str) and x.strip())
def first_user(r):
    import ast
    m = r["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
    return next(x["content"] for x in m if x.get("role") == "user")
def stratos(r):
    c = r["conversations"]; c = list(c)
    return (next(x["value"] for x in c if x["from"] == "user"), next(x["value"] for x in c if x["from"] == "assistant"))
def r1(r):
    g = r.get("generations"); g = list(g) if g is not None else []
    return (r["problem"], g[0] if g else r["solution"])
def pile(r):
    t = r["text"].strip(); return (t[:400], t[400:4400]) if len(t) > 600 else None
def hermes(r):
    c = r.get("conversations") or []; h = [m["value"] for m in c if m.get("from") == "human"]; g = [m["value"] for m in c if m.get("from") == "gpt"]
    return (h[0], g[0]) if h and g else None
# name, domain, train files, test files, mapper
MS, HF = ms, hf
LIB = [
 ("GSM8K", "math", [(MS, "openai-mirror/gsm8k", "main/train-00000-of-00001.parquet")], [(MS, "openai-mirror/gsm8k", "main/test-00000-of-00001.parquet")], lambda r: (r["question"], r["answer"])),
 ("MATH-algebra", "math", [(MS, "EleutherAI/hendrycks_math", "algebra/train-00000-of-00001.parquet")], [(MS, "EleutherAI/hendrycks_math", "algebra/test-00000-of-00001.parquet")], lambda r: (r["problem"], r["solution"])),
 ("MATH-numtheory", "math", [(MS, "EleutherAI/hendrycks_math", "number_theory/train-00000-of-00001.parquet")], [(MS, "EleutherAI/hendrycks_math", "number_theory/test-00000-of-00001.parquet")], lambda r: (r["problem"], r["solution"])),
 ("MATH-geometry", "math", [(MS, "EleutherAI/hendrycks_math", "geometry/train-00000-of-00001.parquet")], [(MS, "EleutherAI/hendrycks_math", "geometry/test-00000-of-00001.parquet")], lambda r: (r["problem"], r["solution"])),
 ("MATH-counting", "math", [(MS, "EleutherAI/hendrycks_math", "counting_and_probability/train-00000-of-00001.parquet")], [(MS, "EleutherAI/hendrycks_math", "counting_and_probability/test-00000-of-00001.parquet")], lambda r: (r["problem"], r["solution"])),
 ("MATH-interalgebra", "math", [(MS, "EleutherAI/hendrycks_math", "intermediate_algebra/train-00000-of-00001.parquet")], [(MS, "EleutherAI/hendrycks_math", "intermediate_algebra/test-00000-of-00001.parquet")], lambda r: (r["problem"], r["solution"])),
 ("MATH-prealgebra", "math", [(MS, "EleutherAI/hendrycks_math", "prealgebra/train-00000-of-00001.parquet")], [(MS, "EleutherAI/hendrycks_math", "prealgebra/test-00000-of-00001.parquet")], lambda r: (r["problem"], r["solution"])),
 ("MATH-precalc", "math", [(MS, "EleutherAI/hendrycks_math", "precalculus/train-00000-of-00001.parquet")], [(MS, "EleutherAI/hendrycks_math", "precalculus/test-00000-of-00001.parquet")], lambda r: (r["problem"], r["solution"])),
 ("MathQA", "math", [(MS, "extraordinarylab/math-qa", "data/train-00000-of-00001.parquet")], [(MS, "extraordinarylab/math-qa", "data/test-00000-of-00001.parquet")], lambda r: (j(r["question"], "Options: " + str(r["choices"])), j(str(r["reasoning"]).strip('"'), "Answer: " + str(r["answer"])))),
 ("DART-Math", "math", [(MS, "hkust-nlp/dart-math-hard", "data/train-00001-of-00002.parquet")], None, lambda r: (r["query"], r["response"])),
 ("TAL-SCQ", "math", [(MS, "AI-ModelScope/TAL-SCQ5K", "TAL-SCQ5K-EN/TAL-SCQ5K-EN_train.jsonl")], [(MS, "AI-ModelScope/TAL-SCQ5K", "TAL-SCQ5K-EN/TAL-SCQ5K-EN_test.jsonl")], lambda r: (j(r["problem"], "Options: " + str(r["answer_option_list"])), j(str(r["answer_analysis"]), "Answer: " + str(r["answer_value"])))),
 ("Camel-math", "math", [(MS, "camel-ai/math", "math.zip")], None, lambda r: (r["message_1"], r["message_2"])),
 ("SVAMP", "math", None, [(MS, "budecosystem/svamp", "svamp/SVAMP.json")], lambda r: (j(r["Body"], r["Question"]), f"{r['Equation']} = {r['Answer']}")),
 ("ASDiv", "math", None, [(MS, "EleutherAI/asdiv", "asdiv/validation-00000-of-00001.parquet")], lambda r: (j(r["body"], r["question"]), f"{r['formula']}\nAnswer: {r['answer']}")),
 ("MetaMathQA", "math", [(MS, "swift/MetaMathQA", "MetaMathQA-395K.json")], None, lambda r: (r.get("query") or r["question"], r.get("response") or r["answer"])),
 ("Orca-Math", "math", [(MS, "microsoft/orca-math-word-problems-200k", "data/train-00000-of-00001.parquet")], None, lambda r: (r["question"], r["answer"])),
 ("NuminaMath", "math", [(MS, "AI-MO/NuminaMath-CoT", "data/train-00000-of-00005.parquet")], [(MS, "AI-MO/NuminaMath-CoT", "data/test-00000-of-00001.parquet")], lambda r: (r["problem"], r["solution"])),
 ("AQuA", "math", [(HF, "deepmind/aqua_rat", "raw/train-00000-of-00001.parquet")], [(HF, "deepmind/aqua_rat", "raw/test-00000-of-00001.parquet")], lambda r: (j(r["question"], "Options: " + " ".join(r["options"])), j(r["rationale"], "Answer: " + r["correct"]))),
 ("MathInstruct", "math", [(MS, "AI-ModelScope/MathInstruct", "MathInstruct.jsonl")], None, lambda r: (r["instruction"], r["output"])),
 ("OpenMathInstruct-2", "math", [(MS, "AI-ModelScope/OpenMathInstruct-2", "data/train-00000-of-00032.parquet")], None, lambda r: (r["problem"], r["generated_solution"])),
 ("OpenMathInstruct-1", "math", [(MS, "nv-community/OpenMathInstruct-1", "correct_solutions/train.jsonl")], None, lambda r: (r["question"], r["generated_solution"])),
 ("AceMath", "math", [(MS, "AI-ModelScope/AceMath-Instruct-Training-Data", "data/math_sft.parquet")], None, lambda r: (first_user(r), r["answer"])),
 ("MetaMathQA-R1", "math", [(MS, "oumi-ai/MetaMathQA-R1", "data/train-000-of-040.parquet")], None, lambda r: (r["prompt"], r["response"])),
 ("WebInstructSub", "math", [(MS, "TIGER-Lab/WebInstructSub", "data/train-00000-of-00013.parquet")], None, lambda r: (r["question"], r["answer"])),
 ("InfinityMATH", "math", [(MS, "BAAI/InfinityMATH", "infinitymath.jsonl")], None, lambda r: (r["original_problem"], r["generated_program"])),
 ("MathPile-web", "math", [(MS, "GAIR/MathPile", "train/commoncrawl/CC_math_docs_chunk_0.jsonl.gz")], None, pile),
 ("OpenR1-Math", "math", [(MS, "open-r1/OpenR1-Math-220k", "all/default-00000-of-00010.parquet")], None, r1),
 ("OpenThoughts-math", "math", [(MS, "open-r1/OpenThoughts-114k-math", "data/train-00000-of-00005.parquet")], None, lambda r: (r["problem"], j(r.get("deepseek_reasoning", ""), r.get("deepseek_solution", "")) or r["solution"])),
 ("LIMO", "math", [(MS, "GAIR/LIMO", "limo.jsonl")], None, lambda r: (r["question"], r["solution"])),
 ("Bespoke-Stratos", "math", [(MS, "bespokelabs/Bespoke-Stratos-17k", "data/train-00000-of-00001.parquet")], None, stratos),
 ("CodeAlpaca", "code", [(MS, "HuggingFaceH4/CodeAlpaca_20K", "data/train-00000-of-00001.parquet")], [(MS, "HuggingFaceH4/CodeAlpaca_20K", "data/test-00000-of-00001.parquet")], lambda r: (r["prompt"], r["completion"])),
 ("Magicoder", "code", [(HF, "ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl")], None, lambda r: (r["problem"], r["solution"])),
 ("Evol-Code", "code", [(HF, "theblackcat102/evol-codealpaca-v1", "train.jsonl")], None, lambda r: (r["instruction"], r["output"])),
 ("Spider", "code", [(HF, "xlangai/spider", "spider/train-00000-of-00001.parquet")], [(HF, "xlangai/spider", "spider/validation-00000-of-00001.parquet")], lambda r: (f"Database: {r['db_id']}\nWrite a SQL query: {r['question']}", r["query"])),
 ("Python-18k", "code", [(HF, "iamtarun/python_code_instructions_18k_alpaca", "data/train-00000-of-00001-8b6e212f3e1ece96.parquet")], None, lambda r: (j(r["instruction"], r["input"]), r["output"])),
 ("Self-OSS", "code", [(MS, "bigcode/self-oss-instruct-sc2-exec-filter-50k", "data/train-00000-of-00001.parquet")], None, lambda r: (r["instruction"], r["response"])),
 ("CodeFeedback", "code", [(HF, "m-a-p/CodeFeedback-Filtered-Instruction", "CodeFeedback-Filtered-Instruction.jsonl")], None, lambda r: (r["query"], r["answer"])),
 ("Alpaca", "general", [(HF, "tatsu-lab/alpaca", "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet")], None, lambda r: (j(r["instruction"], r["input"]), r["output"])),
 ("Dolly", "general", [(MS, "thomas/databricks-dolly-15k", "databricks-dolly-15k.jsonl")], None, lambda r: (j(r["instruction"], r["context"]), r["response"])),
 ("Alpaca-GPT4", "general", [(MS, "AI-ModelScope/alpaca-gpt4-data-en", "train.csv")], None, lambda r: (j(r["instruction"], r["input"]), r["output"])),
 ("OpenHermes", "general", [(MS, "teknium/OpenHermes-2.5", "openhermes2_5.json")], None, hermes),
 ("MBPP", "code", None, [(MS, "google-research-datasets/mbpp", "full/test-00000-of-00001.parquet")], lambda r: (j(r["text"], "Your code should pass: " + str(list(r["test_list"])[0])), r["code"])),
 ("HumanEval", "code", None, [(MS, "openai-mirror/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet")], lambda r: (r["prompt"], r["canonical_solution"])),
]
def files(spec, name, split):
    out = []
    for k, (f, repo, path) in enumerate(spec):
        dst = f"{RAW}/{name}.{split}{k}" + (".jsonl.gz" if path.endswith(".jsonl.gz") else os.path.splitext(path)[1]); out += read(fetch(f(repo, path), dst))
    return out
def one(entry):
    name, dom, tr, te, f = entry; t0 = time.time(); rng = random.Random(0)
    try:
        if tr == "SLICES": rows = json_slices(ms("AI-ModelScope/OpenOrca", "OpenOrca.json"), "OpenOrca")
        elif tr: rows = files(tr, name, "train")
        else: rows = []
        rng.shuffle(rows); pairs = []
        for r in rows:
            try:
                p = f(r)
                if p and p[0] and p[1]: pairs.append(p)
            except Exception: pass
            if len(pairs) >= NTR + NTE: break
        if te: test = [p for p in map(f, files(te, name, "test")) if p and p[0] and p[1]]; rng.shuffle(test); test = test[:NTE]
        else: test, pairs = pairs[:NTE], pairs[NTE:]
        for sp, ps in (("train", pairs), ("test", test)):
            if ps:
                with open(f"{OUT}/{name}.{sp}.jsonl", "w") as fo:
                    for p, a in ps: fo.write(json.dumps({"prompt": p, "answer": a}) + "\n")
        info = dict(domain=dom, source=bool(tr), train=len(pairs), test=len(test), sec=round(time.time() - t0))
        if not pairs and tr: info["cols"] = list(rows[0].keys()) if rows else "no rows"
        print(name, info, flush=True); return name, info
    except Exception as e:
        print("FAIL", name, repr(e)[:300], flush=True); return name, dict(domain=dom, error=repr(e)[:300])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
mf = f"{OUT}/manifest.json"; old = json.load(open(mf)) if os.path.exists(mf) else {}
with ThreadPoolExecutor(8) as ex: man = dict(ex.map(one, [e for e in LIB if ONLY is None or e[0] in ONLY]))
old.pop("OpenOrca", None); old.update(man); man = old
json.dump(man, open(mf, "w"), indent=1)
print("DONE", sum(1 for v in man.values() if v.get("test")), "targets", sum(1 for v in man.values() if v.get("train")), "sources")
