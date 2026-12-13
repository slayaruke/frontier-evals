"""Run the TokenTax benchmark against any model.

    python run_eval.py --provider openai    --model gpt-4o-mini
    python run_eval.py --provider anthropic --model claude-3-5-haiku-latest
    python run_eval.py --provider gemini    --model gemini-2.0-flash
    python run_eval.py --provider hf        --model Qwen/Qwen2.5-0.5B-Instruct

API keys come from OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY.  Every answer is
cached in results/<model>.jsonl, so a run can be interrupted and resumed.
"""
import argparse, json, os, re, sys, time, unicodedata
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--provider", required=True, choices=["openai", "anthropic", "gemini", "hf"])
ap.add_argument("--model", required=True)
ap.add_argument("--data", default="data/tokentax.jsonl")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-tokens", type=int, default=24)
ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"], help="hf provider only; auto = fp16 on GPU, fp32 on CPU")
a = ap.parse_args()

SYSTEM = "You are a careful assistant. Answer with only the requested value, nothing else."

def norm(s):
    s = unicodedata.normalize("NFC", s).strip().strip('"\'«».,!').lower()
    return re.sub(r"\s+", "", s)

# ----------------------------------------------------------------------------- providers
def ask_openai(prompt):
    from openai import OpenAI
    r = OpenAI().chat.completions.create(model=a.model, temperature=0, max_tokens=a.max_tokens,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    return r.choices[0].message.content

def ask_anthropic(prompt):
    import anthropic
    r = anthropic.Anthropic().messages.create(model=a.model, max_tokens=a.max_tokens, temperature=0, system=SYSTEM,
        messages=[{"role": "user", "content": prompt}])
    return r.content[0].text

def ask_gemini(prompt):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    r = client.models.generate_content(model=a.model, contents=prompt,
        config={"system_instruction": SYSTEM, "temperature": 0, "max_output_tokens": a.max_tokens})
    return r.text

_hf = {}
def ask_hf(prompt):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not _hf:
        cuda = torch.cuda.is_available()
        dt = a.dtype if a.dtype != "auto" else ("float16" if cuda else "float32")
        _hf["tok"] = AutoTokenizer.from_pretrained(a.model)
        kw = dict(dtype=getattr(torch, dt))
        if cuda: kw["device_map"] = "auto"                      # spreads a 7B model over 2×T4 on Kaggle
        _hf["model"] = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
        _hf["dev"] = next(_hf["model"].parameters()).device
        print(f"[hf] {a.model} on {_hf['dev']} as {dt}")
    tok, model = _hf["tok"], _hf["model"]
    text = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(_hf["dev"])
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=a.max_tokens, do_sample=False)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

ASK = {"openai": ask_openai, "anthropic": ask_anthropic, "gemini": ask_gemini, "hf": ask_hf}[a.provider]

# ----------------------------------------------------------------------------- loop with cache
items = [json.loads(l) for l in open(a.data, encoding="utf-8")]
if a.limit: items = items[:a.limit]
out_path = Path("results") / (re.sub(r"[^\w.-]", "_", a.model) + ".jsonl")
done = {}
if out_path.exists():
    for l in open(out_path, encoding="utf-8"):
        r = json.loads(l); done[r["id"]] = r
print(f"{a.model}: {len(done)} cached, {len(items) - len([i for i in items if i['id'] in done])} to go")
t0 = time.time()
with open(out_path, "a", encoding="utf-8") as f:
    for n, it in enumerate(items):
        if it["id"] in done: continue
        for attempt in range(4):
            try: raw = ASK(it["prompt"]); break
            except Exception as e:
                print("retry", attempt, e); time.sleep(2 ** attempt)
        else: raw = ""
        rec = dict(id=it["id"], lang=it["lang"], task=it["task"], word=it["word"], answer=it["answer"], raw=raw,
                   pred=norm(raw), correct=norm(raw) == norm(it["answer"]), model=a.model)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush(); done[it["id"]] = rec
        if n % 20 == 0:
            acc = sum(r["correct"] for r in done.values()) / len(done)
            print(f"{n+1}/{len(items)}  acc so far {acc:.2%}  {(time.time()-t0)/60:.1f} min")
acc = sum(r["correct"] for r in done.values()) / max(1, len(done))
print(f"done: {a.model}  accuracy {acc:.2%} on {len(done)} items")
