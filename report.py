"""Aggregate results/*.jsonl into a table + figures."""
import json, glob, re, collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LANGS, TASKS = ["en", "ru", "ky"], ["length", "count", "nth", "reverse"]
LANG_NAME = {"en": "English", "ru": "Russian", "ky": "Kyrgyz"}
items = {json.loads(l)["id"]: json.loads(l) for l in open("data/tokentax.jsonl", encoding="utf-8")}

def fertility(model_name):
    """tokens per word for the benchmark words, with the model's own tokenizer when we can get it"""
    try:
        if model_name.startswith(("gpt-4o", "o1", "o3", "o4")): import tiktoken; enc = tiktoken.get_encoding("o200k_base"); f = lambda w: len(enc.encode(w))
        elif model_name.startswith("gpt-"): import tiktoken; enc = tiktoken.get_encoding("cl100k_base"); f = lambda w: len(enc.encode(w))
        elif "/" in model_name:
            from transformers import AutoTokenizer; t = AutoTokenizer.from_pretrained(model_name); f = lambda w: len(t(w, add_special_tokens=False)["input_ids"])
        else: return None
    except Exception: return None
    out = {}
    for lang in LANGS:
        ws = {it["word"] for it in items.values() if it["lang"] == lang}
        out[lang] = sum(f(w) for w in ws) / len(ws)
    return out

models = {}
for path in sorted(glob.glob("results/*.jsonl")):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    if not recs: continue
    name = recs[0]["model"]
    acc = collections.defaultdict(list)
    for r in recs: acc[(r["lang"], r["task"])].append(r["correct"]); acc[(r["lang"], "all")].append(r["correct"]); acc[("all", "all")].append(r["correct"])
    models[name] = dict(n=len(recs), acc={k: sum(v) / len(v) for k, v in acc.items()}, fert=fertility(name))

# ---- markdown table
lines = ["| model | n | " + " | ".join(LANG_NAME[l] for l in LANGS) + " | overall |", "|---|---|" + "---|" * (len(LANGS) + 1)]
for name, m in sorted(models.items(), key=lambda kv: -kv[1]["acc"][("all", "all")]):
    lines.append(f"| `{name}` | {m['n']} | " + " | ".join(f"{m['acc'].get((l, 'all'), 0):.0%}" for l in LANGS) + f" | **{m['acc'][('all', 'all')]:.0%}** |")
lines += ["", "Per task (accuracy, en / ru / ky):", "", "| model | " + " | ".join(TASKS) + " |", "|---|" + "---|" * len(TASKS)]
for name, m in models.items():
    lines.append(f"| `{name}` | " + " | ".join(" / ".join(f"{m['acc'].get((l, t), 0):.0%}" for l in LANGS) for t in TASKS) + " |")
open("results/table.md", "w", encoding="utf-8").write("\n".join(lines)); print("\n".join(lines))

# ---- figure: accuracy by language per model
fig, ax = plt.subplots(figsize=(8, 4.2)); w = 0.8 / max(1, len(models))
for i, (name, m) in enumerate(models.items()):
    ax.bar([x + i * w for x in range(len(LANGS))], [m["acc"].get((l, "all"), 0) for l in LANGS], w, label=name)
ax.set_xticks([x + w * (len(models) - 1) / 2 for x in range(len(LANGS))]); ax.set_xticklabels([LANG_NAME[l] for l in LANGS])
ax.set_ylabel("accuracy"); ax.set_ylim(0, 1); ax.set_title("TokenTax: character-level tasks get harder as tokens get finer"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/accuracy_by_language.png", dpi=150); plt.close()

# ---- figure: fertility vs accuracy
pts = [(m["fert"][l], m["acc"].get((l, "all"), 0), f"{name} / {l}") for name, m in models.items() if m["fert"] for l in LANGS]
if pts:
    plt.figure(figsize=(6.5, 4.2))
    for x, y, lab in pts: plt.scatter(x, y, s=60); plt.annotate(lab, (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
    plt.xlabel("tokens per word (model's own tokenizer)"); plt.ylabel("accuracy on character tasks"); plt.title("More fragments, fewer right answers"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("figures/fertility_vs_accuracy.png", dpi=150); plt.close()
json.dump({k: dict(n=v["n"], fert=v["fert"], acc={f"{a}/{b}": c for (a, b), c in v["acc"].items()}) for k, v in models.items()}, open("results/summary.json", "w"), indent=1, ensure_ascii=False)
