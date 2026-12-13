"""TokenTax benchmark: character-level tasks on real words in English, Russian and Kyrgyz.

Hypothesis: the more fragments a tokenizer splits a word into, the worse an LLM is at
seeing its letters. Every item has a programmatic ground truth, so scoring is exact.
"""
import json, random, re, collections
from transformers import AutoTokenizer
random.seed(2024)
N_PER_CELL = 30                   # items per (language, task)

def words_from_vocab(repo, pattern, n=4000):
    t = AutoTokenizer.from_pretrained(repo)
    out = []
    for tok, i in t.get_vocab().items():
        s = t.convert_tokens_to_string([tok]).strip()
        if re.fullmatch(pattern, s) and 5 <= len(s) <= 11:
            out.append(s)
    return sorted(set(out))[:n]

en = words_from_vocab("gpt2", r"[a-z]+")
ru = words_from_vocab("ai-forever/ruGPT-3.5-13B", r"[а-яё]+")
cnt = collections.Counter(re.findall(r"\b[а-яёңөү]{5,11}\b", open("../kyrgyz-gpt/data/train.txt", encoding="utf-8").read()[:20_000_000]))
ky = [w for w, c in cnt.most_common(6000) if c >= 20 and any(ch in w for ch in "ңөү")]   # must contain a Kyrgyz-only letter
print("word pools:", len(en), len(ru), len(ky))

PROMPTS = {
 "count":   lambda w, a: (f'How many times does the letter "{a}" appear in the word "{w}"? Answer with just the number.', str(w.count(a))),
 "nth":     lambda w, k: (f'What is letter number {k} (counting from 1) of the word "{w}"? Answer with just that letter.', w[k-1]),
 "reverse": lambda w, _: (f'Write the word "{w}" backwards. Answer with just the reversed word.', w[::-1]),
 "length":  lambda w, _: (f'How many letters are in the word "{w}"? Answer with just the number.', str(len(w))),
}
items = []
for lang, pool in (("en", en), ("ru", ru), ("ky", ky)):
    for task, fn in PROMPTS.items():
        for w in random.sample(pool, N_PER_CELL):
            if task == "count":
                letters = [c for c in set(w) if w.count(c) >= 2] or list(set(w)); arg = random.choice(letters)
            elif task == "nth": arg = random.randint(2, len(w) - 1)
            else: arg = None
            prompt, answer = fn(w, arg)
            items.append(dict(id=f"{lang}-{task}-{len(items):04d}", lang=lang, task=task, word=w, arg=arg, prompt=prompt, answer=answer))
random.shuffle(items)
with open("data/tokentax.jsonl", "w", encoding="utf-8") as f:
    for it in items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
print("items:", len(items)); print(items[0]); print(items[1])
