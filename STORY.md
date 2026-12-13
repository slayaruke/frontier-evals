# *how i built a benchmark where models forget the alphabet :D*

Everyone knows the strawberry thing: ask a model how many r's are in "strawberry" and watch it struggle. The usual explanation is tokenization: the model sees `str` `aw` `berry`, not letters. I believed it, but believing is cheap, so I asked the obvious next question: if that's true, then in a language where words become *ten* tokens instead of two, it should be *way* worse. Is it?

## *a small clarification*

Built with Claude as a pair programmer. The benchmark design, the choice of languages and the interpretation are mine; the harness code was written together. Only local open models have been run so far (my laptop, no GPU, no API budget yet) — the GPT/Claude/Gemini numbers are one command away and I will add them, but the repo does not invent them. learning in public, basically.

## *the benchmark*

TokenTax: 360 questions, four kinds, all with a programmatic answer so nothing is ambiguous:

| task | example | answer |
|---|---|---|
| length | How many letters are in "ambient"? | 7 |
| count | How many times does "ө" appear in "өрөөн"? | 2 |
| nth | What is letter number 3 of "велосипеде"? | л |
| reverse | Write "бирөө" backwards. | өөриб |

Thirty real words per task in **English, Russian and Kyrgyz**. The Kyrgyz words must contain ң, ө or ү, letters that don't exist in Russian, so the model can't lean on Russian tokens. The point of the three languages is that they sit at three very different places on the fragmentation scale. Tokens per word on the benchmark's own words:

| tokenizer | English | Russian | Kyrgyz |
|---|---|---|---|
| GPT-4 (`cl100k_base`) | 1.76 | 4.10 | **10.15** |
| GPT-4o | 1.74 | 2.91 | 3.77 |
| Qwen2.5 | 1.76 | 3.17 | 6.79 |

Ten. GPT-4 sees a Kyrgyz word as ten byte-level crumbs. hohoho.

## *what happened*

I ran two local Qwen2.5 models. The 0.5B one is at the floor everywhere (it cannot count letters in English either, 9%), so it says nothing about languages. The 1.5B one is where it gets interesting:

| | English | Russian | Kyrgyz |
|---|---|---|---|
| tokens per word | 1.8 | 3.2 | 6.8 |
| accuracy | **39%** | **26%** | **16%** |

Same questions, same model, same prompt. The accuracy walks down in lockstep with the fragmentation. `reverse` is the killer task: 3% in English, 0% elsewhere, because reversing a word means knowing the order of letters *inside* a token, which the model has never been shown.

<p align="center"><img src="figures/fertility_vs_accuracy.png" width="520"></p>

## *why i think this matters*

It's a cheap, exact, reproducible way to measure something that usually gets hand-waved: how much of a model's "stupidity" on a language is really the tokenizer's fault. And it's a test that frontier labs can't pass by scaling: more parameters don't give the model letters it never sees.

The control experiment I want to run next: show the same words pre-split (`к-ү-ч-т-ү-ү`). If accuracy jumps, the bottleneck is tokenization, not reasoning, and the fix is in the tokenizer, not in the model.

## *run it on the big ones*

```bash
export OPENAI_API_KEY=...
python run_eval.py --provider openai --model gpt-4o
python report.py
```

360 short prompts, a few cents per model, results drop straight into the same table. If you run it before I do, send me the table :)

repo: [github.com/slayaruke/frontier-evals](https://github.com/slayaruke/frontier-evals) · companion: [kyrgyz-gpt](https://github.com/slayaruke/kyrgyz-gpt)
