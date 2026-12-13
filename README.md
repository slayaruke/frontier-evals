<p align="center"><img src="assets/banner.gif" width="860"></p>

<p align="center"><a href="STORY.md">📖 read the story behind this project</a></p>

# 🧪 TokenTax — where frontier models stop seeing letters

**A benchmark of character-level questions in English, Russian and Kyrgyz, and a harness to run it against
GPT / Claude / Gemini / any Hugging Face model. Hypothesis: the finer a tokenizer shreds a word, the worse the
model gets at anything that needs the letters.**

<p align="center"><img src="figures/accuracy_by_language.png" width="640"></p>

## Why this benchmark

LLMs don't read letters, they read tokens. For English a word is usually 1–2 tokens; for Kyrgyz the same
tokenizer produces 4–12 fragments per word. Average fragments per word on the benchmark's own words:

| tokenizer | English | Russian | Kyrgyz |
|---|---|---|---|
| GPT-4 (`cl100k_base`) | 1.76 | 4.10 | **10.15** |
| GPT-4o (`o200k_base`) | 1.74 | 2.91 | 3.77 |
| Qwen2.5 | 1.76 | 3.17 | 6.79 |
| GPT-2 | 1.81 | 7.88 | 11.63 |

So a question like *"how many ү are in күчтүү?"* is a different task for the model than *"how many e are in
excellent?"* — the Kyrgyz word arrives as ten byte-level pieces. TokenTax measures exactly that gap, with
four task types that all have a programmatic ground truth (no human labels, no ambiguity):

| task | prompt | answer |
|---|---|---|
| `length` | How many letters are in the word "ambient"? | 7 |
| `count` | How many times does "ө" appear in "өрөөн"? | 2 |
| `nth` | What is letter number 3 of "велосипеде"? | л |
| `reverse` | Write "бирөө" backwards. | өөриб |

360 items = 3 languages × 4 tasks × 30 real words (English and Russian words come from tokenizer vocabularies,
Kyrgyz words from Wikipedia and must contain a Kyrgyz-only letter ң/ө/ү). Scoring is exact match after
normalisation. `build_dataset.py` regenerates everything with a fixed seed.

## Results

| model | n | English | Russian | Kyrgyz | overall |
|---|---|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | 360 | 39% | 26% | 16% | **27%** |
| `Qwen/Qwen2.5-0.5B-Instruct` | 360 | 9% | 15% | 18% | **14%** |

Per task (accuracy, en / ru / ky):

| model | length | count | nth | reverse |
|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | 23% / 30% / 27% | 13% / 30% / 43% | 0% / 0% / 0% | 0% / 0% / 0% |
| `Qwen/Qwen2.5-1.5B-Instruct` | 53% / 43% / 13% | 77% / 47% / 37% | 23% / 13% / 13% | 3% / 0% / 0% |

Two local models, run on a laptop CPU (`--provider hf`). Frontier models (GPT-4o, Claude, Gemini) need API
keys — the harness is ready, see *Run it yourself* — and those result files will drop into the same table.

The 0.5B model sits at the floor everywhere (it cannot even count letters in English), so it tells us nothing
about languages. The 1.5B model is where the effect appears: **39% → 26% → 16%** from English to Russian to
Kyrgyz, in lockstep with its tokenizer fertility of **1.8 → 3.2 → 6.8** tokens per word.


<p align="center"><img src="figures/fertility_vs_accuracy.png" width="560"></p>

Read the table top-down: within one model, accuracy falls from English to Russian to Kyrgyz, and the
fall tracks the model's own tokenizer fertility. `reverse` and `nth` are the hardest — both require knowing
the order of letters inside a token, which the model never sees directly.

## Run it yourself

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...  ANTHROPIC_API_KEY=...  GEMINI_API_KEY=...
python run_eval.py --provider openai    --model gpt-4o
python run_eval.py --provider anthropic --model claude-sonnet-4-5
python run_eval.py --provider gemini    --model gemini-2.5-flash
python run_eval.py --provider hf        --model Qwen/Qwen2.5-1.5B-Instruct    # local, no key
python report.py                                                               # table + figures
```

Every answer is cached in `results/<model>.jsonl`, so runs resume after interruptions and cost nothing
to re-report. A full frontier run is 360 short prompts ≈ a few cents per model.

## Files

* [`build_dataset.py`](build_dataset.py) — generates `data/tokentax.jsonl`
* [`run_eval.py`](run_eval.py) — providers (OpenAI, Anthropic, Gemini, Hugging Face), caching, exact-match scoring
* [`report.py`](report.py) — accuracy tables by language × task, fertility of each model's tokenizer, figures
* [`results/`](results/) — raw model outputs, one JSONL per model, so every number here can be re-checked

## Ideas to extend

* add a *chain-of-thought* variant (let the model spell the word first) to measure how much of the gap is recoverable
* more scripts: Arabic, Georgian, Thai — different fragmentation profiles
* same words shown as `к-ү-ч-т-ү-ү` (pre-split) as a control: if accuracy jumps, the bottleneck is tokenization, not reasoning
