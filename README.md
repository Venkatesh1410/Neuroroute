# NeuroRoute

**[Watch the demo](https://youtu.be/RpKueBiyBvw)** · **[Slides](docs/NeuroRoute_SNH26_Deck.pptx)**

NeuroRoute routes a question one step at a time. It scores eight candidate paths, runs the one with the best expected gain after price and latency, then fuses a confidence score. If the score is under the bar for that risk, it adds a single remedy — another retrieval, the code tool, a stronger model, or a verifier from a different model family — and stops when the score clears the bar, nothing left has a positive score, or it has added three steps. A high-risk question is checked even when the draft looks sure. If it still cannot clear the bar, it abstains.

The tiers in this repo are simulated. They have a fixed, inspectable gap: the small tier knows short facts and guesses when it does not, the medium tier can read the bundled corpus and do short arithmetic, and the large tier also handles multi-step wording, calendar rollover, and class-level medical reading. Prices come from `configs/prices.json`. Local calls are GPU-seconds times an hourly rate. The large tier is priced as a hosted API. Nothing here is a measurement of Qwen, Gemma, or a frontier model.

## Run it

```bash
pip install -r requirements.txt
python -m neuroroute
```

Open [http://127.0.0.1:8742](http://127.0.0.1:8742). The server listens on localhost so a live API key stays on this machine. Set `NEUROROUTE_HOST=0.0.0.0` only if you mean to share it. The chips on the left are the demo: a capital, two refund policies, a pencil count, the same count forced onto the small model, two medicine questions, an unknown company, a receipt, a medicine label, and a spoken question.

A Streamlit view of the same planner:

```bash
streamlit run neuroroute/dashboard.py --server.port 8743 --server.address 127.0.0.1
```

## What a run shows

- **Capital of Japan.** The small model answers. Reference latency stays near a tenth of a second on the price card.
- **Northwind and Harbor.** Retrieval, then the medium model. Both windows are in the answer.
- **Pencil count.** The opening path includes the code tool, which is a whitelist arithmetic walker. Names, calls, and imports are rejected.
- **Start that count on the small model.** The samples disagree on the number, so the next step is the code tool, and the run stops on the sandbox result.
- **Blood thinner and painkiller.** Retrieval, the large model, then the verifier. The answer says not to combine them and tells the reader to ask a clinician.
- **Zephyr Labs.** The corpus has no such company. The run abstains instead of borrowing another shop's window.
- **Receipt and label.** A grid reader, calibrated to the bundled JetBrains Mono plaques, reads the image. A photo that is not on that grid is passed to Tesseract when the binary is installed.
- **Spoken question.** faster-whisper transcribes the clip when it is installed. The bundled clip also has a transcript already checked with that model, used only if the acoustic model cannot load.

## The rehearsal

`data/study.json` is the test cut: 500 questions held out from the 600 used to fit the estimator and the 300 used to choose lambdas and thresholds. Rebuild it with:

```bash
python -m neuroroute.build
```

On the current test cut, NeuroRoute matches the fixed heavy pipeline (retrieve, large model, verifier) and spends about a quarter of the money and a quarter of the reference latency. It beats hand-written rules, a small-medium-large cascade, and a random choice under the same cost cap. Reference latency is the price card, not a live GPU. The easy-path target of 120 ms is realistic only for a warm local model or a cache hit; the study does not pretend otherwise.

## Live models

Leave the default alone unless you want real calls. Set `NEUROROUTE_BACKEND=live`, then pick a provider.

**OpenRouter (recommended).** Set `OPENROUTER_API_KEY` in the environment. Never put it in a file or commit it. Every tier is an open-weights model from a different family, and each call's latency, tokens, and cost come from the response:

| Tier | Default model | Override |
| --- | --- | --- |
| small | `mistralai/ministral-3b-2512` | `NEUROROUTE_SMALL_MODEL` |
| medium | `qwen/qwen3-30b-a3b-instruct-2507` | `NEUROROUTE_MEDIUM_MODEL` |
| large | `moonshotai/kimi-k2.6` | `NEUROROUTE_LARGE_MODEL` |
| verifier | `google/gemma-4-26b-a4b-it` | `NEUROROUTE_VERIFIER_MODEL` |

Retrieval (BM25), the code tool, vision (plaque reader), and speech (faster-whisper) stay local. The verifier is a different family from every solver. Tool-backed answers are still checked against the tool result by rule.

**Ollama and an OpenAI-compatible host.** Without an OpenRouter key, small, medium, and the verifier go to `OLLAMA_HOST` (default `http://127.0.0.1:11434`), and the large tier uses `OPENAI_BASE_URL` and `OPENAI_API_KEY`.

In live mode the fused confidence was fitted on the simulated tiers, so treat it as approximate. Agreement across the three samples compares final numbers, polarity, and word overlap instead of exact strings, because real models word things differently. Token log-probabilities are not requested, so that signal is a constant.

### Live benchmark

```bash
OPENROUTER_API_KEY=... NEUROROUTE_BACKEND=live python -m neuroroute.live_eval --per-kind 6 --high 6
```

This runs a stratified 42-question slice of the held-out test cut through NeuroRoute, the fixed heavy pipeline (retrieve, large, verifier), and always-medium. The result is saved in `data/live_eval.json` and shown on the Study page. Paraphrased answers that miss the string match are graded by a separate judge model (`meta-llama/llama-3.3-70b-instruct`).

| Method | Accuracy | Mean cost | Median latency | p95 latency |
| --- | --- | --- | --- | --- |
| NeuroRoute | 97.6% | $0.00047 | 1.39 s | 13.2 s |
| Fixed heavy pipeline | 95.2% | $0.00137 | 2.51 s | 11.7 s |
| Always medium | 73.8% | $0.00012 | 1.03 s | 6.3 s |

NeuroRoute is 2.4 points above the heavy pipeline (95% interval -4.8 to +11.9), at 35% of its cost (interval 19% to 53%) and 55% of its median latency. The slice is small, so the intervals are wide, and tail latency is not better because escalations and slow provider calls land in the tail. The price gap between tiers decides the saving. With `openai/gpt-oss-120b` as the large tier (about $0.03 per million input tokens, close to the medium model) NeuroRoute cost 1.15 times the heavy pipeline, so there was no saving.

Documents are passed as untrusted data. The code tool never executes model output; it only folds a whitelisted arithmetic tree, adds days with `datetime.date`, or applies the word-problem templates. Corrective search rewrites the query and searches the local corpus again. It does not fetch a URL from the question.

## Layout

```
neuroroute/
  gateway.py     modality and risk
  features.py    estimator features
  loop.py        the controller
  solvers.py     the simulated tiers and the verifier
  retrieve.py    BM25 over neuroroute/corpus
  sandbox.py     arithmetic and dates
  ocr.py         plaque reader, then Tesseract
  asr.py         faster-whisper, with a checked cache for the demo clip
  build.py       train, calibrate, score the test cut once
  live.py        OpenRouter, Ollama, and OpenAI-compatible calls
  live_eval.py   real-model benchmark on a held-out slice
  server.py      the console
  dashboard.py   Streamlit
configs/prices.json
data/runtime.json   fitted estimator, fuse, thresholds
data/study.json     test-cut table
data/live_eval.json real-model benchmark
```

JetBrains Mono is included under `neuroroute/assets/fonts/` for the plaques. It is Apache-2.0; the license is beside the file.
