# quick-morphology

Side-by-side benchmark of UD morphological taggers on UD test treebanks.
Same gold raw text, character-span-based scoring, server-shape latency probes.

Runners wired up:

- `udpipe1` — `ufal.udpipe` SWIG bindings, in-process. Shallow GRU + perceptron.
- `stanza` — Stanford NLP, neural BiLSTM tokenizer + tagger + lemmatizer.
- `trankit` — adapter-tuned XLM-RoBERTa. Code is wired but its weights
  download from `nlp.uoregon.edu`, which is regularly unreachable; works fine
  on networks that can reach that host.
- `udtube` — your repo, via `udtube predict` subprocess. Bring your own
  checkpoint + config.

## Install

```bash
uv sync --extra udpipe1                          # ~5 MB, no torch
uv sync --extra udpipe1 --extra stanza           # adds torch, ~700 MB
uv sync --extra udpipe1 --extra stanza --extra trankit
uv sync --extra udtube
```

Python 3.12 is the venv default. ufal-udpipe segfaults on 3.13 (SWIG ABI
mismatch); pinned to `<3.13`. Trankit on 3.12 needs a small dataclass patch
in its vendored `adapter_transformers` (`invertible_adapter` field has a
mutable default) — covered in `pyproject` extras (six is added) but the
patch itself is not auto-applied.

## Models

UDPipe 1 — LINDAT bitstream URLs return HTML. Use the `jwijffels` mirror:

```bash
mkdir -p models
BASE="https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/master/inst/udpipe-ud-2.5-191206"
for m in english-ewt russian-gsd chinese-gsdsimp japanese-gsd; do
  curl -fL -o "models/$m.udpipe" "$BASE/$m-ud-2.5-191206.udpipe"
done
```

Stanza — `stanza.download(lang, processors=...)`. ~250–500 MB per language,
cached under `~/.cache/stanza`.

Trankit — first `Pipeline(lang)` call downloads XLM-R base (~1.1 GB, shared)
+ language adapters (~50 MB each) from `nlp.uoregon.edu`.

UDTube — bring your own checkpoint and config.

## Run

End-to-end accuracy + throughput:

```bash
uv run python -m bench.main --lang zh \
  --runner "udpipe1:model=models/chinese-gsdsimp.udpipe,tokenize=true" \
  --runner "stanza:lang=zh-hans"
```

Server-shape latency + memory probe:

```bash
uv run python -m bench.server_probe --lang ja \
  --runner "stanza:lang=ja" --shapes 1,5,20 --iters 100
```

## Metrics

Scoring is character-span-based against the gold raw text (the standard
CoNLL-2018 convention). A predicted token aligns to a gold token iff their
`(start, end)` char spans match exactly. UPOS / Lemma / UFeats accuracy is
computed on aligned tokens. Tokenization F1 is computed from the alignment
counts.

- `tok_f1` — tokenization F1, the headline metric for zh/ja since they have
  no whitespace.
- `upos_acc`, `lemma_acc` — exact match on aligned tokens.
- `feats_exact` — full `Key=Val|Key=Val` string match.
- `feats_macro_f1` — per-feature (Gender, Number, Tense, …) F1, macro-averaged
  across the feature inventory in the test set. This is the metric to watch
  for tracking concept-vs-conjugation knowledge separately, since each
  feature is its own knowledge unit.

## Results

All numbers below: single CPU thread, AMD Ryzen 9 7950X3D, no GPU, no parser,
UD 2.5 models for UDPipe / Stanza 1.11 default packages, full UD test sets.

### Accuracy (full test set)

| lang | treebank (tokens) | runner       | tok_f1 | upos | lemma | feats_exact | feats_macro_f1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| en   | EWT (25 094)      | udpipe1      | 1.00   | 0.94 | 0.94  | 0.84        | 0.62 |
| ru   | GSD (11 385)      | udpipe1      | 1.00   | 0.95 | 0.93  | 0.86        | 0.80 |
| zh   | GSDSimp (12 010)  | udpipe1+tok  | 0.91   | 0.88 | 0.995 | 0.98        | 0.77 |
| zh   | GSDSimp (12 010)  | stanza       | **0.94** | **0.96** | **0.998** | **0.98** | **0.83** |
| ja   | GSD (13 034)      | udpipe1+tok  | 0.86   | 0.91 | 0.85  | 0.97        | 0.00 |
| ja   | GSD (13 034)      | stanza       | **0.97** | **0.99** | **0.99**  | **1.00** | **0.99** |

UDPipe Japanese's `feats_macro_f1 = 0.00` is real, not a parsing bug —
UDPipe consistently predicts feature values that don't match gold (false
positives across the inventory), so per-feature F1 zeroes out. Lemma at 0.85
is also weak: many tokens are returned with `lemma = "_"`. For zh/ja you do
not want UDPipe.

### Server-shape (cold start, RAM, latency)

| lang | runner  | RSS    | cold start | p50 (1 sent)  | p99 (1 sent) | p50 (5 sent)   | p50 (20 sent)  |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| zh   | udpipe1 | 87 MB  | 1.0 s      |  0.6 ms (11 t)|  1.3 ms      |  7 ms (89 t)   |  42 ms (544 t) |
| zh   | stanza  | 1.07 GB| 10.0 s     | 60 ms         | 78 ms        | 460 ms         | 2.4 s          |
| ja   | udpipe1 | 95 MB  | 1.1 s      |  2.0 ms (33 t)|  3.4 ms      |  9 ms (97 t)   |  32 ms (331 t) |
| ja   | stanza  | 885 MB | 8.9 s      | 158 ms        | 182 ms       | 475 ms         | 1.7 s          |

Sustained throughput, single core: UDPipe ≈ 10 000–13 000 tok/s; Stanza
≈ 200 tok/s. Roughly a 50× gap on CPU.

## Picking one for a server

For Chinese and Japanese specifically, **Stanza is the right choice** — the
accuracy delta is large enough that UDPipe's wrong tokenization cascades
into bad lemmas and useless features, which would be visible to your users.
For analytic / whitespace-tokenized languages (English, Spanish, Russian,
…) UDPipe is the practical pick: 50× faster, 10× less RAM, and within a
couple of points of Stanza on UPOS.

A reasonable hybrid for a multi-language morphology server:

- **zh, ja, ko, ar:** Stanza, lazy-loaded per language with a TTL cache
  (cold start ~10 s, RAM ~1 GB each).
- **en, es, fr, de, it, pt, ru, …:** UDPipe 1, all preloaded (~100 MB each).
- One worker process per CPU core; each worker holds the language models it
  serves. With 8 cores and ~10 languages, an 8 GB box runs comfortably.
- A **GPU** gives Stanza a 10–50× throughput boost; only worth it if you're
  doing batch ingestion rather than per-user requests.

For per-request latency the picture is:

- UDPipe sentence: ~1–2 ms — invisible behind any network round-trip.
- Stanza sentence: ~60–160 ms — fine for interactive use.
- Stanza paragraph (~200 tokens): ~1 s — acceptable for SRS / review flows,
  too slow for autocomplete-style interactions.

## Adding a runner

Implement `Runner` in `bench/runners.py` (`load()` + `predict(list[Sentence]) -> list[Sentence]`)
and add a branch in `build_runner()` in `bench/main.py`. Predicted tokens
should carry forms only — character spans are computed against the gold
raw text, so `space_after` on predictions is unused.
