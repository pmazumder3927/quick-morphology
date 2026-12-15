# quick-morphology

which ud morphology tagger do you actually want behind a server? i timed them so you don't have to.

| lang | runner  | tok_f1 | upos | feats_macro_f1 | RSS     | p50, 1 sentence |
| :--- | :------ | -----: | ---: | -------------: | ------: | --------------: |
| zh   | udpipe1 | 0.91   | 0.88 | 0.77           | 87 MB   | 0.6 ms          |
| zh   | stanza  | 0.94   | 0.96 | 0.83           | 1.07 GB | 60 ms           |
| ja   | udpipe1 | 0.86   | 0.91 | 0.00           | 95 MB   | 2.0 ms          |
| ja   | stanza  | 0.97   | 0.99 | 0.99           | 885 MB  | 158 ms          |

- **same gold raw text for every tagger**, scored by character span (the conll-2018 convention), so a bad tokenizer gets counted instead of hidden.
- **four runners behind one `--runner` flag**: udpipe 1, stanza, trankit, udtube.
- **a second probe for the server questions**: cold start, rss, and p50/p99 latency at 1 / 5 / 20 sentences per request.

## quickstart

```bash
uv sync --extra udpipe1 --extra stanza
mkdir -p models
curl -fL -o models/chinese-gsdsimp.udpipe \
  "https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/master/inst/udpipe-ud-2.5-191206/chinese-gsdsimp-ud-2.5-191206.udpipe"
uv run python -m bench.main --lang zh \
  --runner "udpipe1:model=models/chinese-gsdsimp.udpipe,tokenize=true" \
  --runner "stanza:lang=zh-hans"
```

the ud test set is fetched on first run, stanza downloads its own models, and you get json plus a markdown table on stdout. no env vars. treebanks wired up in `bench/data.py`: `en es ru tr fi zh ja`.

for the server-shaped numbers:

```bash
uv run python -m bench.server_probe --lang ja --runner "stanza:lang=ja" --shapes 1,5,20 --iters 100
```

## runners

- `udpipe1` — `ufal.udpipe` swig bindings, in-process. `uv sync --extra udpipe1` is ~5 MB and needs no torch. the LINDAT model urls return html, so use the `jwijffels` mirror above (same pattern for `english-ewt`, `russian-gsd`, `japanese-gsd`).
- `stanza` — neural tokenizer + tagger + lemmatizer. adds torch (~700 MB); models are ~250–500 MB per language under `~/.cache/stanza`.
- `trankit` — adapter-tuned xlm-roberta. wired up, but its weights download from `nlp.uoregon.edu`, which is regularly unreachable. on python 3.12 it also needs a small dataclass patch in its vendored `adapter_transformers` that is not auto-applied.
- `udtube` — runs `udtube predict` as a subprocess. bring your own checkpoint + config: `--runner "udtube:ckpt=...,config=..."`.

python is pinned `<3.13`: ufal-udpipe segfaults on 3.13.

## metrics

a predicted token aligns to a gold token iff their `(start, end)` character spans match exactly. everything else is computed on aligned tokens.

- `tok_f1` — tokenization f1. the headline number for zh/ja, which have no whitespace.
- `upos_acc`, `lemma_acc` — exact match.
- `feats_exact` — the full `Key=Val|Key=Val` string matches.
- `feats_macro_f1` — f1 per feature (Gender, Number, Tense, …), macro-averaged over the features in the test set.

## results

single cpu thread, AMD Ryzen 9 7950X3D, no gpu, no parser. ud 2.5 models for udpipe, stanza 1.11 default packages, full ud test sets.

| lang | treebank (tokens) | runner      | tok_f1 | upos | lemma | feats_exact | feats_macro_f1 |
| :--- | :---------------- | :---------- | -----: | ---: | ----: | ----------: | -------------: |
| en   | EWT (25 094)      | udpipe1     | 1.00   | 0.94 | 0.94  | 0.84        | 0.62           |
| ru   | GSD (11 385)      | udpipe1     | 1.00   | 0.95 | 0.93  | 0.86        | 0.80           |
| zh   | GSDSimp (12 010)  | udpipe1+tok | 0.91   | 0.88 | 0.995 | 0.98        | 0.77           |
| zh   | GSDSimp (12 010)  | stanza      | 0.94   | 0.96 | 0.998 | 0.98        | 0.83           |
| ja   | GSD (13 034)      | udpipe1+tok | 0.86   | 0.91 | 0.85  | 0.97        | 0.00           |
| ja   | GSD (13 034)      | stanza      | 0.97   | 0.99 | 0.99  | 1.00        | 0.99           |

| lang | runner  | RSS     | cold start | p50 (1 sent)   | p99 (1 sent) | p50 (5 sent) | p50 (20 sent)  |
| :--- | :------ | ------: | ---------: | -------------: | -----------: | -----------: | -------------: |
| zh   | udpipe1 | 87 MB   | 1.0 s      | 0.6 ms (11 t)  | 1.3 ms       | 7 ms (89 t)  | 42 ms (544 t)  |
| zh   | stanza  | 1.07 GB | 10.0 s     | 60 ms          | 78 ms        | 460 ms       | 2.4 s          |
| ja   | udpipe1 | 95 MB   | 1.1 s      | 2.0 ms (33 t)  | 3.4 ms       | 9 ms (97 t)  | 32 ms (331 t)  |
| ja   | stanza  | 885 MB  | 8.9 s      | 158 ms         | 182 ms       | 475 ms       | 1.7 s          |

sustained throughput on one core: udpipe ≈ 10 000–13 000 tok/s, stanza ≈ 200 tok/s.

udpipe japanese's `feats_macro_f1 = 0.00` is real, not a parsing bug: it consistently predicts feature values that don't match gold, so per-feature f1 zeroes out. its lemma score is weak too, with many tokens coming back as `lemma = "_"`.

## so which one

for chinese and japanese, stanza. udpipe's tokenization misses cascade into the tags and features, and that is the part users see. you pay for it: roughly 10× the ram, a ~10 s cold start, and 60–160 ms per sentence instead of 2 ms or less. where udpipe tokenizes cleanly (`tok_f1` 1.00 on en and ru above) it is the cheap option.

## adding a runner

implement `Runner` in `bench/runners.py` (`load()` + `predict(list[Sentence]) -> list[Sentence]`) and add a branch to `build_runner()` in `bench/main.py`. predicted tokens only need forms; character spans are computed against the gold raw text.
