# quick-morphology

benchmark of UD morphological taggers on UD test treebanks, plus latency and memory numbers for running them behind a server.

every tagger gets the same gold raw text and is scored by character span (the conll-2018 convention), so bad tokenization counts against it.

runners: `udpipe1`, `stanza`, `trankit`, `udtube`. treebanks set up in `bench/data.py`: `en es ru tr fi zh ja`.

## running

```bash
uv sync --extra udpipe1 --extra stanza
mkdir -p models
curl -fL -o models/chinese-gsdsimp.udpipe \
  "https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/master/inst/udpipe-ud-2.5-191206/chinese-gsdsimp-ud-2.5-191206.udpipe"
uv run python -m bench.main --lang zh \
  --runner "udpipe1:model=models/chinese-gsdsimp.udpipe,tokenize=true" \
  --runner "stanza:lang=zh-hans"
```

the test set downloads on first run and stanza fetches its own models. latency/memory probe:

```bash
uv run python -m bench.server_probe --lang ja --runner "stanza:lang=ja" --shapes 1,5,20 --iters 100
```

notes:

- the LINDAT udpipe model urls return html, so use the `jwijffels` mirror above (same naming for `english-ewt`, `russian-gsd`, `japanese-gsd`).
- stanza pulls in torch (~700 MB) and ~250-500 MB of models per language.
- trankit is wired up, but its weights come from `nlp.uoregon.edu`, which is often down. on python 3.12 it also needs a manual dataclass patch in its vendored `adapter_transformers`.
- udtube needs your own checkpoint: `--runner "udtube:ckpt=...,config=..."`.
- python is pinned `<3.13` because ufal-udpipe segfaults on 3.13.

## metrics

a predicted token matches a gold token if their `(start, end)` character spans are equal. everything except `tok_f1` is computed on matched tokens.

- `tok_f1`: tokenization f1. the one that matters for zh/ja.
- `upos_acc`, `lemma_acc`: exact match accuracy.
- `feats_exact`: the whole `Key=Val|Key=Val` string matches.
- `feats_macro_f1`: f1 per feature (Gender, Number, Tense, ...), averaged over the features in the test set.

## results

single cpu thread on a Ryzen 9 7950X3D, no gpu, no parser. ud 2.5 udpipe models, stanza 1.11 default packages, full test sets.

| lang | treebank (tokens) | runner      | tok_f1 | upos | lemma | feats_exact | feats_macro_f1 |
| :--- | :---------------- | :---------- | -----: | ---: | ----: | ----------: | -------------: |
| en   | EWT (25 094)      | udpipe1     | 1.00   | 0.94 | 0.94  | 0.84        | 0.62           |
| ru   | GSD (11 385)      | udpipe1     | 1.00   | 0.95 | 0.93  | 0.86        | 0.80           |
| zh   | GSDSimp (12 010)  | udpipe1+tok | 0.91   | 0.88 | 0.995 | 0.98        | 0.77           |
| zh   | GSDSimp (12 010)  | stanza      | 0.94   | 0.96 | 0.998 | 0.98        | 0.83           |
| ja   | GSD (13 034)      | udpipe1+tok | 0.86   | 0.91 | 0.85  | 0.97        | 0.00           |
| ja   | GSD (13 034)      | stanza      | 0.97   | 0.99 | 0.99  | 1.00        | 0.99           |

| lang | runner  | RSS     | cold start | p50 (1 sent)  | p99 (1 sent) | p50 (5 sent) | p50 (20 sent) |
| :--- | :------ | ------: | ---------: | ------------: | -----------: | -----------: | ------------: |
| zh   | udpipe1 | 87 MB   | 1.0 s      | 0.6 ms (11 t) | 1.3 ms       | 7 ms (89 t)  | 42 ms (544 t) |
| zh   | stanza  | 1.07 GB | 10.0 s     | 60 ms         | 78 ms        | 460 ms       | 2.4 s         |
| ja   | udpipe1 | 95 MB   | 1.1 s      | 2.0 ms (33 t) | 3.4 ms       | 9 ms (97 t)  | 32 ms (331 t) |
| ja   | stanza  | 885 MB  | 8.9 s      | 158 ms        | 182 ms       | 475 ms       | 1.7 s         |

throughput on one core: udpipe about 10 000-13 000 tok/s, stanza about 200 tok/s.

the 0.00 for udpipe japanese is real. it predicts feature values that never match gold, so per-feature f1 goes to zero. a lot of its japanese lemmas also come back as `_`.

for chinese and japanese, use stanza; udpipe's tokenization errors carry into everything else. it costs about 10x the ram, a ~10 s cold start and 60-160 ms per sentence. where udpipe tokenizes fine (en, ru) it's the cheap option.

## adding a runner

implement `Runner` in `bench/runners.py` (`load()` and `predict(list[Sentence]) -> list[Sentence]`) and add a branch to `build_runner()` in `bench/main.py`. predictions only need token forms; spans are computed against the gold text.
