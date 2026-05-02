from __future__ import annotations

import argparse
import json
import sys
import time

from .data import fetch_test_set
from .metrics import score
from .runners import (
    StanzaRunner, TrankitRunner, UDPipe1Runner, UDTubeRunner, parse_conllu,
)


def build_runner(spec: str):
    kind, _, args = spec.partition(":")
    parts = dict(p.split("=", 1) for p in args.split(",") if "=" in p)
    if kind == "udpipe1":
        return UDPipe1Runner(
            model_path=parts["model"],
            tokenize=parts.get("tokenize", "false").lower() in ("1", "true", "yes"),
        )
    if kind == "stanza":
        return StanzaRunner(
            lang=parts["lang"],
            use_gpu=parts.get("gpu", "false").lower() in ("1", "true", "yes"),
            processors=parts.get("processors", "tokenize,pos,lemma"),
        )
    if kind == "trankit":
        return TrankitRunner(
            lang=parts["lang"],
            gpu=parts.get("gpu", "false").lower() in ("1", "true", "yes"),
            embedding=parts.get("embedding", "xlm-roberta-base"),
        )
    if kind == "udtube":
        return UDTubeRunner(
            ckpt_path=parts["ckpt"],
            config_path=parts["config"],
            device=parts.get("device", "auto"),
        )
    raise ValueError(f"unknown runner kind: {kind!r}")


def fmt_table(rows: list[dict]) -> str:
    cols = ["runner", "tok_per_s", "load_s", "tok_f1", "upos_acc", "lemma_acc",
            "feats_exact", "feats_macro_f1", "aligned_tokens"]
    out = ["| " + " | ".join(cols) + " |",
           "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="UDPipe vs UDTube morphology benchmark on a UD test treebank."
    )
    ap.add_argument("--lang", default="en", help="UD language code (see data.UD_TREEBANKS)")
    ap.add_argument(
        "--runner", action="append", required=True,
        help='repeatable. e.g. --runner "udpipe1:model=models/english-ewt.udpipe" '
             'or --runner "udtube:ckpt=ckpts/en.ckpt,config=configs/en.yaml"',
    )
    ap.add_argument("--limit", type=int, default=None,
                    help="only score the first N gold sentences")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3,
                    help="report best-of-N wall time")
    args = ap.parse_args()

    test_path = fetch_test_set(args.lang)
    gold = parse_conllu(test_path.read_text())
    if args.limit:
        gold = gold[: args.limit]
    n_tokens = sum(len(s.tokens) for s in gold)
    print(f"# {args.lang}: {len(gold)} sentences, {n_tokens} tokens "
          f"({test_path.name})", file=sys.stderr)

    rows: list[dict] = []
    for spec in args.runner:
        runner = build_runner(spec)
        print(f"# loading {spec}", file=sys.stderr)
        t0 = time.perf_counter()
        runner.load()
        load_s = time.perf_counter() - t0

        warmup_batch = gold[: max(1, len(gold) // 10)]
        for _ in range(args.warmup):
            runner.predict(warmup_batch)

        times: list[float] = []
        pred = None
        for i in range(args.repeats):
            t0 = time.perf_counter()
            pred = runner.predict(gold)
            dt = time.perf_counter() - t0
            times.append(dt)
            print(f"#   run {i+1}/{args.repeats}: {dt:.3f}s", file=sys.stderr)
        wall = min(times)

        m = score(gold, pred or [])
        rows.append({
            "runner": runner.name,
            "spec": spec,
            "load_s": round(load_s, 3),
            "wall_s": round(wall, 3),
            "tok_per_s": round(n_tokens / wall, 1),
            "gold_tokens": m["gold_tokens"],
            "pred_tokens": m["pred_tokens"],
            "aligned_tokens": m["aligned_tokens"],
            "tok_f1": round(m["tok_f1"], 4),
            "upos_acc": round(m["upos_acc"], 4),
            "lemma_acc": round(m["lemma_acc"], 4),
            "feats_exact": round(m["feats_exact"], 4),
            "feats_macro_f1": round(m["feats_macro_f1"], 4),
        })

    print(json.dumps(rows, indent=2))
    print()
    print(fmt_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
