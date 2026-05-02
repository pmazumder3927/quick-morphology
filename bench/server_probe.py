"""Server-shape measurements for UDPipe 1.

Reports things a server operator actually cares about, distinct from
treebank-style throughput:

  - cold-start: import + Model.load + Pipeline construction
  - per-request latency at typical request shapes (1, 5, 20 sentences)
  - sustained single-thread throughput
  - resident memory after model load
"""
from __future__ import annotations

import argparse
import os
import resource
import statistics
import time

from .data import fetch_test_set
from .main import build_runner
from .runners import parse_conllu


def rss_mb() -> float:
    # ru_maxrss is KB on Linux, bytes on macOS — we're on Linux here.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs_sorted = sorted(xs)
    k = max(0, min(len(xs_sorted) - 1, int(round((p / 100) * (len(xs_sorted) - 1)))))
    return xs_sorted[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--runner", required=True,
                    help='runner spec, same shape as bench.main, e.g. '
                         '"udpipe1:model=models/english-ewt.udpipe" or '
                         '"stanza:lang=zh-hans"')
    ap.add_argument("--shapes", default="1,5,20",
                    help="comma-separated request sizes (sentences per call)")
    ap.add_argument("--iters", type=int, default=200,
                    help="requests per shape for latency stats")
    args = ap.parse_args()

    rss_before = rss_mb()
    t_import = time.perf_counter()
    runner = build_runner(args.runner)
    t0 = time.perf_counter()
    runner.load()
    t_load = time.perf_counter() - t0
    t_total_cold = time.perf_counter() - t_import
    rss_after = rss_mb()

    print(f"# runner: {args.runner}")
    print(f"cold_start_total_s  {t_total_cold:.3f}")
    print(f"  model_load_s      {t_load:.3f}")
    print(f"rss_before_mb       {rss_before:.1f}")
    print(f"rss_after_load_mb   {rss_after:.1f}")
    print(f"resident_model_mb   {rss_after - rss_before:.1f}")
    print()

    test = parse_conllu(fetch_test_set(args.lang).read_text())
    if not test:
        raise SystemExit("no test data")

    # Warm the pipeline.
    runner.predict(test[:5])

    shapes = [int(x) for x in args.shapes.split(",") if x.strip()]
    print(f"{'sents/req':>10}  {'tokens/req':>10}  {'p50_ms':>8}  {'p95_ms':>8}  {'p99_ms':>8}  {'tok/s':>10}")
    for n in shapes:
        batch = (test * ((n // len(test)) + 1))[:n]
        ntok = sum(len(s.tokens) for s in batch)
        lat = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            runner.predict(batch)
            lat.append((time.perf_counter() - t0) * 1000.0)
        p50 = statistics.median(lat)
        p95 = percentile(lat, 95)
        p99 = percentile(lat, 99)
        # sustained throughput = total tokens processed / total wall time
        tok_s = (ntok * args.iters) / (sum(lat) / 1000.0)
        print(f"{n:>10}  {ntok:>10}  {p50:>8.2f}  {p95:>8.2f}  {p99:>8.2f}  {tok_s:>10.0f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
