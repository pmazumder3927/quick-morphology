from __future__ import annotations

from collections import Counter

from .runners import Sentence, char_spans_in


def parse_feats(feats: str) -> dict[str, str]:
    if not feats or feats == "_":
        return {}
    return dict(item.split("=", 1) for item in feats.split("|") if "=" in item)


def score(gold: list[Sentence], pred: list[Sentence]) -> dict[str, float | int]:
    """Character-span-based evaluation that handles tokenization mismatch.

    A predicted token is "aligned" iff its (start, end) char span exactly
    matches a gold token's span in the reconstructed raw text. Tokenization F1
    is computed from these alignments. UPOS / Lemma / Feats accuracy is
    measured only on aligned tokens (the standard CoNLL-2018 convention).
    """
    if len(gold) != len(pred):
        raise ValueError(f"sentence count mismatch: gold={len(gold)} pred={len(pred)}")

    gold_total = pred_total = aligned = 0
    upos_ok = lemma_ok = feats_ok = 0
    feat_tp: Counter[str] = Counter()
    feat_fp: Counter[str] = Counter()
    feat_fn: Counter[str] = Counter()

    for gs, ps in zip(gold, pred):
        ref = gs.raw_text
        g_spans = char_spans_in(ref, gs.tokens)
        p_spans = char_spans_in(ref, ps.tokens)
        gold_total += len(g_spans)
        pred_total += len(p_spans)

        g_by_span = {s: t for s, t in zip(g_spans, gs.tokens) if s is not None}
        p_by_span = {s: t for s, t in zip(p_spans, ps.tokens) if s is not None}
        common = set(g_by_span) & set(p_by_span)
        aligned += len(common)

        for sp in common:
            gt, pt = g_by_span[sp], p_by_span[sp]
            if gt.upos == pt.upos:
                upos_ok += 1
            if gt.lemma == pt.lemma:
                lemma_ok += 1
            if gt.feats == pt.feats:
                feats_ok += 1
            gf, pf = parse_feats(gt.feats), parse_feats(pt.feats)
            for k, v in gf.items():
                if pf.get(k) == v:
                    feat_tp[k] += 1
                else:
                    feat_fn[k] += 1
            for k, v in pf.items():
                if gf.get(k) != v:
                    feat_fp[k] += 1

    feat_f1: dict[str, float] = {}
    for k in set(feat_tp) | set(feat_fn) | set(feat_fp):
        tp, fp, fn = feat_tp[k], feat_fp[k], feat_fn[k]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        feat_f1[k] = 2 * p * r / (p + r) if p + r else 0.0

    tok_p = aligned / pred_total if pred_total else 0.0
    tok_r = aligned / gold_total if gold_total else 0.0
    tok_f1 = 2 * tok_p * tok_r / (tok_p + tok_r) if (tok_p + tok_r) else 0.0
    den = aligned or 1

    return {
        "gold_tokens": gold_total,
        "pred_tokens": pred_total,
        "aligned_tokens": aligned,
        "tok_f1": tok_f1,
        "upos_acc": upos_ok / den,
        "lemma_acc": lemma_ok / den,
        "feats_exact": feats_ok / den,
        "feats_macro_f1": sum(feat_f1.values()) / len(feat_f1) if feat_f1 else 0.0,
    }
