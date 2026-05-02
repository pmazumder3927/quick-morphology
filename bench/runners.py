from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Token:
    form: str
    lemma: str = "_"
    upos: str = "_"
    feats: str = "_"
    space_after: bool = True  # False if MISC contains "SpaceAfter=No"


@dataclass
class Sentence:
    tokens: list[Token] = field(default_factory=list)

    @property
    def raw_text(self) -> str:
        """Reconstruct the original surface string, honoring SpaceAfter=No."""
        out: list[str] = []
        for i, t in enumerate(self.tokens):
            out.append(t.form)
            if t.space_after and i < len(self.tokens) - 1:
                out.append(" ")
        return "".join(out)


def parse_conllu(text: str) -> list[Sentence]:
    sentences: list[Sentence] = []
    cur = Sentence()
    for line in text.splitlines():
        if not line.strip():
            if cur.tokens:
                sentences.append(cur)
                cur = Sentence()
            continue
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 10:
            continue
        # skip multiword-token ranges (e.g. "1-2") and empty nodes ("1.1")
        if "-" in cols[0] or "." in cols[0]:
            continue
        misc = cols[9]
        space_after = "SpaceAfter=No" not in misc
        cur.tokens.append(Token(
            form=cols[1], lemma=cols[2], upos=cols[3],
            feats=cols[5], space_after=space_after,
        ))
    if cur.tokens:
        sentences.append(cur)
    return sentences


def to_conllu(sentences: list[Sentence], *, fields_only_form: bool = False) -> str:
    out: list[str] = []
    for s in sentences:
        for i, t in enumerate(s.tokens, 1):
            misc = "_" if t.space_after else "SpaceAfter=No"
            if fields_only_form:
                out.append(f"{i}\t{t.form}\t_\t_\t_\t_\t_\t_\t_\t{misc}")
            else:
                out.append(f"{i}\t{t.form}\t{t.lemma}\t{t.upos}\t_\t{t.feats}\t_\t_\t_\t{misc}")
        out.append("")
    return "\n".join(out) + "\n"


def char_spans_in(text: str, tokens: list[Token]) -> list[tuple[int, int] | None]:
    """Locate each token's span in `text`, greedy left-to-right.

    Robust to predicted tokens that don't carry SpaceAfter info (e.g. UDPipe
    horizontal output) — we score everything against the gold raw text so all
    runners share one reference frame. Returns None for tokens that can't be
    found within a small look-ahead window (resync attempt).
    """
    spans: list[tuple[int, int] | None] = []
    pos = 0
    for tok in tokens:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        end = pos + len(tok.form)
        if text[pos:end] == tok.form:
            spans.append((pos, end))
            pos = end
            continue
        j = text.find(tok.form, pos, pos + 50)
        if j >= 0:
            spans.append((j, j + len(tok.form)))
            pos = j + len(tok.form)
        else:
            spans.append(None)
            pos += 1
    return spans


class Runner(Protocol):
    name: str
    def load(self) -> None: ...
    def predict(self, gold: list[Sentence]) -> list[Sentence]: ...


# ---------------------------------------------------------------------------
# UDPipe 1 — in-process via SWIG bindings.
# ---------------------------------------------------------------------------

class UDPipe1Runner:
    """tokenize=True  → 'tokenizer' input (model segments raw text — needed for zh/ja)
    tokenize=False → 'horizontal' input (one whitespace-tokenized sentence per line)
    """

    def __init__(self, model_path: str, tokenize: bool = False):
        self.name = "udpipe1" + ("+tok" if tokenize else "")
        self.model_path = model_path
        self.tokenize_input = tokenize
        self._model = None  # keep alive — Pipeline holds raw pointer
        self._pipeline = None
        self._error_cls = None

    def load(self) -> None:
        from ufal.udpipe import Model, Pipeline, ProcessingError  # type: ignore
        self._model = Model.load(self.model_path)
        if self._model is None:
            raise RuntimeError(f"failed to load UDPipe model: {self.model_path}")
        in_fmt = "tokenizer" if self.tokenize_input else "horizontal"
        self._pipeline = Pipeline(
            self._model, in_fmt, Pipeline.DEFAULT, Pipeline.NONE, "conllu"
        )
        self._error_cls = ProcessingError

    def predict(self, gold: list[Sentence]) -> list[Sentence]:
        assert self._pipeline is not None and self._error_cls is not None
        if self.tokenize_input:
            # one raw sentence per line — UDPipe still re-segments internally,
            # we flatten back to one predicted sentence per gold sentence below.
            text = "\n".join(s.raw_text for s in gold)
        else:
            text = "\n".join(s.text_pretokenized() if hasattr(s, "text_pretokenized")
                             else " ".join(t.form for t in s.tokens) for s in gold)
        err = self._error_cls()
        out = self._pipeline.process(text, err)
        if err.occurred():
            raise RuntimeError(f"udpipe error: {err.message}")
        pred = parse_conllu(out)
        # If tokenizer mode produced a different sentence count, fold contiguous
        # predicted sentences into one per-gold-sentence bucket by character length.
        if self.tokenize_input and len(pred) != len(gold):
            pred = _refold_by_char_length(pred, gold)
        return pred


def _refold_by_char_length(pred: list[Sentence], gold: list[Sentence]) -> list[Sentence]:
    """Greedy regrouping: walk predicted tokens, emit a bucket whenever its
    cumulative form-length matches the corresponding gold raw_text length."""
    flat = [t for s in pred for t in s.tokens]
    out: list[Sentence] = []
    j = 0
    for g in gold:
        target = len(g.raw_text.replace(" ", ""))
        bucket: list[Token] = []
        acc = 0
        while j < len(flat) and acc < target:
            bucket.append(flat[j])
            acc += len(flat[j].form)
            j += 1
        out.append(Sentence(tokens=bucket))
    return out


# ---------------------------------------------------------------------------
# Stanza — neural pipeline (BiLSTM tokenizer + tagger + lemmatizer).
# ---------------------------------------------------------------------------

class StanzaRunner:
    def __init__(self, lang: str, use_gpu: bool = False, processors: str = "tokenize,pos,lemma"):
        self.name = f"stanza:{lang}"
        self.lang = lang
        self.use_gpu = use_gpu
        self.processors = processors
        self._nlp = None

    def load(self) -> None:
        import stanza  # type: ignore
        try:
            self._nlp = stanza.Pipeline(
                lang=self.lang, processors=self.processors,
                use_gpu=self.use_gpu, download_method=None, verbose=False,
            )
        except Exception:
            stanza.download(self.lang, processors=self.processors, verbose=False)
            self._nlp = stanza.Pipeline(
                lang=self.lang, processors=self.processors,
                use_gpu=self.use_gpu, verbose=False,
            )

    def predict(self, gold: list[Sentence]) -> list[Sentence]:
        assert self._nlp is not None
        out: list[Sentence] = []
        for g in gold:
            doc = self._nlp(g.raw_text)
            tokens: list[Token] = []
            for sent in doc.sentences:
                for w in sent.words:
                    feats = w.feats or "_"
                    lemma = w.lemma if w.lemma is not None else w.text
                    tokens.append(Token(
                        form=w.text, lemma=lemma,
                        upos=w.upos or "_", feats=feats,
                        # stanza marks SpaceAfter=No on tokens, not words
                        space_after=True,
                    ))
            # backfill space_after from token-level info
            self._fill_space_after(doc, tokens)
            out.append(Sentence(tokens=tokens))
        return out

    @staticmethod
    def _fill_space_after(doc, tokens: list[Token]) -> None:
        # walk doc tokens in order; their .misc may contain SpaceAfter=No.
        flat_misc: list[str | None] = []
        for sent in doc.sentences:
            for tok in sent.tokens:
                # one token can expand to multiple words; tag each word slot.
                for _ in tok.words:
                    flat_misc.append(tok.misc or "")
        for tk, misc in zip(tokens, flat_misc):
            if misc and "SpaceAfter=No" in misc:
                tk.space_after = False


# ---------------------------------------------------------------------------
# Trankit — adapter-tuned XLM-RoBERTa pipeline.
# ---------------------------------------------------------------------------

class TrankitRunner:
    def __init__(self, lang: str, gpu: bool = False, embedding: str = "xlm-roberta-base"):
        self.name = f"trankit:{lang}"
        self.lang = lang
        self.gpu = gpu
        self.embedding = embedding
        self._p = None

    def load(self) -> None:
        from trankit import Pipeline  # type: ignore
        self._p = Pipeline(self.lang, gpu=self.gpu, embedding=self.embedding)

    def predict(self, gold: list[Sentence]) -> list[Sentence]:
        assert self._p is not None
        out: list[Sentence] = []
        for g in gold:
            doc = self._p(g.raw_text)
            tokens: list[Token] = []
            for sent in doc["sentences"]:
                for tok in sent["tokens"]:
                    # trankit may emit multiword expansions under "expanded"
                    units = tok.get("expanded") or [tok]
                    for u in units:
                        tokens.append(Token(
                            form=u.get("text", ""),
                            lemma=u.get("lemma", u.get("text", "")) or "_",
                            upos=u.get("upos", "_") or "_",
                            feats=u.get("feats", "_") or "_",
                            space_after=not u.get("misc", "").__contains__("SpaceAfter=No"),
                        ))
            out.append(Sentence(tokens=tokens))
        return out


# ---------------------------------------------------------------------------
# UDTube — out-of-process via the udtube predict CLI.
# ---------------------------------------------------------------------------

class UDTubeRunner:
    def __init__(self, ckpt_path: str, config_path: str, device: str = "auto"):
        self.name = "udtube"
        self.ckpt_path = ckpt_path
        self.config_path = config_path
        self.device = device

    def load(self) -> None:
        which = subprocess.run(
            ["bash", "-lc", "command -v udtube"], capture_output=True, text=True
        )
        if which.returncode != 0:
            raise RuntimeError("udtube CLI not found on PATH")
        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(self.ckpt_path)
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(self.config_path)

    def predict(self, gold: list[Sentence]) -> list[Sentence]:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in.conllu")
            out_path = os.path.join(tmp, "out.conllu")
            with open(in_path, "w") as f:
                f.write(to_conllu(gold, fields_only_form=True))
            subprocess.run([
                "udtube", "predict",
                "--config", self.config_path,
                "--ckpt_path", self.ckpt_path,
                "--data.predict", in_path,
                "--prediction.path", out_path,
            ], check=True)
            with open(out_path) as f:
                return parse_conllu(f.read())
