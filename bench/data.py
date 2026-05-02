from __future__ import annotations

import urllib.request
from pathlib import Path

# A small UD test-treebank set covering distinct morphological regimes:
#   en — analytic, sparse features
#   es — fusional, rich agreement
#   ru — fusional, very rich features
#   tr — agglutinative
#   fi — agglutinative
UD_TREEBANKS: dict[str, tuple[str, str]] = {
    "en": ("UD_English-EWT",      "en_ewt-ud-test.conllu"),
    "es": ("UD_Spanish-GSD",      "es_gsd-ud-test.conllu"),
    "ru": ("UD_Russian-GSD",      "ru_gsd-ud-test.conllu"),
    "tr": ("UD_Turkish-IMST",     "tr_imst-ud-test.conllu"),
    "fi": ("UD_Finnish-TDT",      "fi_tdt-ud-test.conllu"),
    "zh": ("UD_Chinese-GSDSimp",  "zh_gsdsimp-ud-test.conllu"),
    "ja": ("UD_Japanese-GSD",     "ja_gsd-ud-test.conllu"),
}

DATA_DIR = Path(__file__).parent / "data"


def fetch_test_set(lang: str, branch: str = "master") -> Path:
    if lang not in UD_TREEBANKS:
        raise KeyError(f"unsupported lang {lang!r}; add it to UD_TREEBANKS")
    repo, fname = UD_TREEBANKS[lang]
    out = DATA_DIR / fname
    if out.exists():
        return out
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/UniversalDependencies/{repo}/{branch}/{fname}"
    urllib.request.urlretrieve(url, out)
    return out
