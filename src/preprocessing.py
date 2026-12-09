"""Text sanitation, Indonesian slang normalization, and FastText semantic expansion."""

from __future__ import annotations

import html
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SLANG_DICT: dict[str, str] = {
    # Common colloquial contractions
    "gw": "gue",
    "gua": "gue",
    "w": "gue",
    "lo": "kamu",
    "lu": "kamu",
    "elu": "kamu",
    "gk": "tidak",
    "ga": "tidak",
    "gak": "tidak",
    "g": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "kagak": "tidak",
    "kaga": "tidak",
    "bgt": "banget",
    "bngtt": "banget",
    "bngt": "banget",
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "u/": "untuk",
    "krn": "karena",
    "krna": "karena",
    "tp": "tapi",
    "tpi": "tapi",
    "sm": "sama",
    "sma": "sama",
    "org": "orang",
    "orng": "orang",
    "udh": "sudah",
    "udah": "sudah",
    "sdh": "sudah",
    "aja": "saja",
    "aj": "saja",
    "bkn": "bukan",
    "bknn": "bukan",
    "dr": "dari",
    "dri": "dari",
    "jg": "juga",
    "jga": "juga",
    "blm": "belum",
    "blom": "belum",
    "klo": "kalau",
    "kalo": "kalau",
    "gmn": "gimana",
    "gmna": "gimana",
    "emg": "memang",
    "emang": "memang",
    "msh": "masih",
    "bs": "bisa",
    "bsa": "bisa",
    "lg": "lagi",
    "lgi": "lagi",
    "ni": "ini",
    "trs": "terus",
    "trus": "terus",
    "abis": "habis",
    "abs": "habis",
    "dmn": "dimana",
    "dmna": "dimana",
    "knp": "kenapa",
    "knpa": "kenapa",
    "mksd": "maksud",
    "mksdnya": "maksudnya",
    "hrs": "harus",
    "ttg": "tentang",
    "zuzur": "jujur",
    "zuzurr": "jujur",
    "kmrn": "kemarin",
    "mlm": "malam",
    "skrg": "sekarang",
    "skrang": "sekarang",
    "gaboleh": "tidak boleh",
    "gboleh": "tidak boleh",
    "gapapa": "tidak apa-apa",
    "gpp": "tidak apa-apa",
    "gabisa": "tidak bisa",
    "gbisa": "tidak bisa",
    "gamau": "tidak mau",
    "gmau": "tidak mau",
    "tau": "tahu",
    "tw": "tahu",
    "dapet": "dapat",
    "bikin": "buat",
    "gini": "begini",
    "gitu": "begitu",
    # Colloquial profanity variants
    "anjg": "anjing",
    "anj": "anjing",
    "anying": "anjing",
    "anjir": "anjing",
    "anjrit": "anjing",
    "bgst": "bangsat",
    "gblk": "goblok",
    "gblok": "goblok",
    "goblog": "goblok",
    "kntl": "kontol",
    "mmk": "memek",
    "tlol": "tolol",
    "kmprt": "kampret",
    "brngsk": "brengsek",
    "lknt": "laknat",
    "bego": "bodoh",
    "bodo": "bodoh",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+|utm_\w+=\S+")
_RT_RE = re.compile(r"^rt\s+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_NON_ALNUM_RE = re.compile(r"[^\w\s.,!?;:\-]")
_STANDALONE_NUM_RE = re.compile(r"\b\d+\b")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Sanitize raw tweet text while preserving Indonesian linguistic context."""
    if not text:
        return ""

    cleaned = html.unescape(str(text)).lower()
    for token in ("\\\\n", "\\n", "\n", "\\\\r", "\\r", "\r", "\\\\t", "\\t", "\t"):
        cleaned = cleaned.replace(token, " ")

    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _RT_RE.sub("", cleaned)
    cleaned = _MENTION_RE.sub("", cleaned)
    cleaned = _HASHTAG_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("&amp;", " dan ").replace("&", " dan ")
    cleaned = _REPEAT_CHAR_RE.sub(r"\1", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = _STANDALONE_NUM_RE.sub("", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def normalize_slang(text: str, slang_dict: dict[str, str] | None = None) -> str:
    """Normalize informal Indonesian slang tokens using a lookup lexicon."""
    lexicon = SLANG_DICT if slang_dict is None else slang_dict
    return " ".join(lexicon.get(word, word) for word in text.split())


class FastTextExpander:
    """Top-N cosine-similarity lexical expander backed by FastText subword vectors."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        topn: int = 5,
        min_similarity: float = 0.70,
    ) -> None:
        self.model: Any = None
        self.wv: Any = None
        self.topn = topn
        self.min_similarity = min_similarity
        self._cache: dict[tuple[str, int, float], list[str]] = {}

        if model_path is not None:
            resolved = Path(model_path)
            if resolved.exists():
                self._load_model(resolved)
            else:
                logger.warning("FastText artifact not found at %s; expansion disabled.", resolved)

    def _load_model(self, model_path: Path) -> None:
        """Load FastText vectors from .kv, native Gensim .model, or Facebook .bin format."""
        try:
            from gensim.models import FastText, KeyedVectors
        except ImportError:
            logger.warning("gensim is not installed; FastText expansion disabled.")
            return

        if model_path.suffix == ".kv":
            self.wv = KeyedVectors.load(str(model_path))
            self.model = self.wv
            return

        try:
            self.model = FastText.load(str(model_path))
            self.wv = self.model.wv
            return
        except Exception:
            pass

        try:
            self.wv = KeyedVectors.load(str(model_path))
            self.model = self.wv
            return
        except Exception:
            pass

        try:
            from gensim.models.fasttext import load_facebook_model

            self.model = load_facebook_model(str(model_path))
            self.wv = self.model.wv
        except Exception as err:
            logger.warning("Failed to load FastText model at %s: %s", model_path, err)

    def get_similar_words(
        self,
        word: str,
        topn: int | None = None,
        min_similarity: float | None = None,
    ) -> list[str]:
        """Return cached top-N neighbor words exceeding the cosine similarity threshold."""
        if self.wv is None or len(word) < 2:
            return []

        n = self.topn if topn is None else topn
        min_sim = self.min_similarity if min_similarity is None else min_similarity
        cache_key = (word, n, min_sim)
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            neighbors = self.wv.most_similar(word, topn=n)
            filtered = [token for token, score in neighbors if score >= min_sim]
        except Exception:
            filtered = []

        self._cache[cache_key] = filtered
        return filtered

    def expand_text_for_tfidf(
        self,
        text: str,
        topn: int | None = None,
        min_similarity: float | None = None,
    ) -> str:
        """Append high-similarity neighbor tokens while preserving original document tokens."""
        if not text:
            return text

        words = text.split()
        expanded = list(words)
        for word in words:
            expanded.extend(self.get_similar_words(word, topn=topn, min_similarity=min_similarity))
        return " ".join(expanded)

    def expand_text(
        self,
        text: str,
        for_tfidf: bool = True,
        topn: int | None = None,
        min_similarity: float | None = None,
    ) -> str:
        """Expand text for TF-IDF vectorization or perform 1-to-1 OOV substitution."""
        if not text:
            return text
        if for_tfidf:
            return self.expand_text_for_tfidf(text, topn=topn, min_similarity=min_similarity)

        replaced: list[str] = []
        for word in text.split():
            sims = self.get_similar_words(word, topn=1, min_similarity=self.min_similarity)
            replaced.append(sims[0] if sims else word)
        return " ".join(replaced)


def preprocess_text(
    text: str | None,
    use_fasttext: bool = False,
    fasttext_expander: FastTextExpander | None = None,
) -> str:
    """Run full text sanitation, slang normalization, and optional FastText expansion."""
    cleaned = clean_text(text)
    normalized = normalize_slang(cleaned)
    if use_fasttext and fasttext_expander is not None:
        return fasttext_expander.expand_text(normalized)
    return normalized
