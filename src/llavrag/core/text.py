"""Text normalisation and tokenisation for the lexical index (own code).

tokens(): lower case, compatibility-decompose and drop combining marks (accent fold), split into Unicode word runs; runs of CJK
ideographs / kana / hangul become jieba words when mode == "jieba" (and jieba is importable), else overlapping character bigrams
(single characters for 1-character runs). The same function is used for documents and queries, so they always agree."""
from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]+")

# A small English function-word list (own selection). Used only to drop query terms, never at indexing time.
STOPWORDS = frozenset("""
a an the of in on at to for from by with and or but nor so yet is are was were be been being am as that this these those it its
into onto than then which who whom whose what when where why how did does do done has have had having not no there their theirs
they them he she his her hers him i you we our ours your yours my me us about after before over under between during through up
down out off again further once all any both each few more most other some same very can could will would shall should may might
must just also if while per via whether also own such only too
""".split())


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


_jieba = None


def _jieba_cut(run: str) -> list[str]:
    global _jieba
    if _jieba is None:
        try:
            import jieba  # MIT licence; only for CJK text
            jieba.setLogLevel(60)
            _jieba = jieba
        except Exception:  # not installed -> bigrams
            _jieba = False
    if not _jieba:
        return _bigrams(run)
    return [w for w in _jieba.cut(run) if w.strip()]


def _bigrams(run: str) -> list[str]:
    if len(run) == 1:
        return [run]
    return [run[i:i + 2] for i in range(len(run) - 1)]


def tokens(text: str, cjk: str = "bigram") -> list[str]:
    out: list[str] = []
    for m in _WORD.finditer(fold(text or "")):
        word = m.group(0)
        if not _CJK.search(word):
            out.append(word)
            continue
        pos = 0
        for c in _CJK.finditer(word):
            if c.start() > pos:
                out.append(word[pos:c.start()])
            out.extend(_jieba_cut(c.group(0)) if cjk == "jieba" else _bigrams(c.group(0)))
            pos = c.end()
        if pos < len(word):
            out.append(word[pos:])
    return out


def query_terms(text: str, cjk: str = "bigram", stopwords: bool = True) -> list[str]:
    """Distinct query terms in first-occurrence order (stopwords dropped when asked; never returns an empty list for a
    non-empty question: if everything is a stopword, the stopwords are kept)."""
    seen, out = set(), []
    toks = tokens(text, cjk)
    for t in toks:
        if t in seen:
            continue
        seen.add(t)
        if stopwords and t in STOPWORDS:
            continue
        if len(t) == 1 and t.isascii() and not t.isdigit():  # "s" of "Messi's", stray initials
            continue
        out.append(t)
    if not out:
        out = list(dict.fromkeys(toks))
    return out


_NAME_WORD = re.compile(r"[^\W\d_][\w'’\-]*\.?", re.UNICODE)
_CONNECT = frozenset("of the de del della la le les von van der den da di du dos das y and".split())


def name_spans(text: str, max_words: int = 4, min_chars: int = 3) -> set[str]:
    """Lower-cased spans of 1..max_words consecutive capitalised words (lower-case connectors such as "of", "de", "von" are
    allowed inside a run), all sub-spans of each maximal run that start and end with a capitalised word, >= min_chars and not
    made of stopwords only. A word ending in "." (not a one-letter initial) ends the run."""
    out: set[str] = set()
    run: list[tuple[str, bool]] = []

    def flush():
        while run and not run[-1][1]:
            run.pop()
        n = len(run)
        for i in range(n):
            if not run[i][1]:
                continue
            for j in range(i + 1, min(n, i + max_words) + 1):
                if not run[j - 1][1]:
                    continue
                words = [w for w, _ in run[i:j]]
                s = " ".join(words)
                if len(s) >= min_chars and not all(w.lower() in STOPWORDS for w in words):
                    out.add(s.lower())
        run.clear()

    last_end = None
    for m in _NAME_WORD.finditer(text or ""):
        raw = m.group(0)
        word = raw.rstrip(".")
        gap = text[last_end:m.start()] if last_end is not None else ""
        if run and gap.strip() != "":
            flush()
        cap = word[:1].isupper()
        if cap:
            run.append((word, True))
        elif run and word.lower() in _CONNECT:
            run.append((word, False))
        else:
            flush()
        if raw.endswith(".") and len(word) > 1:
            flush()
        last_end = m.end()
    flush()
    return out
