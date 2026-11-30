"""Untrusted text in model inputs.

Passage text comes from the indexed files and query text from the caller; both are data. A tokenizer matches its added
tokens (chat control tokens such as <|im_end|>, <|im_start|> or <think>) anywhere in its input, so such a string
written into a document would become the control token itself and could close the judge's prompt section early.
Before tokenization the judge and the embedder replace, in untrusted text, every added-token string of their tokenizer
that looks like markup (<...>, [...] or <|...|>) and every <|...|> sequence by one placeholder character (U+FFFD), in a
single left-to-right pass. The pass is linear in the text length, and because each match becomes a character that no
control token contains, no new control token can form from the pieces around it. Text without such strings is returned
unchanged (the same object), so model inputs on normal text are byte-identical to inputs built without this step."""
from __future__ import annotations

import re

_PIPE = r"<\|[^<>|\s]{1,64}\|>"
_MARKUP = re.compile(r"^(<[^<>\s]{1,64}>|\[[^\[\]\s]{1,64}\]|.*<\|.*\|>.*)$", re.S)


def _added_tokens(tok) -> list[str]:
    """Contents of the tokenizer's added tokens that are special or look like markup (never plain words/whitespace)."""
    for t in (tok, getattr(tok, "_tokenizer", None)):
        dec = getattr(t, "added_tokens_decoder", None)
        if isinstance(dec, dict) and dec:
            out = []
            for a in dec.values():
                s = getattr(a, "content", None) or str(a)
                if s and s.strip() == s and (getattr(a, "special", False) or _MARKUP.match(s)):
                    out.append(s)
            return out
    return []


def control_pattern(tok=None) -> re.Pattern:
    """One regex for a tokenizer's control strings (longest first) plus any <|...|> sequence."""
    alts = sorted(set(_added_tokens(tok)) if tok is not None else (), key=lambda s: (-len(s), s))
    return re.compile("|".join([re.escape(s) for s in alts] + [_PIPE]))


PLACEHOLDER = "\ufffd"


def strip_control(text: str, pattern: re.Pattern) -> str:
    """Untrusted text with every control string replaced by PLACEHOLDER (one pass; linear time)."""
    if not isinstance(text, str):
        return text
    out = pattern.sub(PLACEHOLDER, text)
    return text if out == text else out
