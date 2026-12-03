"""Feature extraction — a byte-for-byte port of hafiye's Go implementation
(scanner/util/fp.go). Any change here MUST be mirrored in Go, and vice versa;
the `parity` command produces a golden file the Go test suite checks against.

Go operates on the raw UTF-8 bytes of a string, so every function below works
on `bytes`, not `str`.
"""

import math
import re

from .context import CONTEXT_COLUMNS, compute_context

# Features of the extracted value itself.
VALUE_COLUMNS = [
    "len",
    "entropy",
    "letter_ratio",
    "digit_ratio",
    "code_like_symbol_ratio",
    "normal_symbol_ratio",
    "unique_ratio",
    "longest_same_char_run",
    "dot_chain_depth",
    "dash_chain_depth",
    "underscore_chain_depth",
    "like_function_call",
    "op_count",
    "has_string_concat",
    "has_closed_paranthesis_statement",
    "endswith_codelikespecial",
    "non_ascii_present",
    "common_ngram_ratio",
    "camel_transition_density",
    "class_change_ratio",
]

# Go's regexp `\s` is [\t\n\f\r ] (no \v), so it is spelled out explicitly.
_LIKE_FUNCTION_CALL_RE = re.compile(
    rb"(?:[A-Za-z_][A-Za-z0-9_]*)(?:\[[^\[\]]*\]|\.(?:[A-Za-z_][A-Za-z0-9_]*|\[[^\[\]]*\]))*[\t\n\f\r ]*\("
)
_CLOSED_PAREN_RE = re.compile(rb"\([^\(\)]*\)|\[[^\[\]]*\]|\{[^\{\}]*\}")

_TWO_CHAR_OPS = {
    b"||", b"&&", b"??", b"?:", b"==", b"!=", b"<=", b">=", b"->", b"=>", b"<<", b">>",
}
_CODE_LIKE_SYMBOLS = frozenset(b";({[,")

_COMMON_BIGRAMS = {
    b"th", b"he", b"in", b"er", b"an", b"re", b"on", b"at", b"en", b"nd",
    b"ti", b"es", b"or", b"te", b"of", b"to", b"it", b"is", b"st", b"as",
    b"hi", b"se", b"et", b"ou", b"ea", b"ng", b"ha",
}
_COMMON_TRIGRAMS = {
    b"the", b"and", b"ing", b"ion", b"ent", b"her", b"tha", b"ere", b"tio", b"for",
    b"nde", b"has", b"nce",
}

_STRING_CONCAT_PATTERNS = [
    b'+"', b'"+', b"+'", b"'+", b"+ +", b"+\t+", b"' + '", b'" + "',
]

# Runes for which Go's unicode.IsSpace returns true (used by strings.TrimSpace).
# Python's str.strip() differs (it also strips \x1c-\x1f).
_GO_SPACE = (
    "\t\n\v\f\r \u0085  "
    "           "
    "    　"
)


def go_trim_space(s: str) -> str:
    return s.strip(_GO_SPACE)


def normalize_value(raw: str) -> str:
    v = go_trim_space(raw)
    if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
        v = go_trim_space(v[1:-1])
    return v


def _go_to_lower(s: str) -> str:
    """strings.ToLower uses simple (1:1) case mapping; Python's str.lower uses
    full mapping. Only U+0130 differs in length, Go maps it to plain 'i'."""
    if s.isascii():
        return s.lower()
    out = []
    for c in s:
        lc = c.lower()
        if len(lc) != 1:
            lc = "i" if c == "İ" else c
        out.append(lc)
    return "".join(out)


def _is_letter(b: int) -> bool:
    return 65 <= b <= 90 or 97 <= b <= 122


def _is_digit(b: int) -> bool:
    return 48 <= b <= 57


def _is_lower(b: int) -> bool:
    return 97 <= b <= 122


def _is_upper(b: int) -> bool:
    return 65 <= b <= 90


def _entropy(b: bytes) -> float:
    if not b:
        return 0.0
    freq = [0] * 256
    for x in b:
        freq[x] += 1
    n = float(len(b))
    ent = 0.0
    for c in freq:  # iterate in byte order, same as Go, for identical summation
        if c == 0:
            continue
        p = c / n
        ent -= p * (math.log(p) / math.log(2))
    return ent


def _longest_same_char_run(b: bytes) -> int:
    if not b:
        return 0
    best = cur = 1
    for i in range(1, len(b)):
        if b[i] == b[i - 1]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def _camel_transition_density(b: bytes) -> float:
    if any(not _is_letter(x) for x in b):
        return 0.0
    if len(b) < 2:
        return 0.0
    trans = sum(1 for i in range(1, len(b)) if _is_lower(b[i - 1]) and _is_upper(b[i]))
    return trans / (len(b) - 1)


def _chain_depth(b: bytes, sep: bytes) -> int:
    best = cur = 0
    for p in b.split(sep):
        if not p:
            cur = 0
            continue
        cur += 1
        best = max(best, cur)
    return best


def _op_count(b: bytes) -> int:
    cnt = i = 0
    while i < len(b):
        if i + 1 < len(b) and b[i:i + 2] in _TWO_CHAR_OPS:
            cnt += 1
            i += 2
            continue
        i += 1
    return cnt


def _common_ngram_ratio(v: str) -> float:
    t = _go_to_lower(v).encode("utf-8")
    if len(t) < 2:
        return 0.0
    total = hit = 0
    for i in range(len(t) - 1):
        total += 1
        if t[i:i + 2] in _COMMON_BIGRAMS:
            hit += 1
    if len(t) >= 3:
        for i in range(len(t) - 2):
            total += 1
            if t[i:i + 3] in _COMMON_TRIGRAMS:
                hit += 1
    return hit / total if total else 0.0


def _char_class(x: int) -> str:
    if _is_letter(x):
        return "L"
    if _is_digit(x):
        return "D"
    return "O"


def _class_change_ratio(b: bytes) -> float:
    if len(b) < 2:
        return 0.0
    changes = 0
    prev = _char_class(b[0])
    for i in range(1, len(b)):
        cur = _char_class(b[i])
        if cur != prev:
            changes += 1
            prev = cur
    return changes / (len(b) - 1)


def compute_features(raw: str) -> list[float]:
    """Returns the value features in VALUE_COLUMNS order."""
    v = normalize_value(raw)
    b = v.encode("utf-8")
    n = len(b)
    if n == 0:
        return [0.0] * len(VALUE_COLUMNS)

    letters = sum(1 for x in b if _is_letter(x))
    digits = sum(1 for x in b if _is_digit(x))
    alnum = letters + digits
    code_like = sum(1 for x in b if x in _CODE_LIKE_SYMBOLS)

    return [
        float(n),
        _entropy(b),
        letters / n,
        digits / n,
        code_like / n,
        (n - alnum) / n,
        len(set(b)) / n,
        float(_longest_same_char_run(b)),
        float(_chain_depth(b, b".")),
        float(_chain_depth(b, b"-")),
        float(_chain_depth(b, b"_")),
        1.0 if _LIKE_FUNCTION_CALL_RE.search(b) else 0.0,
        float(_op_count(b)),
        1.0 if any(p in b for p in _STRING_CONCAT_PATTERNS) else 0.0,
        1.0 if _CLOSED_PAREN_RE.search(b) else 0.0,
        1.0 if b[-1] in _CODE_LIKE_SYMBOLS else 0.0,
        1.0 if any(x >= 0x80 for x in b) else 0.0,
        _common_ngram_ratio(v),
        _camel_transition_density(b),
        _class_change_ratio(b),
    ]


# Full model input: value features followed by context features (core/context.py).
FEATURE_COLUMNS = VALUE_COLUMNS + CONTEXT_COLUMNS


def compute_all(value: str, identifier: str = "", line: str = "", path: str = "") -> list[float]:
    """Model input vector in FEATURE_COLUMNS order."""
    return compute_features(value) + compute_context(value, identifier, line, path)
