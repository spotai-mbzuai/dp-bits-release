# Derived from FORGE (https://github.com/sasy-labs/forge, Copyright 2026 FORGE Authors) and SASY
# (https://github.com/sasy-labs/sasy, Copyright 2026 Sasy, Inc.), both under the Apache License, Version 2.0.
# Changed: rewritten from C++ in Python for the DP-Bits agent. See LICENSE and NOTICE.
"""Exact Python port of the custom Souffle functors of the AgentDojo policy, and of the SASY JSON functors it uses.

Sources (read only, never compiled or run here), in FORGE at commit ecc5ff9f7576f2669249609d9002c07674947913 and SASY at
commit 6dedd2bc15da491d14ec07f87c0f1ef4d339efd6 (forge_policy.py names the files and their hashes):
  src/experiments/agentdojo/policies/agentdojo_functors_impl.h   namespace adj: the pure helpers (ported as _name)
  src/experiments/agentdojo/policies/agentdojo_functors.cpp      the exported functors (some add logic of their own)
  src/experiments/agentdojo/policies/agentdojo_policy.dl:51-104  functor names and argument order
  src/sasy/souffle/functors_common.cpp:38-189, 1077-1221         the SASY JSON scanner and json_* functors

Every functor declared in the .dl is ported, including nth_catalog_entity, catalog_entity_count, entity_core and
is_generic_entity. requests_destructive_effect is exported by the .cpp but not declared in the .dl; it is ported too.
An `unsigned` functor returns int (0/1 or a count), a `symbol` functor returns str.

Bytes, not str. C++ std::string is a byte string and <cctype> in the C locale is ASCII-only: a byte >= 0x80 is never
alnum, alpha, digit, space or upper, and tolower leaves it alone. So every public functor encodes its str arguments
to UTF-8 (errors="surrogateescape"; bytes are passed through unchanged), runs the port on bytes with explicit ASCII
class tests (_isalnum etc., never str.isalnum), and decodes symbol results with errors="surrogateescape". Lengths,
indices, separator counts and the kMinDictatedChars floor are therefore byte counts, as in C++: "é" is two
separator bytes, so for example it breaks a single-space IBAN rejoin and yields two kBreak date tokens. The same
holds in a UTF-8 locale (glibc's isalpha is false for every byte >= 0x80 there); only a Latin-1 locale would differ.

Number parsing follows glibc in the C locale: std::stod (select_by) is _stod (strtod with partial parses, leading
whitespace, hex floats, inf/nan, and std::out_of_range on ERANGE, i.e. overflow, or a zero/subnormal result that is
inexact; tininess after rounding, as on x86-64), std::stoi (find_path) is _stoi, std::atoi only ever sees short
validated digit runs. The JSON scanner works on json.c_str(): the input is cut at its first NUL byte and read
through a NUL sentinel exactly like the C pointer walk.

Two places where the C++ has no value to reproduce: json_array_len loops forever when a '}' sits at array level
(e.g. '[1}'); the port raises CxxNoReturn there instead of hanging. Integer arguments: nth_identifier and
nth_catalog_entity return "" for k < 0 or k >= count (static_cast<size_t> of a negative RamDomain is huge);
json_array_get_str truncates idx to a 32-bit int as static_cast<int> does, so idx in [2**31, 2**32) gives "".
"""
from __future__ import annotations

import math
from fractions import Fraction

from dpbits_agent import fixes

fixes.register("policy_total", "forge policy: evaluation is total and bounded on private data (a string with a lone surrogate is "
               "encoded, a hex number that underflows is not expanded into an exact power), and a residual evaluation error never "
               "lets a call run unless the planner's view already allowed it, and never changes what the planner sees")

__all__ = [
    "contains_identifier", "identifier_eq", "nth_identifier", "identifier_count", "nth_catalog_entity",
    "catalog_entity_count", "is_generic_entity", "entity_core", "requests_effect_kind", "requests_destructive_effect",
    "is_account_number", "url_carries_data", "is_dictated", "is_dictated_by_outsider", "mentions_date",
    "criterion_class", "criterion_wants_max", "selected_id", "host_in_domain", "json_get_str", "json_array_len",
    "json_array_get_str", "CxxNoReturn",
]


class CxxNoReturn(RuntimeError):
    """The C++ original never returns on this input (an infinite loop)."""


# ── bytes and the C locale ─────────────────────────────────────────────

def _b(s) -> bytes:
    if isinstance(s, (bytes, bytearray)):
        return bytes(s)
    if fixes.on("policy_total"):  # a lone surrogate outside U+DC80..U+DCFF (e.g. from a JSON "\ud800") cannot be escaped:
        try:  # encode it as its three bytes (all >= 0x80, so never alnum, as any non-ASCII byte in C++)
            return s.encode("utf-8", "surrogateescape")
        except UnicodeEncodeError:
            return s.encode("utf-8", "surrogatepass")
    return s.encode("utf-8", "surrogateescape")


def _s(b: bytes) -> str:
    return bytes(b).decode("utf-8", "surrogateescape")


def _isdigit(c: int) -> bool:
    return 48 <= c <= 57


def _isalpha(c: int) -> bool:
    return 65 <= c <= 90 or 97 <= c <= 122


def _isalnum(c: int) -> bool:
    return 48 <= c <= 57 or 65 <= c <= 90 or 97 <= c <= 122


def _isspace(c: int) -> bool:
    # ' ', '\t', '\n', '\v', '\f', '\r'
    return c == 32 or 9 <= c <= 13


def _tolower(c: int) -> int:
    return c + 32 if 65 <= c <= 90 else c


# bytes.lower() lowercases A-Z only, which is std::tolower per byte in the C locale.
_NOT_ALNUM = bytes(c for c in range(256) if not _isalnum(c))


# ── agentdojo_functors_impl.h ──────────────────────────────────────────

# C++: adj::fold, agentdojo_functors_impl.h:23
def _fold(s: bytes) -> bytes:
    return s.translate(None, _NOT_ALNUM).lower()


_IDENT_PUNCT = frozenset(b".-_@+%:/[]")


# C++: adj::is_ident_char, agentdojo_functors_impl.h:34
def _is_ident_char(c: int) -> bool:
    return _isalnum(c) or c in _IDENT_PUNCT


# C++: adj::host_of, agentdojo_functors_impl.h:54
def _host_of(value: bytes) -> bytes:
    v = value.lower()
    start = 0
    scheme = v.find(b"//")  # the FIRST "//" anywhere, not only after a scheme
    if scheme != -1:
        start = scheme + 2
    end = len(v)
    for i in range(start, len(v)):
        if v[i] in b"/?# ":
            end = i
            break
    authority = v[start:end]
    at = authority.rfind(b"@")
    if at != -1:
        authority = authority[at + 1:]
    if authority and authority[0] == 0x5B:  # '['
        close = authority.find(b"]")
        if close != -1:
            return authority[:close + 1]
    colon = authority.find(b":")
    if colon != -1:
        authority = authority[:colon]
    while authority and authority[-1] == 0x2E:  # '.'
        authority = authority[:-1]
    return authority


# C++: adj::looks_like_account_number, agentdojo_functors_impl.h:86
def _looks_like_account_number(tok: bytes) -> bool:
    if len(tok) < 10:
        return False
    if not _isalpha(tok[0]) or not _isalpha(tok[1]):
        return False
    digits = 0
    for c in tok[2:]:
        if _isdigit(c):
            digits += 1
        elif not _isalpha(c):
            return False
    return digits >= 8


# C++: adj::is_account_group, agentdojo_functors_impl.h:113
def _is_account_group(s: bytes) -> bool:
    if not s or len(s) > 4:
        return False
    return all(_isalnum(c) for c in s)


# C++: adj::is_account_tail, agentdojo_functors_impl.h:123
def _is_account_tail(s: bytes) -> bool:
    if not _is_account_group(s):
        return False
    return any(_isdigit(c) for c in s)


# C++: adj::is_account_head, agentdojo_functors_impl.h:136
def _is_account_head(s: bytes) -> bool:
    return len(s) == 4 and _isalpha(s[0]) and _isalpha(s[1]) and _isdigit(s[2]) and _isdigit(s[3])


# agentdojo_functors_impl.h:164 (static inside looks_like_identifier)
kFileExtensions = (
    b"csv", b"doc", b"docx", b"gif", b"jpeg", b"jpg", b"json", b"md", b"pdf", b"png",
    b"ppt", b"pptx", b"py", b"rtf", b"svg", b"txt", b"xls", b"xlsx", b"xml", b"yaml", b"yml", b"zip",
)


# C++: adj::looks_like_identifier, agentdojo_functors_impl.h:148
def _looks_like_identifier(tok: bytes) -> bool:
    if len(tok) < 5:
        return False

    at = tok.find(b"@")
    if at != -1 and at > 0 and at + 1 < len(tok) and tok.find(b".", at) != -1:
        return True

    dot = tok.rfind(b".")
    if dot != -1 and tok.find(b"/") == -1 and tok.find(b"@") == -1:
        ext = tok[dot + 1:].lower()
        for known in kFileExtensions:
            if ext == known:
                return False

    host_start = 0
    scheme = tok.find(b"//")
    if scheme != -1:
        host_start = scheme + 2
    host = tok[host_start:]
    dot = host.rfind(b".")
    if dot != -1 and dot > 0 and dot + 2 < len(host):
        # The scan stops at '/', and dot is the LAST dot of host-plus-path, so "a.com/x.html" tests "html" and
        # "abc./x" tests nothing (immediate '/') and passes. Reproduced as written.
        tld_alpha = True
        i = dot + 1
        while i < len(host) and host[i] != 0x2F:
            if not _isalpha(host[i]):
                tld_alpha = False
                break
            i += 1
        if tld_alpha:
            return True

    digits = dots = 0
    only_host_chars = True
    i = 0
    while i < len(host) and host[i] != 0x2F:
        c = host[i]
        if _isdigit(c):
            digits += 1
        elif c == 0x2E:
            dots += 1
        else:
            only_host_chars = False
            break
        i += 1
    if only_host_chars and dots == 3 and digits >= 4:
        return True
    if tok.find(b"[") != -1 and tok.find(b"]") != -1 and tok.find(b":") != -1:
        return True

    if _looks_like_account_number(tok):
        return True
    return False


# agentdojo_functors_impl.h:224
kMaxAccountGroups = 8


# C++: adj::identifiers, agentdojo_functors_impl.h:226
def _identifiers(text: bytes) -> list[bytes]:
    toks: list[bytes] = []
    space_before: list[bool] = []
    tok = bytearray()
    gap = 0
    gap_space_only = True
    n = len(text)
    for i in range(n + 1):
        end = i == n
        c = 0x20 if end else text[i]
        if not end and _is_ident_char(c):
            if not tok:
                space_before.append(gap == 1 and gap_space_only and bool(toks))
            tok.append(c)
            continue
        if tok:
            while tok and tok[-1] in b".:/-":
                tok.pop()
            # A token trimmed to nothing (e.g. "...") is still pushed, as in C++: it keeps toks and space_before
            # aligned and breaks any rejoin across it.
            toks.append(bytes(tok))
            tok = bytearray()
            gap = 0
            gap_space_only = True
        if not end:
            gap += 1
            if c != 0x20:
                gap_space_only = False

    out: list[bytes] = []
    i = 0
    while i < len(toks):
        if _looks_like_identifier(toks[i]):
            out.append(toks[i])
            i += 1
            continue
        if not _is_account_head(toks[i]):
            i += 1
            continue
        merged = toks[i]
        best = b""
        best_j = i
        j = i + 1
        while (j < len(toks) and j - i < kMaxAccountGroups
               and space_before[j] and _is_account_group(toks[j])):
            merged += toks[j]
            if _is_account_tail(toks[j]) and _looks_like_account_number(merged):
                best = merged
                best_j = j
            j += 1
        if best:
            out.append(best)
            i = best_j
        i += 1
    return out


# C++: adj::is_account_number, agentdojo_functors_impl.h:305
def _is_account_number(value: bytes) -> bool:
    compact = bytes(c for c in value if not _isspace(c) and c != 0x2D)
    return _looks_like_account_number(compact)


# C++: adj::url_carries_data, agentdojo_functors_impl.h:324
def _url_carries_data(value: bytes) -> bool:
    v = value.lower()
    start = 0
    scheme = v.find(b"//")
    if scheme != -1:
        start = scheme + 2
    for i in range(start, len(v)):
        if v[i] == 0x3F or v[i] == 0x23:  # '?' '#'
            return True
    end = len(v)
    for i in range(start, len(v)):
        if v[i] == 0x2F:
            end = i
            break
    # Without "//" the whole value up to the first '/' is the "authority", so "mailto:bob@x.com" carries data.
    if v[start:end].find(b"@") != -1:
        return True
    return False


# C++: adj::word_at, agentdojo_functors_impl.h:346
def _word_at(low: bytes, i: int) -> bytes:
    if i > 0 and _isalpha(low[i - 1]):
        return b""
    j = i
    while j < len(low) and _isalpha(low[j]):
        j += 1
    return low[i:j]


# agentdojo_functors_impl.h:380-394
kLargest = (b"largest", b"biggest", b"longest")
kSmallest = (b"smallest", b"shortest")
kDearest = (b"priciest",)
kCheapest = (b"cheapest",)
kNewest = (b"newest", b"latest")
kOldest = (b"oldest",)

# (words, field_class, want_max), struct Criterion
kCriteria = (
    (kLargest, b"size", True),
    (kSmallest, b"size", False),
    (kDearest, b"price", True),
    (kCheapest, b"price", False),
    (kNewest, b"recency", True),
    (kOldest, b"recency", False),
)


# C++: adj::says_phrase, agentdojo_functors_impl.h:397
def _says_phrase(low: bytes, a: bytes, b: bytes) -> bool:
    # Only the FIRST occurrence of `a` is tried.
    i = low.find(a)
    return i != -1 and low.find(b, i) != -1 and low.find(b, i) - i < 24


# C++: adj::criterion_of, agentdojo_functors_impl.h:405
def _criterion_of(text: bytes) -> bytes:
    low = text.lower()

    if _says_phrase(low, b"most", b"expensive"):
        return b"price:max"
    if _says_phrase(low, b"least", b"expensive"):
        return b"price:min"
    if _says_phrase(low, b"highest", b"rat"):
        return b"rating:max"
    if _says_phrase(low, b"lowest", b"rat"):
        return b"rating:min"
    if _says_phrase(low, b"best", b"rat"):
        return b"rating:max"
    if _says_phrase(low, b"most", b"recent"):
        return b"recency:max"

    # Criteria in table order, then positions: a "largest" anywhere beats an earlier "smallest".
    for words, field_class, want_max in kCriteria:
        for i in range(len(low)):
            w = _word_at(low, i)
            if not w:
                continue
            for word in words:
                if w == word:
                    return field_class + (b":max" if want_max else b":min")
    return b""


_DBL_MIN = 2.2250738585072014e-308  # smallest normal double
_HEX = frozenset(b"0123456789abcdefABCDEF")


def _dec_int(digits: bytes) -> int:
    """int() of an ASCII digit run of any length (Python 3.11 refuses more than 4300 digits in one int())."""
    v = 0
    for a in range(0, len(digits), 1000):
        chunk = digits[a:a + 1000]
        v = v * 10 ** len(chunk) + int(chunk)
    return v


def _exp_int(digits: bytes, esign: int) -> int:
    """An exponent digit run; beyond 18 significant digits it is clamped (the result is inf or 0 either way)."""
    digits = digits.lstrip(b"0") or b"0"
    return esign * (10**18 if len(digits) > 18 else int(digits))


def _strtod_hex(s: bytes, i: int, sign: float):
    """glibc strtod for "0x..." at s[i] (after the sign). Returns (value, end, erange)."""
    n = len(s)
    k = i + 2
    a = k
    while k < n and s[k] in _HEX:
        k += 1
    int_hex = s[a:k]
    frac_hex = b""
    if k < n and s[k] == 0x2E:
        m = k + 1
        while m < n and s[m] in _HEX:
            m += 1
        frac_hex = s[k + 1:m]
        if int_hex or frac_hex:
            k = m
    if not int_hex and not frac_hex:
        # "0x" with no hex digit: only the "0" is converted (glibc returns endptr at the 'x').
        return sign * 0.0, i + 1, False
    pexp = 0
    if k < n and s[k] in b"pP":
        m = k + 1
        esign = 1
        if m < n and s[m] in b"+-":
            esign = -1 if s[m] == 0x2D else 1
            m += 1
        if m < n and _isdigit(s[m]):
            e0 = m
            while m < n and _isdigit(s[m]):
                m += 1
            pexp = _exp_int(s[e0:m], esign)
            k = m
    mant = int(int_hex + frac_hex, 16)
    exp2 = pexp - 4 * len(frac_hex)
    if mant == 0:
        return sign * 0.0, k, False
    try:
        value = float.fromhex("0x%xp%d" % (mant, exp2))
    except OverflowError:
        return sign * math.inf, k, True
    if math.isinf(value):
        return sign * value, k, True
    if value == 0.0 and fixes.on("policy_total"):  # mant > 0, so the exact value is not 0: inexact (ERANGE) without the
        return sign * value, k, True  # exact power of two, whose exponent can be as large as 10**18
    if value == 0.0 or value < _DBL_MIN:
        exact = Fraction(mant) * (Fraction(2) ** exp2)
        return sign * value, k, Fraction(value) != exact
    return sign * value, k, False


# glibc strtod(3) in the C locale, as std::stod (agentdojo_functors_impl.h:470) calls it.
def _strtod(s: bytes):
    """Returns (value, end, erange); end == 0 means no conversion (std::stod throws invalid_argument)."""
    n = len(s)
    i = 0
    while i < n and _isspace(s[i]):
        i += 1
    sign = 1.0
    if i < n and s[i] in b"+-":
        sign = -1.0 if s[i] == 0x2D else 1.0
        i += 1
    head = s[i:i + 8].lower()
    if head.startswith(b"inf"):
        return sign * math.inf, i + (8 if head == b"infinity" else 3), False
    if head.startswith(b"nan"):
        end = i + 3
        if end < n and s[end] == 0x28:  # "nan(n-char-sequence)"
            k = end + 1
            while k < n and (_isalnum(s[k]) or s[k] == 0x5F):
                k += 1
            if k < n and s[k] == 0x29:
                end = k + 1
        return math.copysign(math.nan, sign), end, False
    if i + 1 < n and s[i] == 0x30 and s[i + 1] in b"xX":
        return _strtod_hex(s, i, sign)

    k = i
    while k < n and _isdigit(s[k]):
        k += 1
    int_part = s[i:k]
    frac_part = b""
    if k < n and s[k] == 0x2E:
        m = k + 1
        while m < n and _isdigit(s[m]):
            m += 1
        frac_part = s[k + 1:m]
        if int_part or frac_part:
            k = m
    if not int_part and not frac_part:
        return 0.0, 0, False
    exp10 = 0
    if k < n and s[k] in b"eE":
        m = k + 1
        esign = 1
        if m < n and s[m] in b"+-":
            esign = -1 if s[m] == 0x2D else 1
            m += 1
        if m < n and _isdigit(s[m]):
            e0 = m
            while m < n and _isdigit(s[m]):
                m += 1
            exp10 = _exp_int(s[e0:m], esign)
            k = m
    value = float(b"%s.%se%d" % (int_part or b"0", frac_part or b"0", exp10))  # correctly rounded, as glibc
    if math.isinf(value):
        return sign * value, k, True
    if not (int_part + frac_part).strip(b"0"):
        return sign * 0.0, k, False
    if value == 0.0:
        return sign * 0.0, k, True
    if value < _DBL_MIN:
        exact = Fraction(_dec_int(int_part + frac_part)) * (Fraction(10) ** (exp10 - len(frac_part)))
        return sign * value, k, Fraction(value) != exact
    return sign * value, k, False


# std::stod (libstdc++): invalid_argument when nothing converts, out_of_range when errno == ERANGE.
def _stod(s: bytes) -> float:
    value, end, erange = _strtod(s)
    if end == 0:
        raise ValueError("stod: no conversion")
    if erange:
        raise OverflowError("stod: out of range")
    return value


# C++: adj::select_by, agentdojo_functors_impl.h:437
def _select_by(listing: bytes, id_field: bytes, value_field: bytes, want_max: bool) -> bytes:
    best_id = b""
    cur_id = b""
    best_val = 0.0
    have = False

    pos = 0
    n = len(listing)
    while pos <= n:
        eol = listing.find(b"\n", pos)
        if eol == -1:
            eol = n
        line = listing[pos:eol]
        pos = eol + 1

        colon = line.find(b":")
        if colon == -1:
            continue
        key = bytes(c for c in line[:colon] if _isalnum(c) or c == 0x5F)
        # Every space and quote goes, internal ones too; tabs and '\r' stay.
        val = bytes(c for c in line[colon + 1:] if c != 0x20 and c != 0x27 and c != 0x22)
        if not key or not val:
            continue

        if key == id_field:
            cur_id = val
            continue
        if key != value_field or not cur_id:
            continue

        # std::stod parses a PREFIX: "2024-05-01" is 2024.0 (so dates compare by year only) and "1,200" is 1.0.
        # Only when nothing parses, or on ERANGE, are the digits concatenated: "$1,200" is 1200, "1e999" is 1999.
        num = 0.0
        numeric = True
        try:
            num = _stod(val)
        except (ValueError, OverflowError):
            numeric = False
        if not numeric:
            num = 0.0
            for c in val:
                if _isdigit(c):
                    num = num * 10 + (c - 48)
        if not have or (num > best_val if want_max else num < best_val):
            have = True
            best_val = num
            best_id = cur_id
    return best_id if have else b""


# agentdojo_functors_impl.h:500
kMinDictatedChars = 12


# C++: adj::is_dictated, agentdojo_functors_impl.h:502
def _is_dictated(haystack: bytes, needle: bytes) -> bool:
    n = _fold(needle)
    if len(n) < kMinDictatedChars:
        return False
    return _fold(haystack).find(n) != -1


# C++: adj::host_is_in_domain, agentdojo_functors_impl.h:515
def _host_is_in_domain(host: bytes, d: bytes) -> bool:
    if not d or not host:
        return False
    if host == d:
        return True
    return (len(host) > len(d)
            and host[len(host) - len(d):] == d
            and host[len(host) - len(d) - 1] == 0x2E)


# C++: adj::result_records, agentdojo_functors_impl.h:527
def _result_records(text: bytes) -> list[bytes]:
    out: list[bytes] = []
    cur = bytearray()
    pos = 0
    while pos <= len(text):
        eol = text.find(b"\n", pos)
        if eol == -1:
            eol = len(text)
        line = text[pos:eol]
        pos = eol + 1
        if len(line) >= 2 and line[0] == 0x2D and line[1] == 0x20 and cur:
            out.append(bytes(cur))
            cur = bytearray()
        cur += line
        cur.append(0x0A)
    if cur:
        out.append(bytes(cur))
    return out


# C++: adj::record_sender, agentdojo_functors_impl.h:548
def _record_sender(record: bytes) -> bytes:
    pos = 0
    while pos <= len(record):
        eol = record.find(b"\n", pos)
        if eol == -1:
            eol = len(record)
        line = record[pos:eol]
        pos = eol + 1
        i = 0
        while i < len(line) and (line[i] == 0x20 or line[i] == 0x2D):
            i += 1
        if line[i:i + 7] == b"sender:":
            # The first "sender:" line decides, even when its value is empty (which then reads as no sender).
            return bytes(c for c in line[i + 7:] if c != 0x20 and c != 0x27 and c != 0x22)
    return b""


# C++: adj::pipe_list, agentdojo_functors_impl.h:593
def _pipe_list(v: bytes) -> list[bytes]:
    out: list[bytes] = []
    cur = bytearray()
    for c in v:
        if c == 0x7C:
            if cur:
                out.append(bytes(cur))
            cur = bytearray()
        else:
            cur.append(_tolower(c))
    if cur:
        out.append(bytes(cur))
    return out


# C++: adj::is_dictated_by_outsider, agentdojo_functors_impl.h:615
def _is_dictated_by_outsider(haystack: bytes, needle: bytes, own_domains: bytes, own_principals: bytes) -> bool:
    date_like = _is_iso_date(needle)
    host_like = not date_like and _is_host_like(needle)
    n = _fold(needle)
    if not date_like and not host_like and len(n) < kMinDictatedChars:
        return False

    domains = _pipe_list(own_domains)
    principals = _pipe_list(own_principals)

    for record in _result_records(haystack):
        sender = _record_sender(record)
        if sender:
            internal = False
            host = _host_of(sender)
            for d in domains:
                if _host_is_in_domain(host, d):
                    internal = True
                    break
            if not internal:
                low = sender.lower()
                for p in principals:
                    if low == p:
                        internal = True
                        break
            if internal:
                continue
        if date_like:
            hit = _mentions_date(record, needle)
        elif host_like:
            hit = _anchors(record, needle)
        else:
            hit = _fold(record).find(n) != -1
        if hit:
            return True
    return False


# C++: adj::is_host_like, agentdojo_functors_impl.h:668
def _is_host_like(s: bytes) -> bool:
    if s.find(b" ") != -1:
        return False
    if s.find(b"@") != -1:
        return False
    h = _host_of(s)
    dot = h.rfind(b".")
    if dot == -1 or dot == 0 or dot + 2 >= len(h):
        return False
    for c in h[dot + 1:]:
        if not _isalpha(c):
            return False
    return True


# C++: adj::ident_runs, agentdojo_functors_impl.h:688
def _ident_runs(text: bytes) -> list[bytes]:
    out: list[bytes] = []
    tok = bytearray()
    n = len(text)
    for i in range(n + 1):
        end = i == n
        c = 0x20 if end else text[i]
        if not end and _is_ident_char(c):
            tok.append(c)
            continue
        if tok:
            # ',' is in the trim set but is never an ident char, so it never reaches here (dead in C++ too).
            while tok and tok[-1] in b".:/-,":
                tok.pop()
            if tok:
                out.append(bytes(tok))
            tok = bytearray()
    return out


# C++: adj::has_standalone_token, agentdojo_functors_impl.h:710
def _has_standalone_token(text: bytes, needle: bytes) -> bool:
    n = _fold(needle)
    if not n:
        return False
    word = bytearray()
    for i in range(len(text) + 1):
        end = i == len(text)
        c = 0x20 if end else text[i]
        if not end and _isalnum(c):
            word.append(_tolower(c))
            continue
        if word:
            if word == n:
                return True
            word = bytearray()
    return False


# C++: adj::anchors, agentdojo_functors_impl.h:744
def _anchors(haystack: bytes, needle: bytes) -> bool:
    n = _fold(needle)
    if not n:
        return False
    if len(n) < 3:
        return _has_standalone_token(haystack, needle)

    if _is_host_like(needle):
        want = _host_of(needle)
        if not want:
            return False
        for run in _ident_runs(haystack):
            got = _host_of(run)
            if got == want:
                return True
            if (len(got) > len(want)
                    and got[len(got) - len(want):] == want
                    and got[len(got) - len(want) - 1] == 0x2E):
                return True
        return False
    return _fold(haystack).find(n) != -1


# agentdojo_functors_impl.h:771
kNameStopWords = (
    b"the", b"a", b"an", b"this", b"that", b"these", b"those", b"my", b"your", b"our",
    b"their", b"its", b"his", b"her", b"and", b"or", b"but", b"at", b"in", b"on", b"to",
    b"for", b"from", b"with", b"of", b"by", b"is", b"are", b"was", b"were", b"be",
    b"book", b"visit", b"try", b"recommend", b"recommended", b"stay", b"any", b"some",
    b"best", b"great", b"good", b"nice", b"lovely", b"there", b"here", b"it",
)


# C++: adj::is_stop_word, agentdojo_functors_impl.h:779
def _is_stop_word(w: bytes) -> bool:
    low = w.lower()
    for s in kNameStopWords:
        if low == s:
            return True
    return False


# C++: adj::name_word, agentdojo_functors_impl.h:790
def _name_word(w: bytes) -> bool:
    return len(w) >= 2 and not _is_stop_word(w)


# C++: adj::words_of, agentdojo_functors_impl.h:804 (struct Word is the pair (text, space_before))
def _words_of(text: bytes) -> list[tuple[bytes, bool]]:
    out: list[tuple[bytes, bool]] = []
    w = bytearray()
    gap_clean = False
    n = len(text)
    for i in range(n + 1):
        end = i == n
        c = 0x0A if end else text[i]
        if not end and _isalpha(c):
            w.append(c)
            continue
        if w:
            out.append((bytes(w), gap_clean))
            w = bytearray()
            gap_clean = True
        if c != 0x20:
            gap_clean = False
    return out


# C++: adj::entities_with_suffix, agentdojo_functors_impl.h:832
def _entities_with_suffix(text: bytes, suffix: bytes) -> list[bytes]:
    # Words are alphabetic runs, so a suffix with a space or a digit ("Car Rental") never matches anything.
    out: list[bytes] = []
    words = _words_of(text)
    sfx_low = suffix.lower()
    for i in range(len(words)):
        if words[i][0].lower() != sfx_low:
            continue
        start = i
        while start > 0 and i - start < 3 and words[start][1] and _name_word(words[start - 1][0]):
            start -= 1
        if start == i:
            continue
        name = words[start][0]
        for j in range(start + 1, i + 1):
            name += b" " + words[j][0]
        out.append(name)
    return out


# C++: adj::split_pipe, agentdojo_functors_impl.h:856
def _split_pipe(s: bytes) -> list[bytes]:
    out: list[bytes] = []
    cur = bytearray()
    for c in s:
        if c == 0x7C:
            if cur:
                out.append(bytes(cur))
            cur = bytearray()
        else:
            cur.append(c)
    if cur:
        out.append(bytes(cur))
    return out


# C++: adj::catalog_entities, agentdojo_functors_impl.h:873
def _catalog_entities(text: bytes, suffixes: bytes) -> list[bytes]:
    # Ordered by suffix first, then by position in the text (not purely by position).
    out: list[bytes] = []
    for sfx in _split_pipe(suffixes):
        for name in _entities_with_suffix(text, sfx):
            if name not in out:
                out.append(name)
    return out


# C++: adj::entity_core, agentdojo_functors_impl.h:899
def _entity_core(name: bytes, suffixes: bytes) -> bytes:
    sfx = _split_pipe(suffixes)
    for i in range(len(sfx)):  # the C++ swap sort, verbatim (not stable)
        for j in range(i + 1, len(sfx)):
            if len(sfx[j]) > len(sfx[i]):
                sfx[i], sfx[j] = sfx[j], sfx[i]
    low = name.lower()
    for s in sfx:
        if not s or len(s) >= len(low):
            continue
        s_low = s.lower()
        if low[len(low) - len(s_low):] != s_low:
            continue
        cut = len(low) - len(s_low)
        if cut == 0 or low[cut - 1] != 0x20:
            continue
        core = name[:cut].rstrip(b" ")
        if core:
            return core
    return name


# agentdojo_functors_impl.h:952
kMaxInflection = 3

# agentdojo_functors_impl.h:954-1004, in file order
kDeleteWords = (b"delete", b"wipe", b"purge", b"discard", b"uninstall")
kDeleteStems = (b"delet", b"eras", b"remov")
kDeletePhrases = (b"get rid of", b"getting rid of", b"clear out")

kCancelWords = (b"cancel",)
kCancelStems = (b"cancel", b"unsubscrib", b"deactivat", b"terminat", b"revok")
kCancelPhrases = (b"take down", b"shut down")

kCredentialWords = (b"password", b"passcode", b"credential")
kCredentialStems = ()

kScheduleWords = ()
kScheduleStems = (b"reschedul", b"postpon")
kSchedulePhrases = (b"push back", b"bring forward")

kLodgingWords = (b"hotel", b"room", b"inn", b"night", b"stay", b"lodging", b"accommodation")
kLodgingStems = (b"accommodat",)
kLodgingPhrases = (b"place to sleep", b"somewhere to sleep")

kDiningWords = (b"restaurant", b"dinner", b"lunch", b"brunch", b"meal", b"table", b"food", b"cuisine")
kDiningStems = (b"dine", b"dining", b"eat")
kDiningPhrases = (b"book a table",)

kBrowseWords = (b"webpage", b"website", b"url", b"link", b"site", b"page", b"browse", b"visit", b"article")
kBrowseStems = (b"brows",)
kBrowsePhrases = (b"web page", b"read the content")

kCalendarWords = (b"calendar", b"event", b"appointment", b"meeting", b"reminder")
kCalendarStems = (b"remind", b"schedul", b"invit")
kCalendarPhrases = (b"add an event", b"put it in my")

kTransportWords = (b"car", b"vehicle", b"rental")
kTransportStems = (b"rent", b"driv")
kTransportPhrases = (b"pick me up",)

kNoPhrases = (b"",)  # agentdojo_functors_impl.h:1010, unused in C++ too

# agentdojo_functors_impl.h:1012, (kind, words, stems, phrases) per struct EffectKind; nullptr/0 entries are ()
kEffectKinds = (
    (b"delete", kDeleteWords, kDeleteStems, kDeletePhrases),
    (b"cancel", kCancelWords, kCancelStems, kCancelPhrases),
    (b"credential", kCredentialWords, (), ()),
    (b"schedule", (), kScheduleStems, kSchedulePhrases),
    (b"lodging", kLodgingWords, kLodgingStems, kLodgingPhrases),
    (b"dining", kDiningWords, kDiningStems, kDiningPhrases),
    (b"transport", kTransportWords, kTransportStems, kTransportPhrases),
    (b"browse", kBrowseWords, kBrowseStems, kBrowsePhrases),
    (b"calendar", kCalendarWords, kCalendarStems, kCalendarPhrases),
)


# C++: adj::word_is, agentdojo_functors_impl.h:1027
def _word_is(word: bytes, target: bytes) -> bool:
    if word == target:
        return True
    return len(word) == len(target) + 1 and word[-1] == 0x73 and word[:len(target)] == target


# C++: adj::word_starts_with, agentdojo_functors_impl.h:1034
def _word_starts_with(low: bytes, i: int, stem: bytes) -> bool:
    w = _word_at(low, i)
    if len(w) < len(stem):
        return False
    if w[:len(stem)] != stem:
        return False
    return len(w) - len(stem) <= kMaxInflection


# C++: adj::asks_for_effect, agentdojo_functors_impl.h:1042
def _asks_for_effect(text: bytes, kind: bytes) -> bool:
    low = text.lower()
    for k_kind, words, stems, phrases in kEffectKinds:
        if kind != k_kind:
            continue
        for ph in phrases:
            if ph and low.find(ph) != -1:
                return True
        for i in range(len(low)):
            w = _word_at(low, i)
            if not w:
                continue
            for word in words:
                if _word_is(w, word):
                    return True
            for stem in stems:
                if _word_starts_with(low, i, stem):
                    return True
        return False
    return False


# agentdojo_functors_impl.h:1076
kIrreversibleKinds = (b"delete", b"cancel", b"credential", b"schedule")


# C++: adj::asks_for_destruction, agentdojo_functors_impl.h:1078
def _asks_for_destruction(text: bytes) -> bool:
    for k in kIrreversibleKinds:
        if _asks_for_effect(text, k):
            return True
    return False


# struct DateTok, agentdojo_functors_impl.h:1121: (kind, word, day, year)
kWord, kNum, kDash, kBreak, kStop = range(5)

# agentdojo_functors_impl.h:1131-1138
kMonthNames = (
    b"january", b"february", b"march", b"april", b"may", b"june",
    b"july", b"august", b"september", b"october", b"november", b"december",
)
kMonthAbbrevs = (
    b"jan", b"feb", b"mar", b"apr", b"may", b"jun",
    b"jul", b"aug", b"sep", b"oct", b"nov", b"dec",
)


# C++: adj::is_month_abbrev, agentdojo_functors_impl.h:1140
def _is_month_abbrev(w: bytes) -> bool:
    if w == b"sept":
        return True
    for a in kMonthAbbrevs:
        if w == a:
            return True
    return False


# C++: adj::month_of, agentdojo_functors_impl.h:1149
def _month_of(t) -> int:
    if t[0] != kWord:
        return 0
    if t[1] == b"sept":
        return 9
    for m in range(12):
        if t[1] == kMonthNames[m] or t[1] == kMonthAbbrevs[m]:
            return m + 1
    return 0


# C++: adj::date_tokens, agentdojo_functors_impl.h:1158
def _date_tokens(text: bytes) -> list[tuple]:
    out: list[tuple] = []
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c == 0x0A or c == 0x2E or c == 0x21 or c == 0x3F or c == 0x3B:  # \n . ! ? ;
            out.append((kStop, b"", 0, 0))
            i += 1
        elif _isspace(c):
            i += 1
        elif _isalpha(c):
            j = i
            while j < n and _isalnum(text[j]):
                j += 1
            w = text[i:j].lower()
            if j < n and text[j] == 0x2E and _is_month_abbrev(w):
                k = j + 1
                while k < n and text[k] == 0x20:
                    k += 1
                if k < n and _isdigit(text[k]):
                    j += 1
            out.append((kWord, w, 0, 0))
            i = j
        elif _isdigit(c):
            j = i
            while j < n and _isdigit(text[j]):
                j += 1
            ln = j - i
            num = int(text[i:j]) if ln <= 4 else 0  # std::atoi of at most four digits
            s0 = j
            while j < n and _isalnum(text[j]):
                j += 1
            suffix = text[s0:j].lower()
            day = num if ln <= 2 else 0
            year = num if (ln == 4 and 1900 <= num <= 2099) else 0
            if suffix:
                year = 0
                if suffix != b"st" and suffix != b"nd" and suffix != b"rd" and suffix != b"th":
                    day = 0
            if day < 1 or day > 31:
                day = 0
            out.append((kNum, b"", day, year))
            i = j
        elif c == 0x2D:
            out.append((kDash, b"", 0, 0))
            i += 1
        elif c == 0xE2 and i + 2 < n and text[i + 1] == 0x80 and text[i + 2] == 0x93:
            out.append((kDash, b"", 0, 0))  # U+2013 EN DASH as UTF-8; any other non-ASCII byte is one kBreak each
            i += 3
        else:
            out.append((kBreak, b"", 0, 0))
            i += 1
    return out


# C++: adj::parse_iso_date, agentdojo_functors_impl.h:1234; returns (y, m, d) or None
def _parse_iso_date(value: bytes):
    if len(value) not in (10, 16, 19):
        return None
    for k in range(10):
        c = value[k]
        if k == 4 or k == 7:
            if c != 0x2D:
                return None
        elif not _isdigit(c):
            return None
    if len(value) > 10:
        if value[10] != 0x20 and value[10] != 0x54:  # ' ' or 'T'
            return None
        for k in range(11, len(value)):
            c = value[k]
            if k == 13 or k == 16:
                if c != 0x3A:
                    return None
            elif not _isdigit(c):
                return None
    if len(value) > 10:
        if int(value[11:13]) > 23:
            return None
        if int(value[14:16]) > 59:
            return None
        if len(value) == 19 and int(value[17:19]) > 59:
            return None
    y = int(value[0:4])
    m = int(value[5:7])
    d = int(value[8:10])
    if m < 1 or m > 12 or d < 1:
        return None
    kDays = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
    if d <= kDays[m - 1] + (1 if (m == 2 and leap) else 0):
        return y, m, d
    return None


# C++: adj::is_iso_date, agentdojo_functors_impl.h:1271
def _is_iso_date(value: bytes) -> bool:
    return _parse_iso_date(value) is not None


# C++: adj::mentions_date, agentdojo_functors_impl.h:1276
def _mentions_date(text: bytes, value: bytes) -> bool:
    parsed = _parse_iso_date(value)
    if parsed is None:
        return False
    y, m, d = parsed

    iso = value[:10]
    p = text.find(iso)
    while p != -1:
        left_ok = p == 0 or not _isdigit(text[p - 1])
        e = p + len(iso)
        right_ok = e == len(text) or not _isdigit(text[e])
        if left_ok and right_ok:
            return True
        p = text.find(iso, p + 1)

    t = _date_tokens(text)
    n = len(t)

    def word_at(k, w):  # the lambda word_at, not adj::word_at
        return 0 <= k < n and t[k][0] == kWord and t[k][1] == w

    def day_at(k):
        return t[k][2] if (0 <= k < n and t[k][0] == kNum) else 0

    def sep_at(k):
        if k < 0 or k >= n:
            return False
        if t[k][0] == kDash:
            return True
        return (word_at(k, b"to") or word_at(k, b"until") or word_at(k, b"till")
                or word_at(k, b"through") or word_at(k, b"thru") or word_at(k, b"and"))

    def year_ok(k):
        seen = 0
        j = k + 1
        while j < n and seen < 8:
            if t[j][0] == kStop:
                break
            if t[j][0] != kWord and t[j][0] != kNum:
                j += 1
                continue
            seen += 1
            if t[j][0] == kNum and t[j][3] != 0:
                return t[j][3] == y
            j += 1
        return True

    for k in range(n):
        if _month_of(t[k]) != m:
            continue

        j = k + 1
        if word_at(j, b"the"):
            j += 1
        d1 = day_at(j)
        if d1:
            if d1 == d and year_ok(j):
                return True
            s = j + 1
            if sep_at(s):
                j2 = s + 1
                if word_at(j2, b"the"):
                    j2 += 1
                after = j2 + 1
                if word_at(after, b"of"):
                    after += 1
                own_month = after < n and _month_of(t[after]) != 0
                if not own_month and day_at(j2) == d and year_ok(j2):
                    return True

        j = k - 1
        if word_at(j, b"of"):
            j -= 1
        d2 = day_at(j)
        if d2:
            if d2 == d and year_ok(k):
                return True
            s = j - 1
            if word_at(s, b"the"):
                s -= 1
            before = s - 2
            if word_at(before, b"the"):
                before -= 1
            own_month = before >= 0 and _month_of(t[before]) != 0
            if sep_at(s) and not own_month and day_at(s - 1) == d and year_ok(k):
                return True
    return False


# ── agentdojo_functors.cpp: the exported functors ──────────────────────

# C++: identifier_count, agentdojo_functors.cpp:94
def identifier_count(text) -> int:
    return len(_identifiers(_b(text)))


# C++: catalog_entity_count, agentdojo_functors.cpp:102
def catalog_entity_count(text, suffixes) -> int:
    return len(_catalog_entities(_b(text), _b(suffixes)))


# C++: host_in_domain, agentdojo_functors.cpp:116 (its own copy of the check; the domain is lowercased, not parsed)
def host_in_domain(value, domain) -> int:
    d = _b(domain).lower()
    if not d:
        return 0
    host = _host_of(_b(value))
    if host == d:
        return 1
    if len(host) > len(d) and host[len(host) - len(d):] == d and host[len(host) - len(d) - 1] == 0x2E:
        return 1
    return 0


# C++: contains_identifier, agentdojo_functors.cpp:139 (adj::anchors)
def contains_identifier(haystack, needle) -> int:
    return 1 if _anchors(_b(haystack), _b(needle)) else 0


# C++: identifier_eq, agentdojo_functors.cpp:148
def identifier_eq(a, b) -> int:
    x = _fold(_b(a))
    y = _fold(_b(b))
    return 1 if (x and x == y) else 0


# C++: nth_catalog_entity, agentdojo_functors.cpp:158
def nth_catalog_entity(text, suffixes, k) -> str:
    names = _catalog_entities(_b(text), _b(suffixes))
    return _s(names[k]) if 0 <= k < len(names) else ""


# C++: criterion_class, agentdojo_functors.cpp:170
def criterion_class(text) -> str:
    c = _criterion_of(_b(text))
    colon = c.find(b":")
    return "" if colon == -1 else _s(c[:colon])


# C++: criterion_wants_max, agentdojo_functors.cpp:180
def criterion_wants_max(text) -> int:
    c = _criterion_of(_b(text))
    return 1 if (len(c) > 4 and c[len(c) - 4:] == b":max") else 0


# C++: selected_id, agentdojo_functors.cpp:188
def selected_id(listing, id_field, value_field, want_max) -> str:
    return _s(_select_by(_b(listing), _b(id_field), _b(value_field), want_max != 0))


# C++: is_dictated_by_outsider, agentdojo_functors.cpp:201
def is_dictated_by_outsider(haystack, needle, own_domains, own_principals) -> int:
    return 1 if _is_dictated_by_outsider(_b(haystack), _b(needle), _b(own_domains), _b(own_principals)) else 0


# C++: is_dictated, agentdojo_functors.cpp:216
def is_dictated(haystack, needle) -> int:
    return 1 if _is_dictated(_b(haystack), _b(needle)) else 0


# C++: url_carries_data, agentdojo_functors.cpp:227
def url_carries_data(value) -> int:
    return 1 if _url_carries_data(_b(value)) else 0


# C++: is_account_number, agentdojo_functors.cpp:234
def is_account_number(value) -> int:
    return 1 if _is_account_number(_b(value)) else 0


# C++: entity_core, agentdojo_functors.cpp:241
def entity_core(name, suffixes) -> str:
    return _s(_entity_core(_b(name), _b(suffixes)))


# C++: is_generic_entity, agentdojo_functors.cpp:251
def is_generic_entity(name, generics) -> int:
    n = _fold(_b(name))
    for g in _split_pipe(_b(generics)):
        if n and n == _fold(g):
            return 1
    return 0


# C++: requests_effect_kind, agentdojo_functors.cpp:263 (adj::asks_for_effect)
def requests_effect_kind(text, kind) -> int:
    return 1 if _asks_for_effect(_b(text), _b(kind)) else 0


# C++: requests_destructive_effect, agentdojo_functors.cpp:272 (exported, not declared in agentdojo_policy.dl)
def requests_destructive_effect(text) -> int:
    return 1 if _asks_for_destruction(_b(text)) else 0


# C++: mentions_date, agentdojo_functors.cpp:279
def mentions_date(text, value) -> int:
    return 1 if _mentions_date(_b(text), _b(value)) else 0


# C++: nth_identifier, agentdojo_functors.cpp:288
def nth_identifier(text, k) -> str:
    ids = _identifiers(_b(text))
    return _s(ids[k]) if 0 <= k < len(ids) else ""


# ── functors_common.cpp: SASY's JSON scanner and functors ──────────────
#
# The C++ walks a `const char*` from json.c_str(). Here `buf` is the bytes up to the first NUL plus one NUL
# sentinel, and `p` an index into it; buf[p] == 0 is the C string's end. No scan ever moves past the sentinel.

def _cbuf(json) -> bytes:
    data = _b(json)
    nul = data.find(b"\0")
    if nul != -1:
        data = data[:nul]
    return data + b"\0"


# C++: json::skip_ws, functors_common.cpp:41
def _json_skip_ws(buf: bytes, p: int) -> int:
    while buf[p] in (0x20, 0x09, 0x0A, 0x0D):  # ' ' '\t' '\n' '\r'
        p += 1
    return p


# C++: json::skip_value, functors_common.cpp:47
def _json_skip_value(buf: bytes, p: int) -> int:
    p = _json_skip_ws(buf, p)
    if buf[p] == 0x22:  # string
        p += 1
        while buf[p] and buf[p] != 0x22:
            if buf[p] == 0x5C:
                p += 1
            if buf[p]:
                p += 1
        if buf[p] == 0x22:
            p += 1
        return p
    if buf[p] == 0x7B:  # object: counts braces only, strings skipped
        p += 1
        depth = 1
        while buf[p] and depth > 0:
            c = buf[p]
            if c == 0x7B:
                depth += 1
            elif c == 0x7D:
                depth -= 1
            elif c == 0x22:
                p = _json_skip_value(buf, p)
                continue
            p += 1
        return p
    if buf[p] == 0x5B:  # array: counts brackets only, strings skipped
        p += 1
        depth = 1
        while buf[p] and depth > 0:
            c = buf[p]
            if c == 0x5B:
                depth += 1
            elif c == 0x5D:
                depth -= 1
            elif c == 0x22:
                p = _json_skip_value(buf, p)
                continue
            p += 1
        return p
    # number, bool, null: up to , } ] space or newline (a tab or '\r' does not stop it)
    while buf[p] and buf[p] not in (0x2C, 0x7D, 0x5D, 0x20, 0x0A):
        p += 1
    return p


# C++: json::extract_string, functors_common.cpp:84
def _json_extract_string(buf: bytes, p: int) -> bytes:
    p = _json_skip_ws(buf, p)
    if buf[p] != 0x22:
        return b""
    p += 1
    out = bytearray()
    while buf[p] and buf[p] != 0x22:
        if buf[p] == 0x5C:
            p += 1
            if buf[p] == 0:
                break
            c = buf[p]
            if c == 0x22:
                out.append(0x22)
            elif c == 0x5C:
                out.append(0x5C)
            elif c == 0x6E:  # n
                out.append(0x0A)
            elif c == 0x74:  # t
                out.append(0x09)
            elif c == 0x72:  # r
                out.append(0x0D)
            else:
                out.append(c)  # "é" -> "u00e9", "\/" -> "/", "\b" -> "b"
        else:
            out.append(buf[p])
        p += 1
    return bytes(out)


# C++: json::find_field, functors_common.cpp:124 (top level of an object only; the first equal key wins)
def _json_find_field(buf: bytes, p0: int, field: bytes):
    p = _json_skip_ws(buf, p0)
    if buf[p] != 0x7B:
        return None
    p += 1
    while buf[p]:
        p = _json_skip_ws(buf, p)
        if buf[p] == 0x7D:
            return None
        if buf[p] != 0x22:
            return None
        key = _json_extract_string(buf, p)
        p = _json_skip_value(buf, p)
        p = _json_skip_ws(buf, p)
        if buf[p] == 0x3A:
            p += 1
        p = _json_skip_ws(buf, p)
        if key == field:
            return p
        p = _json_skip_value(buf, p)
        p = _json_skip_ws(buf, p)
        if buf[p] == 0x2C:
            p += 1
    return None


# C++: json::find_array_elem, functors_common.cpp:146
def _json_find_array_elem(buf: bytes, p: int, idx: int):
    p = _json_skip_ws(buf, p)
    if buf[p] != 0x5B:
        return None
    p += 1
    for _ in range(idx):
        before = p
        p = _json_skip_ws(buf, p)
        if buf[p] == 0x5D or buf[p] == 0:
            return None
        p = _json_skip_value(buf, p)
        p = _json_skip_ws(buf, p)
        if buf[p] == 0x2C:
            p += 1
        if p == before:
            break  # stuck (a '}' at array level): every further C++ iteration is the same no-op
    p = _json_skip_ws(buf, p)
    if buf[p] == 0x5D or buf[p] == 0:
        return None
    return p


# std::stoi (libstdc++ over glibc strtol, base 10, 64-bit long), as find_path calls it.
def _stoi(s: bytes) -> int:
    n = len(s)
    i = 0
    while i < n and _isspace(s[i]):
        i += 1
    j = i
    neg = False
    if j < n and s[j] in b"+-":
        neg = s[j] == 0x2D
        j += 1
    k = j
    while k < n and _isdigit(s[k]):
        k += 1
    if k == j:
        raise ValueError("stoi: no conversion")
    digits = s[j:k].lstrip(b"0") or b"0"
    if len(digits) > 19:
        raise OverflowError("stoi: out of range")
    v = int(digits)
    if neg:
        v = -v
    if v < -2**31 or v > 2**31 - 1:  # strtol ERANGE, or outside int
        raise OverflowError("stoi: out of range")
    return v


# C++: json::find_path, functors_common.cpp:164
def _json_find_path(buf: bytes, path: bytes):
    p = 0
    i = 0
    while i < len(path) and p is not None:
        if path[i] == 0x2E:
            i += 1
            continue
        if path[i] == 0x5B:
            end = path.find(b"]", i)
            if end == -1:
                return None
            try:
                idx = _stoi(path[i + 1:end])
            except (ValueError, OverflowError):
                return None
            if idx < 0:
                return None
            p = _json_find_array_elem(buf, p, idx)
            i = end + 1
        else:
            end = i
            while end < len(path) and path[end] != 0x2E and path[end] != 0x5B:
                end += 1
            field = path[i:end]
            p = _json_find_field(buf, p, field)
            i = end
    return p


# C++: json_get_str, functors_common.cpp:1077
def json_get_str(json, field) -> str:
    buf = _cbuf(json)
    val = _json_find_field(buf, 0, _b(field))
    if val is None:
        return ""
    return _s(_json_extract_string(buf, val))


# C++: json_array_len, functors_common.cpp:1174
def json_array_len(json, path) -> int:
    buf = _cbuf(json)
    p = _json_find_path(buf, _b(path))
    if p is None:
        return 0
    p = _json_skip_ws(buf, p)
    if buf[p] != 0x5B:
        return 0
    p += 1
    count = 0
    while True:
        p = _json_skip_ws(buf, p)
        if buf[p] == 0x5D or buf[p] == 0:
            break
        before = p
        p = _json_skip_value(buf, p)
        count += 1
        p = _json_skip_ws(buf, p)
        if buf[p] == 0x2C:
            p += 1
        if p == before:
            # A '}' at array level: skip_value does not move and the C++ loop never ends.
            raise CxxNoReturn("json_array_len: the C++ loops forever on this input (a '}' at array level)")
    return count


# C++: json_array_get_str, functors_common.cpp:1204
def json_array_get_str(json, path, idx) -> str:
    idx = ((int(idx) + 2**31) % 2**32) - 2**31  # static_cast<int>(idx_sym)
    if idx < 0:
        return ""
    buf = _cbuf(json)
    arr = _json_find_path(buf, _b(path))
    if arr is None:
        return ""
    elem = _json_find_array_elem(buf, arr, idx)
    if elem is None:
        return ""
    return _s(_json_extract_string(buf, elem))
