"""Deterministic OCR math, LaTeX, unit, reference, and currency fixer.

Designed to run safely on Markdown documents (code blocks and YAML frontmatter
are automatically masked via `SpanMasker`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .spans import (
    SpanMasker,
    is_escaped,
    iter_display_math_spans,
    iter_inline_math_spans,
    replace_spans,
)


@dataclass
class MathFixResult:
    """Output of deterministic math & OCR cleanup."""

    text: str
    stats: Dict[str, int] = field(default_factory=dict)


# LaTeX commands where MinerU OCR frequently inserts a space before `{...}`.
_LATEX_BRACE_CMDS = (
    "frac|sqrt|text|mathrm|mathbf|mathit|mathcal|mathbb|mathsf|mathtt|"
    "overline|underline|underbrace|overbrace|hat|tilde|bar|vec|dot|ddot|"
    "tag|operatorname|begin|end|color|boldsymbol|pmb|left|right"
)

# All 21 KaTeX/Gate-1 environments inside which `\tag{...}` MUST NOT remain.
# Kept strictly in sync with `src/mineru_md/verify/md_gate.py:_BANNED_TAG_ENVS`.
_TAG_FORBIDDEN_ENVS = (
    "aligned",
    "cases",
    "dcases",
    "rcases",
    "drcases",
    "array",
    "align*",
    "gathered",
    "split",
    "alignedat",
    "matrix",
    "pmatrix",
    "bmatrix",
    "Bmatrix",
    "vmatrix",
    "Vmatrix",
    "smallmatrix",
    "subarray",
    "CD",
    "gather*",
    "equation*",
)

# Case-sensitive uppercase currency scale/code suffixes (`$10M`, `$5B`, `$50K`, `$1T`, `$100 USD`).
_CURRENCY_SCALE_CS_RE = re.compile(r"^\s*(?:USD\b|EUR\b|GBP\b|[MBKT]\b)")

# Vietnamese & English words or `/unit-word` that strongly indicate currency after `$123`.
_CURRENCY_FOLLOW_RE = re.compile(
    r"^\s*(?:triệu|tỷ|tỉ|nghìn|ngàn|đô(?:\s+la)?|"
    r"million\b|billion\b|thousand\b|trillion\b|dollars?\b|cents?\b|"
    r"/[A-Za-zÀ-ỹ]{2,}|per\b|each\b|mỗi\b|trên\b|một\b|"
    r"đến\b|tới\b|và\b|hoặc\b|hay\b|còn\b|nhưng\b|cho\b|với\b|trong\b|"
    r"khi\b|từ\b|nếu\b|vào\b|ra\b|lên\b|xuống\b|hơn\b|ít\b|nhiều\b)",
    re.IGNORECASE,
)

# Known HTML tags that can NEVER appear inside valid inline LaTeX math (`$...$`).
_HTML_TAG_RE = re.compile(
    r"</?(?:table|thead|tbody|tfoot|tr|td|th|caption|div|span|p|br|hr|"
    r"b|strong|i|em|u|s|a|img|code|pre|ul|ol|li|sup|sub|font|mark|h[1-6])\b[^>]*>",
    re.IGNORECASE,
)

# Common English prose stopwords/connectors that indicate prose between a currency `$100`
# and a later inline math `$f = 2$` on the same line.
_ENGLISH_PROSE_STOPWORDS = frozenset(
    {
        "and", "or", "to", "for", "at", "in", "on", "of", "by", "from", "with",
        "per", "each", "is", "are", "was", "were", "be", "been", "has", "have",
        "had", "will", "would", "can", "could", "may", "might", "should", "must",
        "the", "an", "if", "when", "while", "where", "that", "which", "who",
        "than", "more", "less", "about", "around", "only", "but", "as", "so",
        "not", "no", "into", "onto", "over", "under", "between", "through",
        "runs", "run", "costs", "cost", "pays", "pay", "price", "prices",
        "chip", "chips", "wafer", "wafers", "unit", "units", "die", "dies",
        "year", "years", "month", "months", "day", "days", "hour", "hours",
        "million", "billion", "thousand", "trillion", "dollar", "dollars",
        "cent", "cents", "usd", "eur",
    }
)

# Multi-letter identifiers/functions/units that legitimately appear inside `$...$` math.
_MATH_IDENT_ALLOWLIST = frozenset(
    {
        "sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh",
        "arcsin", "arccos", "arctan", "log", "ln", "lg", "exp", "min", "max",
        "arg", "det", "dim", "gcd", "lcm", "deg", "lim", "inf", "sup", "mod",
        "sgn", "ker", "hom", "tr", "diag", "rank", "span", "eff", "avg", "rms",
        "tot", "eq", "th", "ox", "on", "off", "in", "out", "clk", "setup", "hold",
        "pd", "cd", "pdq", "pcq", "cdq", "ccq", "rc", "lc", "rl", "mos", "cmos",
        "vdd", "vss", "gnd", "mtbf",
        "ps", "ns", "us", "ms", "fs", "nm", "um", "mm", "cm", "km",
        "hz", "khz", "mhz", "ghz", "thz", "mv", "kv", "uv", "ma", "ua", "na", "pa",
        "mw", "uw", "nw", "kw", "ff", "pf", "nf", "uf", "mf", "db", "dbm", "ppm",
        "bps", "kbps", "mbps", "gbps", "tbps", "ohm", "kohm", "mohm",
    }
)

# Vietnamese accented character detector (prose, never math).
_VIETNAMESE_LETTER_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)


def _find_braced_group(s: str, start: int) -> int:
    """Given index `start` pointing at `{`, return index right after matching `}` or -1."""
    if start >= len(s) or s[start] != "{":
        return -1
    depth = 0
    i = start
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def move_tag_outside_environments(display_body: str) -> Tuple[str, int]:
    """Move `\\tag{...}` strictly outside `\\end{aligned}` / `\\end{cases}` / `\\end{array}`.

    Operates on the inner body of a `$$...$$` display math block.
    """
    # Normalize spaced `\tag {10.1}` first so detection is uniform.
    body = re.sub(r"\\tag(\*?)\s+\{", r"\\tag\1{", display_body)
    body = re.sub(
        r"\\tag(\*?)\{\s*([^}]+?)\s*\}",
        lambda m: f"\\tag{m.group(1)}{{{m.group(2).strip()}}}",
        body,
    )

    env_alt = "|".join(re.escape(e) for e in _TAG_FORBIDDEN_ENVS)
    end_matches = list(re.finditer(rf"\\end\{{(?:{env_alt})\}}", body))
    if not end_matches:
        return body, 0

    last_end = end_matches[-1]
    # Find any `\tag{...}` or `\tag*{...}` occurring BEFORE the outermost `\end{...}`.
    tag_re = re.compile(r"\\tag\*?\{")
    moved = 0
    extracted_tags: List[str] = []

    search_limit = last_end.start()
    pos = 0
    pieces: List[str] = []
    while pos < search_limit:
        m = tag_re.search(body, pos, search_limit)
        if not m:
            pieces.append(body[pos:search_limit])
            break
        end_brace = _find_braced_group(body, m.end() - 1)
        if end_brace == -1 or end_brace > search_limit:
            pieces.append(body[pos:search_limit])
            break
        tag_str = body[m.start() : end_brace]
        # Verify this tag is actually inside an open forbidden env (depth > 0)
        before_tag = body[: m.start()]
        opens = len(re.findall(rf"\\begin\{{(?:{env_alt})\}}", before_tag))
        closes = len(re.findall(rf"\\end\{{(?:{env_alt})\}}", before_tag))
        if opens > closes:
            prefix = body[pos : m.start()]
            # Clean trailing horizontal whitespace before removed tag
            prefix = re.sub(r"[ \t]+$", "", prefix)
            pieces.append(prefix)
            extracted_tags.append(tag_str)
            moved += 1
            pos = end_brace
            # Also swallow trailing spaces right after removed tag on the same line
            while pos < search_limit and body[pos] in " \t":
                pos += 1
        else:
            pieces.append(body[pos:end_brace])
            pos = end_brace

    if moved == 0:
        return body, 0

    rebuilt_before_end = "".join(pieces)
    end_token = last_end.group(0)
    after_end = body[last_end.end() :]

    # If `after_end` already contains a top-level `\tag{...}`, collect it too so we never emit duplicate `\tag`
    after_tags: List[str] = []
    scan_pos = 0
    after_pieces: List[str] = []
    while scan_pos < len(after_end):
        tm = tag_re.search(after_end, scan_pos)
        if not tm:
            after_pieces.append(after_end[scan_pos:])
            break
        tb_end = _find_braced_group(after_end, tm.end() - 1)
        if tb_end == -1:
            after_pieces.append(after_end[scan_pos:])
            break
        after_pieces.append(re.sub(r"[ \t]+$", "", after_end[scan_pos : tm.start()]))
        after_tags.append(after_end[tm.start() : tb_end])
        scan_pos = tb_end
        while scan_pos < len(after_end) and after_end[scan_pos] in " \t":
            scan_pos += 1
    after_end_clean = "".join(after_pieces)

    all_tags = extracted_tags + after_tags
    if len(all_tags) == 1:
        tags_suffix = " " + all_tags[0]
    else:
        # Combine multiple `\tag`s into a single valid top-level `\tag{a, b}` (prevents KaTeX `Multiple \tag` error)
        labels: List[str] = []
        all_starred = True
        for t in all_tags:
            tm = re.match(r"\\tag(\*?)\{(.*)\}\Z", t, re.DOTALL)
            if tm:
                if tm.group(1) != "*":
                    all_starred = False
                lbl = tm.group(2).strip()
                if lbl and lbl not in labels:
                    labels.append(lbl)
        star = "*" if all_starred else ""
        tags_suffix = f" \\tag{star}{{{', '.join(labels)}}}"

    new_body = rebuilt_before_end + end_token + tags_suffix + after_end_clean
    return new_body, moved


def _mask_text_commands(math_body: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Temporarily replace `\\text{...}` / `\\mathrm{...}` bodies while trimming inner whitespace."""
    saved: List[Tuple[str, str]] = []
    out: List[str] = []
    cmd_re = re.compile(
        r"\\(text|textrm|textbf|textit|texttt|textsf|mathrm|operatorname|mbox)\s*\{"
    )
    i = 0
    while i < len(math_body):
        m = cmd_re.search(math_body, i)
        if not m:
            out.append(math_body[i:])
            break
        out.append(math_body[i : m.start()])
        brace_start = m.end() - 1
        brace_end = _find_braced_group(math_body, brace_start)
        if brace_end == -1:
            out.append(math_body[m.start() :])
            break
        cmd_name = m.group(1)
        inner = math_body[brace_start + 1 : brace_end - 1]
        # Collapse multi-space & trim leading/trailing spaces inside `\text{ ... }`
        cleaned_inner = re.sub(r"[ \t]+", " ", inner).strip()
        replacement = f"\\{cmd_name}{{{cleaned_inner}}}"
        placeholder = f"\uE010TXT{len(saved):04d}\uE011"
        saved.append((placeholder, replacement))
        out.append(placeholder)
        i = brace_end
    return "".join(out), saved


def _collapse_alnum_script_group(match: re.Match[str]) -> str:
    """Collapse OCR-spaced simple subscript/superscript groups like `_{p c q}` -> `_{pcq}`."""
    op = match.group(1)  # '_' or '^'
    inner = match.group(2).strip()
    # Only collapse when inner consists solely of single ASCII letters/digits/hyphens/commas separated by spaces
    if re.fullmatch(r"[A-Za-z0-9](?:\s+[A-Za-z0-9])+", inner):
        collapsed = re.sub(r"\s+", "", inner)
        return f"{op}{{{collapsed}}}"
    # Also collapse e.g. `p d q 1` or `1 0` mixed with simple tokens like `t_{p d 1}`
    if re.fullmatch(r"[A-Za-z0-9]+(?:\s+[A-Za-z0-9]+)+", inner):
        tokens = inner.split()
        # Only collapse if every token is 1-2 chars (OCR-split identifier like `p c q`, `p d 1`, `c l k`)
        if all(len(t) <= 2 for t in tokens):
            return f"{op}{{{''.join(tokens)}}}"
    return f"{op}{{{inner}}}"


def clean_math_expression(
    expr: str,
    *,
    is_display: bool = False,
    _move_tags: bool = True,
) -> Tuple[str, int]:
    """Normalize OCR spacing, chemical/unit formulas, and `\\tag` inside a single math expression."""
    changes = 0
    cur = expr
    if "\u2009" in cur:
        cur = re.sub(r"\u2009+", " ", cur)
        changes += 1

    if is_display and _move_tags:
        cur, moved = move_tag_outside_environments(cur)
        changes += moved

    # 1. Normalize `\tag {10.1}` -> `\tag{10.1}`
    new = re.sub(
        r"\\tag(\*?)\s*\{\s*([^}]+?)\s*\}",
        lambda m: f"\\tag{m.group(1)}{{{m.group(2).strip()}}}",
        cur,
    )
    if new != cur:
        changes += 1
        cur = new

    # 2. Protect `\text{...}` / `\mathrm{...}` / `\texttt{...}` inner content (trimming stray edge spaces)
    work, saved_texts = _mask_text_commands(cur)

    # 3. Remove OCR spaces between LaTeX command and its opening brace: `\frac {a}{b}` -> `\frac{a}{b}`
    work = re.sub(rf"\\({_LATEX_BRACE_CMDS})\s+\{{", r"\\\1{", work)

    # 4. Collapse OCR spaces around `_` and `^`: `T _ {c}` -> `T_{c}`, `10 ^ {7}` -> `10^{7}`
    #    Only strip space BEFORE `_`/`^` when preceded by a real atom (preserve left-subscripts like `x = _{2}F_{1}`).
    work = re.sub(r"([A-Za-z0-9\)\}\]\uE011])[ \t]*([_^])[ \t]*\{", r"\1\2{", work)
    work = re.sub(r"([_^])[ \t]+\{", r"\1{", work)
    work = re.sub(r"([A-Za-z0-9\)\}])[ \t]+([_^])[ \t]*([A-Za-z0-9\\])", r"\1\2\3", work)

    # 5. Collapse OCR-spaced simple subscript/superscript contents: `_{p c q}` -> `_{pcq}`
    work = re.sub(r"([_^])\{([^{}\\]+)\}", _collapse_alnum_script_group, work)

    # 6. Collapse OCR-spaced digits and decimals: `1 0^{7}` -> `10^{7}`, `0 . 1` -> `0.1`
    #    Guard against merging across `[_^]\d` (e.g. `\log_2 4`, `2^3 5`) or unbraced
    #    2-arg LaTeX commands (`\frac 1 2`, `\binom 5 2`).
    _unbraced_2arg_re = re.compile(
        r"\\(?:frac|dfrac|tfrac|binom|dbinom|tbinom|overset|underset|stackrel)\s*$"
    )
    _spaced_digit_re = re.compile(r"(?<![A-Za-z\\_^])(\d)[ \t]+(\d)")

    def _collapse_digits_once(s: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            before = s[: m.start()]
            if _unbraced_2arg_re.search(before):
                return m.group(0)
            return m.group(1) + m.group(2)

        return _spaced_digit_re.sub(_repl, s)

    prev = None
    while prev != work:
        prev = work
        work = _collapse_digits_once(work)
    work = re.sub(r"(\d)[ \t]*\.[ \t]*(\d)", r"\1.\2", work)

    # 7. Collapse 3+ isolated uppercase OCR letters: `M T B F` -> `MTBF`
    work = re.sub(
        r"(?<![\\A-Za-z])([A-Z](?:[ \t]+[A-Z]){2,})(?![A-Za-z])",
        lambda m: re.sub(r"[ \t]+", "", m.group(1)),
        work,
    )

    # 8. Normalize chemical / unit / degree formulas inside math
    # SiO2 / SiO_2 / SiO_{2} -> \mathrm{SiO_2}
    work = re.sub(r"(?<![\\A-Za-z])SiO(?:_\{?2\}?|2)\b", r"\\mathrm{SiO_2}", work)

    # Split `\mu m` / `\mu A` / `\mu F` / `\mu s` / `\mu V` / `\mu W` -> `\ \mu\mathrm{m}`
    # Guard against algebraic CMOS mobility formulas like `I = \mu W`, `I = 2 \mu W`, `\mu W / L`, `\mu V_{gs}`.
    _num_mu_unit_re = re.compile(
        r"(\d+(?:\.\d+)?)[ \t]*\\mu[ \t]*([mAFsVW])\b(?![_^])"
    )

    def _repl_num_mu(m: re.Match[str]) -> str:
        unit = m.group(2)
        after = work[m.end() :]
        before = work[: m.start()]
        # Don't turn algebraic ratio `\mu W / L` into unit `\mu\mathrm{W}`
        if re.match(r"^\s*/\s*[A-Za-z\\]", after):
            return m.group(0)
        # Don't turn CMOS current equations like `I = 2 \mu W` into microwatts
        if unit == "W" and re.search(
            r"(?:^|[^A-Za-z])I(?:_\{?[A-Za-z0-9]+\}?)?\s*=\s*$", before
        ):
            return m.group(0)
        return f"{m.group(1)}\\ \\mu\\mathrm{{{unit}}}"

    work = _num_mu_unit_re.sub(_repl_num_mu, work)

    # Degree Celsius `^\circ C` / `^{\circ} C` -> `^\circ\mathrm{C}`
    work = re.sub(r"\^\s*\{?\s*\\circ\s*\}?\s*C\b", r"^\\circ\\mathrm{C}", work)

    # Collapse redundant horizontal spaces (preserve newlines in display math)
    work = re.sub(r"[ \t]{2,}", " ", work)

    # Restore saved `\text{...}` / `\mathrm{...}` spans
    for placeholder, replacement in saved_texts:
        work = work.replace(placeholder, replacement)

    # Avoid double-wrapping `\mathrm{\mathrm{SiO_2}}`
    work = work.replace(r"\mathrm{\mathrm{SiO_2}}", r"\mathrm{SiO_2}")

    if not is_display:
        work = work.strip()

    if work != expr:
        changes += 1

    return work, changes


# Pure inline-math patterns starting with a number that must NEVER be mistaken for currency:
# - Numeric/algebraic fractions right before closing `$`: `$1/2$`, `$3/4$`, `$1/f$`, `$1/RC$`, `$0.5/(1+x)$`
_PURE_MATH_FRAC_RE = re.compile(
    r"^\s*\d+(?:[.,]\d+)?\s*/\s*(?:\d+(?:[.,]\d+)?|[A-Za-z](?:[A-Za-z0-9_^{}()+\-.*\\]*)|\([^)]+\))\s*$"
)
# - Numeric value + single-letter variable or SI/scientific unit right before closing `$`:
#   `$300 K$`, `$10 M$`, `$4.2 K$`, `$1 T$`, `$2k$`, `$3t$`, `$4b$`
_PURE_MATH_UNIT_RE = re.compile(
    r"^\s*\d+(?:[.,]\d+)?\s*(?:[A-Za-z]|Hz|kHz|MHz|GHz|THz|mV|kV|uV|µV|μV|"
    r"mA|uA|µA|μA|nA|pA|mW|uW|µW|μW|kW|MW|ps|ns|us|µs|μs|ms|fs|"
    r"nm|um|µm|μm|mm|cm|km|fF|pF|nF|uF|µF|μF|mF|Ω|kΩ|MΩ|dB|dBm|bps|kbps|Mbps|Gbps)\s*$"
)


def _has_prose_words(between: str) -> bool:
    """Return True if `between` contains natural-language prose words rather than math."""
    # Catch currency per-unit suffix like `100/chip` (multi-letter lowercase word after `/`)
    for w in re.findall(r"/([a-z]{2,})\b", between):
        if w not in _MATH_IDENT_ALLOWLIST:
            return True
    words = re.findall(r"(?:^|\s)([A-Za-z]{2,})(?=\s|$|[,.;:?!])", between)
    for w in words:
        wl = w.lower()
        if wl in _ENGLISH_PROSE_STOPWORDS:
            return True
        if wl not in _MATH_IDENT_ALLOWLIST and w.islower():
            return True
    return False


def _looks_like_currency_dollar(line: str, pos: int, next_dollar: int) -> bool:
    """Heuristically determine whether `$` at `pos` on `line` is currency rather than math."""
    after = line[pos + 1 :]
    num_m = re.match(r"(\d+(?:[.,]\d+)*)", after)
    if not num_m:
        return False

    num_str = num_m.group(1)
    rest_after_num = after[num_m.end() :]

    # If the very next char after the number is `$`, e.g. `$100$`, it's math (or numeric math).
    if rest_after_num.startswith("$"):
        return False

    # Case 0a (HTML tag boundary): `<td>$10</td>`, `<b>$100</b>` -> ALWAYS currency!
    # Prevents `<`/`>` inside `</td><td>` from fooling math-operator heuristics.
    if re.match(r"^[ \t]*</[A-Za-z]", rest_after_num):
        return True

    # Case 0b (GFM table cell boundary): `| A | $10 | ok | $20 |`
    # If on a GFM table row and the number is immediately followed by `|` (cell separator), it is currency!
    if line.lstrip().startswith("|") and re.match(r"^[ \t]*\|(?:[ \t]|$)", rest_after_num):
        return True

    # If a closing `$` exists later on this line, FIRST check whether `$...$` is clearly valid inline math!
    # This protects `$1/2$`, `$1/2 + 1/4$`, `$2k + 1$`, `$2k$`, `$3t$`, `$4b$`, `$300 K$`, `$10 M$`.
    if next_dollar != -1:
        between = line[pos + 1 : next_dollar]

        # Valid inline math NEVER crosses HTML tags (e.g. `</td><td>`, `</b> or <b>`)
        if _HTML_TAG_RE.search(between):
            return True

        crosses_table_cell = bool(
            line.lstrip().startswith("|") and re.search(r"[ \t]\|[ \t]", between)
        )
        if not crosses_table_cell:
            if _VIETNAMESE_LETTER_RE.search(between) and "\\" not in between:
                return True
            if _PURE_MATH_FRAC_RE.match(between) or _PURE_MATH_UNIT_RE.match(between):
                return False
            # Explicit LaTeX commands inside `$...$` (e.g. `$1.0\ \mathrm{V}$`, `$1 \text{ to } 2$`)
            if "\\" in between:
                return False
            # Prose words between this `$` and next `$` (e.g. `$100 and runs at $f = 2$`) -> currency!
            if _has_prose_words(between):
                return True
            # General balanced arithmetic/algebraic math (`$2k + 1$`, `$1/2 + 1/4$`, `$10^{7}$`, `$1 < x$`)
            if re.search(r"[_^=<>+\-*/]", between):
                return False

    # Case 1: Followed by Vietnamese/English currency unit or uppercase scale (`$3 triệu`, `$100 USD`, `$50/chip`, `$10M`)
    if _CURRENCY_FOLLOW_RE.match(rest_after_num) or _CURRENCY_SCALE_CS_RE.match(rest_after_num):
        return True

    # Case 2: No closing `$` later on this line -> definitely standalone currency (`$100`, `$10.000`)
    if next_dollar == -1:
        return True

    between = line[pos + 1 : next_dollar]

    # Case 3: Thousands-formatted number like `$10.000` or `$1,500` followed by non-math prose
    is_thousands = bool(re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", num_str))
    if is_thousands and not re.search(r"[\\^_=<>+\-*/]", between):
        return True

    # Case 4: Text between this `$` and next `$` contains Vietnamese diacritics without LaTeX
    if _VIETNAMESE_LETTER_RE.search(between) and "\\" not in between:
        return True

    # Case 5: Next `$` also starts `$digits` and text between has spaces/punctuation without math ops
    after_next = line[next_dollar + 1 :]
    if re.match(r"\d", after_next) and not re.search(r"[\\^_=<>+\-*/{}]", between):
        if re.search(r"\s+[A-Za-z]|[,;]\s+$", between):
            return True

    return False


def escape_currency_dollars(text: str) -> Tuple[str, int]:
    """Escape standalone currency `$` (e.g., `$3 triệu`, `$10.000`, `$100`) to `\\$` outside math.

    Also escapes unmatched stray `$` inside GFM table cells so MathJax never breaks across columns.
    Assumes fenced/inline code and YAML frontmatter are already masked.
    """
    escaped_count = 0
    # Protect `$$...$$` display blocks first so we never touch them (backslash-safe).
    disp_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
        mask_inline_math=False,
    )
    masked = disp_masker.mask(text)

    out_lines: List[str] = []
    for line in masked.split("\n"):
        # Fast path: no `$` on line
        if "$" not in line:
            out_lines.append(line)
            continue

        # Find all unescaped single `$` positions (skipping unclosed `$$` pairs)
        positions: List[int] = []
        i = 0
        n = len(line)
        while i < n:
            if line[i] == "$":
                if i + 1 < n and line[i + 1] == "$" and not is_escaped(line, i):
                    # Skip `$$` run (unclosed display math delimiter)
                    while i < n and line[i] == "$":
                        i += 1
                    continue
                if not is_escaped(line, i):
                    positions.append(i)
            i += 1

        if not positions:
            out_lines.append(line)
            continue

        # Walk positions left-to-right; distinguish currency `$` from `$...$` inline math pairs.
        to_escape: set[int] = set()
        idx = 0
        while idx < len(positions):
            p = positions[idx]
            next_p = positions[idx + 1] if idx + 1 < len(positions) else -1
            if _looks_like_currency_dollar(line, p, next_p):
                to_escape.add(p)
                idx += 1
            elif next_p != -1:
                # Treat `(p, next_p)` as a balanced inline math pair
                idx += 2
            else:
                # Odd trailing stray `$`! If inside a GFM table row, escape it so MathJax never bleeds.
                if line.lstrip().startswith("|") and line.rstrip().endswith("|"):
                    to_escape.add(p)
                idx += 1

        work_line = line
        if to_escape:
            escaped_count += len(to_escape)
            chars = list(work_line)
            for p in sorted(to_escape, reverse=True):
                chars[p] = r"\$"
            work_line = "".join(chars)

        # Also check per-cell parity in GFM table rows (runs even when `to_escape` was non-empty)
        if work_line.lstrip().startswith("|") and work_line.rstrip().endswith("|"):
            # Split by unescaped `|` (even-backslash safe)
            cells: List[str] = []
            start_c = 0
            for ci, ch in enumerate(work_line):
                if ch == "|" and not is_escaped(work_line, ci):
                    cells.append(work_line[start_c:ci])
                    start_c = ci + 1
            cells.append(work_line[start_c:])

            rebuilt_cells: List[str] = []
            for cell in cells:
                c_pos: List[int] = []
                ci = 0
                cn = len(cell)
                while ci < cn:
                    if cell[ci] == "$":
                        if ci + 1 < cn and cell[ci + 1] == "$" and not is_escaped(cell, ci):
                            while ci < cn and cell[ci] == "$":
                                ci += 1
                            continue
                        if not is_escaped(cell, ci):
                            c_pos.append(ci)
                    ci += 1

                if len(c_pos) % 2 == 1:
                    # Prefer escaping a currency-like `$digits` first; only fall back to last `$`
                    target_cp: int | None = None
                    for cp in c_pos:
                        if re.match(r"\d", cell[cp + 1 :]):
                            target_cp = cp
                            break
                    if target_cp is None:
                        target_cp = c_pos[-1]
                    chars = list(cell)
                    chars[target_cp] = r"\$"
                    escaped_count += 1
                    rebuilt_cells.append("".join(chars))
                else:
                    rebuilt_cells.append(cell)
            out_lines.append("|".join(rebuilt_cells))
            continue

        out_lines.append(work_line)

    restored = disp_masker.unmask("\n".join(out_lines))
    return restored, escaped_count


_MD_LINK_OR_URL_RE = re.compile(
    r"!?\[[^\]]*\]\([^)\n]*\)|!?\[\[[^\]\n]*\]\]|https?://[^\s<>)\]]+|<[A-Za-z][^>\n]*>"
)


def _tighten_inline_math_punctuation(text: str) -> Tuple[str, int]:
    """Tighten spaces around inline `$...$` before punctuation and inside parens (backslash-safe)."""
    count = 0

    # Mask display math first so `$$` is never touched
    disp_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
    )
    masked = disp_masker.mask(text)
    spans = iter_inline_math_spans(masked)
    if not spans:
        return text, 0

    # Rebuild string tightening `[(\[] [ \t]+ $...$` and `$...$ [ \t]+ [.,;:)\]]`
    out: List[str] = []
    last = 0
    for start, end in spans:
        before = masked[last:start]
        # Tighten opening paren/bracket before inline math: `( $x$` -> `($x$`
        m_before = re.search(r"([(\[])[ \t]+$", before)
        if m_before:
            before = before[: m_before.start()] + m_before.group(1)
            count += 1
        out.append(before)
        out.append(masked[start:end])
        last = end

        # Check trailing whitespace + punctuation immediately after closing `$`
        after_slice = masked[end:]
        m_after = re.match(r"[ \t]+([.,;:)\]])", after_slice)
        if m_after:
            out.append(m_after.group(1))
            last = end + m_after.end()
            count += 1

    out.append(masked[last:])
    return disp_masker.unmask("".join(out)), count


def normalize_prose_formulas_and_refs(
    text: str,
    *,
    tighten_punctuation: bool = True,
) -> Tuple[str, Dict[str, int]]:
    """Normalize split VLSI/unit/chemical OCR formulas and `EQ(X.y)` references outside code/math."""
    stats: Dict[str, int] = {
        "eq_refs_normalized": 0,
        "unit_formulas_normalized": 0,
        "chemical_formulas_normalized": 0,
        "vlsi_formulas_normalized": 0,
        "punctuation_tightened": 0,
    }

    # Mask display math FIRST so split prose+math patterns never corrupt `$$...$$`
    disp_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
    )
    work = disp_masker.mask(text)

    # First handle split prose+inline-math patterns BEFORE masking inline math:
    # 1. `C $^{2}$ MOS` / `C$^2$MOS` / `C $^{2}$MOS` -> `$\mathrm{C^2MOS}$`
    def _repl_c2mos(m: re.Match[str]) -> str:
        stats["vlsi_formulas_normalized"] += 1
        return r"$\mathrm{C^2MOS}$"

    work = re.sub(
        r"\bC\s*\$\s*\^\s*\{?\s*2\s*\}?\s*\$\s*MOS\b",
        _repl_c2mos,
        work,
    )

    # 2. Split units with inline `$\mu$`: `0.25 $\mu$ m` / `0.25 $\mu$m` -> `$0.25\ \mu\mathrm{m}$`
    def _repl_split_mu(m: re.Match[str]) -> str:
        stats["unit_formulas_normalized"] += 1
        return f"${m.group(1)}\\ \\mu\\mathrm{{{m.group(2)}}}$"

    work = re.sub(
        r"(?<![\w$])(\d+(?:\.\d+)?)\s*\$\s*\\mu\s*\$\s*([mAFsVW])\b",
        _repl_split_mu,
        work,
    )

    # 3a. Split degree C with inline `$^\circ$`: `70 $^\circ$ C` / `70 $^{\circ}$C` -> `$70^\circ\mathrm{C}$`
    def _repl_degc(m: re.Match[str]) -> str:
        stats["unit_formulas_normalized"] += 1
        return f"${m.group(1)}^\\circ\\mathrm{{C}}$"

    work = re.sub(
        r"(?<![\w$])(-?\d+(?:\.\d+)?)\s*\$\s*\^\s*\{?\s*\\circ\s*\}?\s*\$\s*C\b",
        _repl_degc,
        work,
    )

    work = disp_masker.unmask(work)

    # Mask BOTH display and inline math so bare prose replacements NEVER double-wrap `$...$` or `$$...$$`
    math_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
        mask_inline_math=True,
    )
    masked = math_masker.mask(work)

    # Also protect Markdown links/images, wikilinks, and bare URLs so `images/SiO2.png` / `[[SiO2]]` stay intact
    saved_links: List[Tuple[str, str]] = []

    def _mask_link(m: re.Match[str]) -> str:
        tok = f"\uE012LNK{len(saved_links):04d}\uE013"
        saved_links.append((tok, m.group(0)))
        return tok

    masked = _MD_LINK_OR_URL_RE.sub(_mask_link, masked)

    # 3b. Bare degree C in prose (`70°C`, `-40 °C`) -> `$70^\circ\mathrm{C}$` (SAFE: math is masked!)
    masked = re.sub(
        r"(?<![\w$])(-?\d+(?:\.\d+)?)\s*°\s*C\b",
        _repl_degc,
        masked,
    )

    # 4. Bare `\mu m` outside `$...$` (e.g. `0.25 \mu m`)
    def _repl_bare_mu(m: re.Match[str]) -> str:
        stats["unit_formulas_normalized"] += 1
        return f"${m.group(1)}\\ \\mu\\mathrm{{{m.group(2)}}}$"

    masked = re.sub(
        r"(?<!\w)(\d+(?:\.\d+)?)\s*\\mu\s*([mAFsVW])\b",
        _repl_bare_mu,
        masked,
    )

    # 5. Bare chemical `SiO2` / `SiO_2` in prose -> `$\mathrm{SiO_2}$`
    def _repl_sio2(m: re.Match[str]) -> str:
        stats["chemical_formulas_normalized"] += 1
        return r"$\mathrm{SiO_2}$"

    masked = re.sub(r"\bSiO_?2\b", _repl_sio2, masked)

    # 6. `EQ(X.y)` / `Eq. (X.y)` / `Eq.(X.y)` -> `Phương trình (X.y)` (skip 0-based `EQ(0)`)
    def _repl_eq(m: re.Match[str]) -> str:
        stats["eq_refs_normalized"] += 1
        return f"Phương trình ({m.group(1)})"

    masked = re.sub(
        r"\b(?:EQ|Eq\.?)\s*\(\s*([1-9]\d*(?:\.\d+)*)\s*\)",
        _repl_eq,
        masked,
    )

    for tok, orig_link in reversed(saved_links):
        masked = masked.replace(tok, orig_link)

    work = math_masker.unmask(masked)

    # 7. Tighten spaces around inline `$...$` before punctuation and inside parentheses (backslash-safe)
    if tighten_punctuation:
        work, n_tight = _tighten_inline_math_punctuation(work)
        stats["punctuation_tightened"] += n_tight

    return work, stats


def fix_math_and_ocr(text: str) -> MathFixResult:
    """Run all deterministic OCR math, LaTeX, unit, reference, and currency fixes.

    YAML frontmatter, fenced code blocks, inline code, and HTML comments are masked automatically.
    """
    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(text)

    stats: Dict[str, int] = {
        "display_math_fixed": 0,
        "inline_math_fixed": 0,
        "tags_moved": 0,
        "currency_escaped": 0,
        "eq_refs_normalized": 0,
        "unit_formulas_normalized": 0,
        "chemical_formulas_normalized": 0,
        "vlsi_formulas_normalized": 0,
        "punctuation_tightened": 0,
    }

    # Step 1: Escape standalone currency `$` BEFORE parsing inline math spans!
    work, cur_escaped = escape_currency_dollars(masked)
    stats["currency_escaped"] = cur_escaped

    # Step 2: Fix display math `$$...$$` blocks (backslash-safe: handles `\\$$` cleanly)
    def _fix_display_span(raw_block: str) -> str:
        inner = raw_block[2:-2]
        body_moved, moved = move_tag_outside_environments(inner)
        stats["tags_moved"] += moved
        cleaned, ch = clean_math_expression(body_moved, is_display=True, _move_tags=False)
        if ch or moved:
            stats["display_math_fixed"] += 1
        return f"$${cleaned}$$"

    work = replace_spans(work, iter_display_math_spans(work), _fix_display_span)

    # Step 3: Normalize split prose+math formulas (`C $^{2}$ MOS`, `0.25 $\mu$ m`, `SiO2`, `EQ(X.y)`)
    work, prose_stats = normalize_prose_formulas_and_refs(work, tighten_punctuation=False)
    for k, v in prose_stats.items():
        stats[k] = stats.get(k, 0) + v

    # Step 4: Fix inline math `$ ... $` (backslash-safe, display math protected)
    disp_masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=False,
        mask_inline_code=False,
        mask_html_comments=False,
        mask_display_math=True,
    )
    work = disp_masker.mask(work)

    def _fix_inline_span(raw_span: str) -> str:
        inner = raw_span[1:-1]
        cleaned, ch = clean_math_expression(inner, is_display=False)
        if ch or cleaned != inner:
            stats["inline_math_fixed"] += 1
        return f"${cleaned}$"

    work = replace_spans(work, iter_inline_math_spans(work), _fix_inline_span)
    work = disp_masker.unmask(work)

    # Step 5: Final punctuation tightening pass after inline trimming
    work, n_tight = _tighten_inline_math_punctuation(work)
    stats["punctuation_tightened"] += n_tight

    final_text = masker.unmask(work)
    return MathFixResult(text=final_text, stats=stats)
