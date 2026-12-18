"""Canonical Obsidian YAML frontmatter manager and safe vault backlink rename.

Canonical YAML schema (matching Obsidian textbook-layout.css contract):
- title
- book
- authors
- chapter
- source_pages
- aliases (includes original filename stem)
- tags
- cssclasses: [textbook]
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import quote, unquote

import yaml

from .spans import SpanMasker


_FRONTMATTER_BLOCK_RE = re.compile(
    r"\A\ufeff?---[ \t]*\r?\n(?:(.*?)\r?\n)?---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)

# Canonical top-level key ordering for textbook notes
_CANONICAL_KEY_ORDER = (
    "title",
    "book",
    "authors",
    "chapter",
    "source_pages",
    "aliases",
    "tags",
    "cssclasses",
)

# Forbidden filename characters on Windows / Obsidian vaults (including ASCII control chars)
_FORBIDDEN_FILENAME_CHARS_RE = re.compile(r'[:*?"<>|/\\\x00-\x1f]')

# Windows reserved device names (case-insensitive, stem before first dot)
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_H1_CHAPTER_RE = re.compile(
    r"^\s*#\s+(?:Chương|Chapter)\s+(\d+)\s*[:\-–—]?\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_H1_APPENDIX_RE = re.compile(
    r"^\s*#\s+(?:Phụ lục|Appendix)\s+([A-Za-z0-9]+)\s*[:\-–—]?\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_H1_GENERIC_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)
_PAGE_RANGE_STEM_RE = re.compile(r"^(\d+)\s*[-–]\s*(\d+)(?:\.[A-Za-z0-9_-]+)*$")


@dataclass
class FrontmatterOptions:
    """Optional overrides when building or updating Obsidian YAML frontmatter."""

    title: Optional[str] = None
    book: Optional[str] = None
    authors: Optional[List[str]] = None
    chapter: Optional[Union[int, str]] = None
    source_pages: Optional[str] = None
    aliases: Optional[List[str]] = None
    tags: Optional[List[str]] = None
    cssclasses: Optional[List[str]] = None
    source_stem: Optional[str] = None
    overwrite: bool = False


@dataclass
class BacklinkUpdate:
    """Details of backlink rewrites within a single vault file."""

    file_path: Path
    replacements: int
    original_links: List[str] = field(default_factory=list)


@dataclass
class RenameReport:
    """Structured result of `safe_rename_with_backlinks`."""

    old_path: Path
    new_path: Path
    dry_run: bool
    applied: bool
    updated_files: List[BacklinkUpdate] = field(default_factory=list)
    backlink_count: int = 0
    sha256_verified: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "old_path": str(self.old_path),
            "new_path": str(self.new_path),
            "dry_run": self.dry_run,
            "applied": self.applied,
            "backlink_count": self.backlink_count,
            "sha256_verified": self.sha256_verified,
            "updated_files": [
                {
                    "file_path": str(u.file_path),
                    "replacements": u.replacements,
                    "original_links": u.original_links,
                }
                for u in self.updated_files
            ],
            "warnings": list(self.warnings),
        }


def _parse_frontmatter_raw(
    text: str,
) -> Tuple[Dict[str, Any], str, Optional[str], Optional[str]]:
    """Parse leading YAML frontmatter returning `(meta, body, raw_block, yaml_error)`."""
    m = _FRONTMATTER_BLOCK_RE.match(text)
    if not m:
        return {}, text.lstrip("\ufeff"), None, None
    raw_yaml = m.group(1) or ""
    raw_block = m.group(0)
    body = text[m.end() :].lstrip("\r\n")
    if not raw_yaml.strip():
        return {}, body, raw_block, None
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        return {}, body, raw_block, f"Invalid YAML frontmatter preserved untouched: {exc}"
    if loaded is None:
        return {}, body, raw_block, None
    if not isinstance(loaded, dict):
        return (
            {},
            body,
            raw_block,
            "Frontmatter YAML is not a mapping; preserved untouched.",
        )
    return loaded, body, raw_block, None


def parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Parse leading YAML frontmatter if present; returns `(metadata_dict, body)`.

    Supports UTF-8 BOM, CRLF line endings, and empty frontmatter (`---\\n---`).
    On malformed YAML, returns `({}, text)` without silently stripping the raw block.
    """
    loaded, body, raw_block, err = _parse_frontmatter_raw(text)
    if err is not None:
        return {}, text
    return loaded, body


def render_frontmatter(meta: Dict[str, Any]) -> str:
    """Serialize metadata dict into clean YAML frontmatter in canonical key order."""
    ordered: Dict[str, Any] = {}
    for key in _CANONICAL_KEY_ORDER:
        if key in meta and meta[key] is not None:
            ordered[key] = meta[key]
    for key, val in meta.items():
        if key not in ordered and val is not None:
            ordered[key] = val

    dumped = yaml.safe_dump(
        ordered,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=120,
    ).strip()
    return f"---\n{dumped}\n---"


def _normalize_chapter_value(val: Any) -> Optional[Union[int, str]]:
    """Normalize chapter to `int` when purely numeric, else trimmed non-empty `str` (e.g. `'A'`)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    return s


def _chapter_to_tag(chapter: Union[int, str]) -> Optional[str]:
    """Convert chapter number/label into a canonical Obsidian tag (`chuong-08` or `phu-luc-a`)."""
    if isinstance(chapter, int):
        return f"chuong-{chapter:02d}"
    s = str(chapter).strip()
    if not s:
        return None
    if s.isdigit():
        return f"chuong-{int(s):02d}"
    # Strip optional leading "Phụ lục" / "Appendix" / "Chương" / "Chapter"
    cleaned = re.sub(
        r"^(?:phụ\s*lục|appendix|chương|chapter)\s+",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned.lower()).strip("-")
    if not slug:
        return None
    if slug[0].isdigit():
        return f"chuong-{slug}"
    return f"phu-luc-{slug}"


def _as_str_list(val: Any) -> List[str]:
    """Coerce scalar string or YAML list into a list of stripped non-empty strings.

    Preserves commas inside scalar strings (e.g. `"Smith, Jr."`, `"Weste, Harris - Ch10"`).
    """
    if val is None:
        return []
    if isinstance(val, list):
        return [str(item).strip() for item in val if item is not None and str(item).strip()]
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    s = str(val).strip()
    return [s] if s else []


def _infer_chapter_and_title(body: str) -> Tuple[Optional[Union[int, str]], Optional[str]]:
    """Infer chapter number/label and full title from document H1 headings (ignoring code blocks)."""
    masker = SpanMasker(
        mask_frontmatter=False,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked_body = masker.mask(body)

    m = _H1_CHAPTER_RE.search(masked_body)
    if m:
        ch = int(m.group(1))
        subtitle = m.group(2).strip()
        return ch, f"Chương {ch}: {subtitle}"

    ma = _H1_APPENDIX_RE.search(masked_body)
    if ma:
        label = ma.group(1).strip()
        subtitle = ma.group(2).strip()
        return label, f"Phụ lục {label}: {subtitle}"

    # Look for split H1s (`# Title` + `# 10` or `# 10` + `# Title`)
    h1s = [hm.group(1).strip() for hm in _H1_GENERIC_RE.finditer(masked_body[:1500])]
    if len(h1s) >= 2:
        if h1s[0].isdigit() and not h1s[1].isdigit():
            ch = int(h1s[0])
            return ch, f"Chương {ch}: {h1s[1]}"
        if h1s[1].isdigit() and not h1s[0].isdigit():
            ch = int(h1s[1])
            return ch, f"Chương {ch}: {h1s[0]}"
    if h1s:
        return None, h1s[0]
    return None, None


_ALIAS_CH_PAD_RE = re.compile(r"\b(chương|chapter)\s+0*(\d+)\b", re.IGNORECASE)


def _alias_dedupe_key(s: str) -> str:
    """Normalize an alias key so zero-padded chapter prefixes compare equal (`Chương 01` == `Chương 1`)."""
    norm = unicodedata.normalize("NFC", s).strip()
    return _ALIAS_CH_PAD_RE.sub(lambda m: f"{m.group(1).lower()} {int(m.group(2))}", norm)


def _dedupe_aliases(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if not s:
            continue
        key = _alias_dedupe_key(s)
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _dedupe_str_list(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def ensure_frontmatter(
    text: str,
    opts: Optional[FrontmatterOptions] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Build or update canonical Obsidian textbook YAML frontmatter.

    Preserves existing metadata keys (including scalar YAML values and BOM/CRLF)
    unless `opts.overwrite=True`. On invalid YAML frontmatter, preserves the raw
    block untouched with a warning rather than silently discarding user metadata.
    Ensures `cssclasses` includes `textbook`, `aliases` includes `source_stem`
    when given, and `tags` includes `chuong-XX` / `phu-luc-x` when chapter is known.
    """
    opts = opts or FrontmatterOptions()
    existing, body, raw_block, yaml_err = _parse_frontmatter_raw(text)
    if yaml_err is not None:
        warnings.warn(yaml_err, UserWarning, stacklevel=2)
        return text, {}

    meta: Dict[str, Any] = dict(existing)

    inferred_chapter, inferred_title = _infer_chapter_and_title(body)

    # title
    if opts.title is not None and (opts.overwrite or not meta.get("title")):
        meta["title"] = opts.title
    elif not meta.get("title") and inferred_title:
        meta["title"] = inferred_title

    # book
    if opts.book is not None and (opts.overwrite or not meta.get("book")):
        meta["book"] = opts.book
    elif "book" not in meta:
        meta["book"] = ""

    # authors (coerce scalar string to list)
    if opts.authors is not None and (opts.overwrite or not meta.get("authors")):
        meta["authors"] = list(opts.authors)
    elif "authors" not in meta:
        meta["authors"] = []
    elif not isinstance(meta["authors"], list):
        meta["authors"] = _as_str_list(meta["authors"])

    # chapter (supports int or string labels like Appendix "A")
    existing_ch = _normalize_chapter_value(meta.get("chapter"))
    opt_ch = _normalize_chapter_value(opts.chapter)
    if opt_ch is not None and (opts.overwrite or existing_ch is None):
        meta["chapter"] = opt_ch
    elif existing_ch is not None:
        meta["chapter"] = existing_ch
    elif inferred_chapter is not None:
        meta["chapter"] = inferred_chapter
    elif "chapter" in meta and existing_ch is None:
        meta.pop("chapter", None)

    # source_pages
    if opts.source_pages is not None and (
        opts.overwrite or not meta.get("source_pages")
    ):
        meta["source_pages"] = opts.source_pages
    elif not meta.get("source_pages") and opts.source_stem:
        pm = _PAGE_RANGE_STEM_RE.match(opts.source_stem)
        if pm:
            meta["source_pages"] = f"{pm.group(1)}–{pm.group(2)} (PDF)"
        else:
            meta.setdefault("source_pages", "")
    else:
        meta.setdefault("source_pages", "")

    # aliases (retain existing list OR scalar string + old filename stem + opts.aliases)
    # When frontmatter ALREADY exists with non-empty `aliases` (and not overwrite), do NOT
    # append `opts.source_stem` so Pass 2 on a renamed chapter file is 100% 0-byte identical.
    existing_aliases: List[str] = (
        _as_str_list(meta.get("aliases"))
        if (not opts.overwrite and "aliases" in meta)
        else []
    )
    aliases: List[str] = list(existing_aliases)
    if opts.source_stem and not (raw_block is not None and existing_aliases and not opts.overwrite):
        aliases.append(opts.source_stem)
    if opts.aliases:
        aliases.extend(opts.aliases)
    if meta.get("chapter") is not None and meta.get("title"):
        # Add clean dash-formatted alias (e.g. `Chương 10 - Thiết kế mạch tuần tự`)
        dash_title = re.sub(r":\s*", " - ", str(meta["title"]), count=1)
        aliases.append(dash_title)
    meta["aliases"] = _dedupe_aliases(aliases)

    # tags (retain existing list OR scalar string)
    tags: List[str] = []
    if not opts.overwrite and "tags" in meta:
        tags.extend(_as_str_list(meta.get("tags")))
    if opts.tags:
        tags.extend(opts.tags)
    if meta.get("chapter") is not None:
        ch_tag = _chapter_to_tag(meta["chapter"])
        if ch_tag:
            tags.append(ch_tag)
    if "sach" not in tags:
        tags.append("sach")
    meta["tags"] = _dedupe_str_list(tags)

    # cssclasses (retain existing list OR scalar string + migrate legacy `cssclass`, always ensure `textbook`)
    css: List[str] = []
    if not opts.overwrite:
        if "cssclasses" in meta:
            css.extend(_as_str_list(meta.get("cssclasses")))
        if "cssclass" in meta:
            css.extend(_as_str_list(meta.pop("cssclass")))
    else:
        meta.pop("cssclass", None)
    if opts.cssclasses:
        css.extend(opts.cssclasses)
    if "textbook" not in css:
        css.append("textbook")
    meta["cssclasses"] = _dedupe_str_list(css)

    yaml_block = render_frontmatter(meta)
    clean_body = body.lstrip("\r\n")
    new_text = f"{yaml_block}\n\n{clean_body}" if clean_body else f"{yaml_block}\n"
    return new_text, meta


def validate_safe_filename(name: str) -> str:
    """Validate and NFC-normalize a target Markdown filename (no forbidden Windows/Obsidian chars)."""
    raw_nfc = unicodedata.normalize("NFC", name)
    if _FORBIDDEN_FILENAME_CHARS_RE.search(raw_nfc):
        bad = sorted(set(_FORBIDDEN_FILENAME_CHARS_RE.findall(raw_nfc)))
        raise ValueError(
            f"Filename {raw_nfc!r} contains forbidden characters: {bad}. "
            "Replace ':' with ' - ' and remove path/wildcard characters."
        )
    nfc = raw_nfc.strip()
    if not nfc:
        raise ValueError("Target filename must not be empty.")
    if nfc in (".", "..") or nfc.endswith("."):
        raise ValueError(f"Filename {nfc!r} is invalid on Windows/Obsidian.")
    stem_for_reserved = nfc.split(".", 1)[0].strip().upper()
    if stem_for_reserved in _WINDOWS_RESERVED_NAMES:
        raise ValueError(
            f"Filename {nfc!r} uses Windows reserved device name {stem_for_reserved!r}."
        )
    if not nfc.lower().endswith(".md"):
        nfc += ".md"
    return nfc


def _encode_md_link_path(path_str: str, *, force_full_quote: bool = False) -> str:
    """URL-encode a Markdown link target path (always encoding whitespace as `%20`)."""
    if force_full_quote:
        return quote(path_str, safe="/:")
    if any(ch.isspace() for ch in path_str):
        return re.sub(r"\s", lambda m: quote(m.group(0)), path_str)
    return path_str


def _rewrite_backlinks_in_text(
    text: str,
    old_stem: str,
    new_stem: str,
    old_filename: str,
    new_filename: str,
    *,
    src_path: Optional[Path] = None,
    vault_root: Optional[Path] = None,
    md_file_path: Optional[Path] = None,
) -> Tuple[str, int, List[str]]:
    """Rewrite Obsidian wikilinks and Markdown links pointing to `old_stem`/`old_filename`.

    Protects YAML frontmatter, fenced code blocks, inline code, and HTML comments via `SpanMasker`.
    When `src_path`, `vault_root`, and `md_file_path` are supplied, resolves folder-qualified
    links so identically-named notes in other folders (e.g. `BookB/ch1` when renaming `BookA/ch1`)
    are NEVER falsely rewritten.
    """
    replaced_links: List[str] = []

    old_stem_nfc = unicodedata.normalize("NFC", old_stem)
    old_file_nfc = unicodedata.normalize("NFC", old_filename)

    src_resolved = src_path.resolve() if src_path else None
    vault_resolved = vault_root.resolve() if vault_root else None
    md_dir_resolved = md_file_path.resolve().parent if md_file_path else None

    src_parent_rel_posix: Optional[str] = None
    if src_resolved and vault_resolved:
        try:
            rel_p = src_resolved.parent.relative_to(vault_resolved).as_posix()
            src_parent_rel_posix = "" if rel_p == "." else rel_p
        except ValueError:
            src_parent_rel_posix = None

    def _folder_matches_src(folder_raw: str, *, is_wikilink: bool) -> bool:
        """Check whether a link's folder prefix actually refers to `src_path`."""
        folder_norm = unicodedata.normalize("NFC", folder_raw).replace("\\", "/").strip("/")
        if not folder_norm:
            if src_resolved is None or md_dir_resolved is None:
                return True
            if not is_wikilink:
                # Unqualified Markdown relative link `[Ch1](ch01.md)` resolves strictly
                # relative to `md_dir_resolved` — NEVER rewrite links in unrelated folders!
                try:
                    return (md_dir_resolved / old_file_nfc).resolve() == src_resolved
                except OSError:
                    return False
            # Unqualified Obsidian wikilink `[[ch01]]`: resolves vault-wide UNLESS the
            # linking folder has its own identically named local note.
            if md_dir_resolved != src_resolved.parent:
                try:
                    if (md_dir_resolved / old_file_nfc).is_file():
                        return False
                except OSError:
                    pass
            return True
        if src_resolved is None:
            return True
        # Check relative to linking note's directory
        if md_dir_resolved is not None:
            try:
                if (md_dir_resolved / folder_norm / old_file_nfc).resolve() == src_resolved:
                    return True
            except OSError:
                pass
        # Check relative to vault root
        if vault_resolved is not None:
            try:
                if (vault_resolved / folder_norm / old_file_nfc).resolve() == src_resolved:
                    return True
            except OSError:
                pass
        # Check suffix match on vault-relative parent path (Obsidian shortest-unique folder path)
        if src_parent_rel_posix is not None:
            p_low = src_parent_rel_posix.lower()
            f_low = folder_norm.lower()
            if p_low == f_low or p_low.endswith("/" + f_low):
                return True
        return False

    masker = SpanMasker(
        mask_frontmatter=True,
        mask_fenced_code=True,
        mask_inline_code=True,
        mask_html_comments=True,
    )
    masked = masker.mask(text)

    # 1. Obsidian wikilinks (case-insensitive per Obsidian link semantics):
    #    `[[old_stem]]`, `[[OLD_STEM]]`, `[[old_stem.md]]`, `[[old_stem|alias]]`,
    #    `[[old_stem#h]]`, `[[path/old_stem#h|alias]]`, `[[path\old_stem]]` (NFC or NFD)
    wiki_generic_re = re.compile(
        r"(?P<prefix>\[\[)(?P<target>[^\]|#]+?)(?P<suffix>(?:#[^\]|]*)?(?:\|[^\]]*)?\]\])"
    )

    def _repl_wiki(m: re.Match[str]) -> str:
        raw_target = m.group("target")
        norm_target = unicodedata.normalize("NFC", raw_target)
        # Split on last `/` or `\`
        sep_idx = max(norm_target.rfind("/"), norm_target.rfind("\\"))
        if sep_idx != -1:
            # Preserve original separator style from raw_target by splitting on last sep in raw_target
            raw_sep_idx = max(raw_target.rfind("/"), raw_target.rfind("\\"))
            folder_with_sep = raw_target[: raw_sep_idx + 1]
            folder_only = norm_target[:sep_idx]
            leaf_nfc = norm_target[sep_idx + 1 :]
        else:
            folder_with_sep = ""
            folder_only = ""
            leaf_nfc = norm_target

        has_md_ext = False
        if leaf_nfc.lower() == old_stem_nfc.lower():
            has_md_ext = False
        elif leaf_nfc.lower() == old_file_nfc.lower():
            has_md_ext = True
        else:
            return m.group(0)

        if not _folder_matches_src(folder_only, is_wikilink=True):
            return m.group(0)

        replaced_links.append(m.group(0))
        new_leaf = new_filename if has_md_ext else new_stem
        return f"{m.group('prefix')}{folder_with_sep}{new_leaf}{m.group('suffix')}"

    out = wiki_generic_re.sub(_repl_wiki, masked)

    # 2. Markdown links (O(n) balanced-paren scanner supporting parens, apostrophes, `<...>`, and titles):
    #    `[label](old_filename)`, `[label](Ch1 (Rev 2).md)`, `[label](O'Reilly.md)`,
    #    `[label](<dir/my file.md>)`, `[label](dir/my file.md "title")`, Windows `\` and URL-encoded variants
    md_open_re = re.compile(r"\[[^\]]*\]\(")
    md_title_tail_re = re.compile(
        r"^(?P<target>.*?)(?P<title>[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'))?(?P<trail>[ \t]*)$"
    )

    def _rewrite_md_target(
        full_match: str,
        prefix: str,
        target_raw: str,
        is_angle: bool,
        title_part: str,
        close: str,
    ) -> str:
        target = target_raw.strip()
        if not target or re.match(r"^(?:https?:|mailto:|data:|#)", target, re.IGNORECASE):
            return full_match

        # Split optional fragment `#anchor`
        if "#" in target:
            path_part, frag = target.split("#", 1)
            frag_str = "#" + frag
        else:
            path_part, frag_str = target, ""

        decoded_path = unicodedata.normalize("NFC", unquote(path_part))
        decoded_slash = decoded_path.replace("\\", "/")

        if decoded_slash.lower() == old_file_nfc.lower():
            dir_prefix = ""
            folder_only = ""
        elif decoded_slash.lower().endswith("/" + old_file_nfc.lower()):
            # Keep original separator style in dir_prefix
            dir_prefix = decoded_path[: -len(old_file_nfc)]
            folder_only = decoded_slash[: -len(old_file_nfc) - 1]
        else:
            return full_match

        if not _folder_matches_src(folder_only, is_wikilink=False):
            return full_match

        replaced_links.append(full_match)

        # Determine whether percent-encoding was used for non-space chars
        was_full_encoded = (path_part != decoded_path) and (
            path_part.replace("%20", " ") != decoded_path
        )
        new_raw = dir_prefix + new_filename
        if is_angle:
            rendered_target = f"<{new_raw}{frag_str}>"
        else:
            encoded_path = _encode_md_link_path(
                new_raw.replace("\\", "/") if "\\" in dir_prefix else new_raw,
                force_full_quote=was_full_encoded,
            )
            rendered_target = f"{encoded_path}{frag_str}"
        return f"{prefix}{rendered_target}{title_part}{close}"

    md_parts: List[str] = []
    pos = 0
    n_out = len(out)
    while pos < n_out:
        m_open = md_open_re.search(out, pos)
        if not m_open:
            md_parts.append(out[pos:])
            break
        md_parts.append(out[pos : m_open.start()])
        prefix = m_open.group(0)
        p = m_open.end()
        line_end = out.find("\n", p)
        if line_end == -1:
            line_end = n_out

        # Angle-bracket target `[label](<path with spaces> "title")`
        if p < line_end and out[p] == "<":
            gt = out.find(">", p + 1, line_end)
            if gt != -1:
                after_gt = out[gt + 1 : line_end]
                m_close = re.match(
                    r"^(?P<title>(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'))?)(?P<close>[ \t]*\))",
                    after_gt,
                )
                if m_close:
                    end_idx = gt + 1 + m_close.end()
                    full_m = out[m_open.start() : end_idx]
                    md_parts.append(
                        _rewrite_md_target(
                            full_m,
                            prefix,
                            out[p + 1 : gt],
                            True,
                            m_close.group("title") or "",
                            m_close.group("close"),
                        )
                    )
                    pos = end_idx
                    continue

        # Standard target with balanced parentheses and apostrophes
        k = p
        paren_depth = 0
        found_close = -1
        while k < line_end:
            ch = out[k]
            if ch == "\\" and k + 1 < line_end:
                k += 2
                continue
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                if paren_depth == 0:
                    found_close = k
                    break
                paren_depth -= 1
            k += 1

        if found_close == -1:
            md_parts.append(prefix)
            pos = p
            continue

        inner = out[p:found_close]
        m_tail = md_title_tail_re.match(inner)
        raw_t = m_tail.group("target") if m_tail else inner
        title_p = (m_tail.group("title") or "") if m_tail else ""
        trail_ws = (m_tail.group("trail") or "") if m_tail else ""
        full_m = out[m_open.start() : found_close + 1]
        md_parts.append(
            _rewrite_md_target(
                full_m,
                prefix,
                raw_t,
                False,
                title_p,
                trail_ws + ")",
            )
        )
        pos = found_close + 1

    out = "".join(md_parts)
    return masker.unmask(out), len(replaced_links), replaced_links


def safe_rename_with_backlinks(
    md_path: Path,
    new_name: str,
    vault_root: Optional[Path] = None,
    dry_run: bool = True,
) -> RenameReport:
    """Safely rename a Markdown note and update all Obsidian/Markdown backlinks under `vault_root`.

    - Validates zero forbidden characters (`:`, `*`, `?`, `"`, `<`, `>`, `|`, `/`, `\\`, control chars)
      and rejects Windows reserved device names (`CON`, `NUL`, `AUX`, `PRN`, `COM1`-`COM9`, `LPT1`-`LPT9`).
    - Scans every `*.md` under `vault_root` (defaults to `md_path.parent`) for
      `[[old_stem]]`, `[[old_stem.md]]`, `[[old_stem|...]]`, `[[old_stem#...]]`, and `[...](old_file.md)`
      while protecting YAML frontmatter & code blocks and preventing cross-folder basename collisions.
    - Defaults to `dry_run=True` (writes nothing to disk).
    - When `dry_run=False`, writes the new file (supporting case-only Windows renames safely via temp file),
      verifies exact byte length + SHA-256 integrity against the original, updates all vault backlinks
      preserving original LF/CRLF newlines, and ONLY THEN removes the old file.
    """
    src = Path(md_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source Markdown file not found: {src}")

    safe_name = validate_safe_filename(new_name)
    dst = src.parent / safe_name
    root = Path(vault_root).expanduser().resolve() if vault_root else src.parent

    report = RenameReport(
        old_path=src,
        new_path=dst,
        dry_run=dry_run,
        applied=False,
    )

    if vault_root is None:
        report.warnings.append(
            f"vault_root not specified; backlink scan is limited to {root}."
        )

    src_name_nfc = unicodedata.normalize("NFC", src.name)
    dst_name_nfc = unicodedata.normalize("NFC", dst.name)
    if src_name_nfc == dst_name_nfc and src.parent == dst.parent:
        report.warnings.append("Source and target filenames are identical; no action needed.")
        return report

    is_case_only_rename = (
        src.parent == dst.parent
        and src_name_nfc.lower() == dst_name_nfc.lower()
        and src_name_nfc != dst_name_nfc
    )

    if not is_case_only_rename and dst.exists():
        raise FileExistsError(f"Target file already exists and will not be overwritten: {dst}")

    old_stem = unicodedata.normalize("NFC", src.stem)
    new_stem = unicodedata.normalize("NFC", dst.stem)
    old_filename = src_name_nfc
    new_filename = dst_name_nfc

    # Scan all vault markdown files for backlinks (preserving original newline style)
    pending_writes: List[Tuple[Path, bytes]] = []
    if root.exists():
        for md_file in sorted(root.rglob("*.md")):
            try:
                raw_bytes = md_file.read_bytes()
                content = raw_bytes.decode("utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                report.warnings.append(f"Could not read {md_file}: {exc}")
                continue
            had_crlf = "\r\n" in content
            norm_content = content.replace("\r\n", "\n")
            updated, count, links = _rewrite_backlinks_in_text(
                norm_content,
                old_stem=old_stem,
                new_stem=new_stem,
                old_filename=old_filename,
                new_filename=new_filename,
                src_path=src,
                vault_root=root,
                md_file_path=md_file,
            )
            if count > 0:
                if had_crlf:
                    updated = updated.replace("\n", "\r\n")
                target_file = dst if md_file.resolve() == src else md_file
                report.updated_files.append(
                    BacklinkUpdate(
                        file_path=target_file,
                        replacements=count,
                        original_links=links,
                    )
                )
                report.backlink_count += count
                pending_writes.append((target_file, updated.encode("utf-8")))

    if dry_run:
        return report

    # Step 1: Read original bytes & compute SHA-256
    src_bytes = src.read_bytes()
    src_sha256 = hashlib.sha256(src_bytes).hexdigest()

    # Step 2: Write new file (two-step via temp file for case-only Windows rename) & verify SHA-256
    if is_case_only_rename:
        tmp_dst = src.parent / f".{src.name}.{src_sha256[:8]}.rename_tmp"
        tmp_dst.write_bytes(src_bytes)
        tmp_bytes = tmp_dst.read_bytes()
        tmp_sha256 = hashlib.sha256(tmp_bytes).hexdigest()
        if len(tmp_bytes) != len(src_bytes) or tmp_sha256 != src_sha256:
            try:
                tmp_dst.unlink()
            except OSError:
                pass
            raise IOError(
                f"Integrity verification failed when staging {dst}: "
                f"expected sha256={src_sha256}, got {tmp_sha256}."
            )
        report.sha256_verified = True
        src.unlink()
        tmp_dst.rename(dst)
    else:
        dst.write_bytes(src_bytes)
        dst_bytes = dst.read_bytes()
        dst_sha256 = hashlib.sha256(dst_bytes).hexdigest()

        if len(dst_bytes) != len(src_bytes) or dst_sha256 != src_sha256:
            try:
                dst.unlink()
            except OSError:
                pass
            raise IOError(
                f"Integrity verification failed when writing {dst}: "
                f"expected sha256={src_sha256}, got {dst_sha256}."
            )
        report.sha256_verified = True

    # Step 3: Update backlinks across all affected files (preserving original newlines)
    for target_file, updated_bytes in pending_writes:
        target_file.write_bytes(updated_bytes)

    # Step 4: Only after integrity check & backlink updates succeed, remove original file
    if not is_case_only_rename:
        src.unlink()
    report.applied = True
    return report
