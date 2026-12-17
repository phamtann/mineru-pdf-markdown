"""Domain glossaries and custom glossary loading for consistent parallel translation.

Supports loading glossaries from YAML, JSON, and Markdown tables, plus built-in
technical glossaries (`vlsi`, `cs`, `general`), deterministic `prompt_block()`
generation for prompt-cache hits, and stable `fingerprint()` hashing for
checkpoint invalidation.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import yaml
except ImportError:  # pragma: no cover - optional fallback when PyYAML absent
    yaml = None  # type: ignore[assignment]

BUILTIN_DOMAINS: Tuple[str, ...] = ("vlsi", "cs", "general")


@dataclass(frozen=True)
class GlossaryEntry:
    """Single source -> target terminology mapping."""

    source: str
    target: str
    note: str = ""

    def normalized_key(self) -> str:
        return re.sub(r"\s+", " ", self.source.strip().lower())


_BUILTIN_GLOSSARIES: Dict[str, Tuple[List[str], List[Tuple[str, str, str]]]] = {
    "vlsi": (
        [
            "Use standard Vietnamese CMOS/VLSI engineering terminology; on first occurrence of specialized terms keep the English term in parentheses (e.g., 'mạch chốt (latch)', 'thời gian thiết lập (setup time)').",
            "Keep hardware identifiers, signal names, SPICE directives, Verilog/SystemVerilog keywords, and standard acronyms (CMOS, NMOS, PMOS, MOSFET, VLSI, ASIC, FPGA, SRAM, DRAM, PLL, DLL, MTBF, SPICE, FinFET, SOI) unchanged.",
            "Preserve mathematical timing variables ($t_{setup}$, $t_{hold}$, $t_{pcq}$, $t_{ccq}$, $t_{pdq}$, $t_{cdq}$, $T_c$, $V_{DD}$, $V_{th}$) exactly without translating subscripts.",
        ],
        [
            ("latch", "mạch chốt (latch)", "level-sensitive sequential element"),
            ("flip-flop", "flip-flop", "edge-triggered sequential element"),
            ("D flip-flop", "flip-flop D", ""),
            ("pulsed latch", "mạch chốt xung (pulsed latch)", ""),
            ("setup time", "thời gian thiết lập (setup time)", ""),
            ("hold time", "thời gian giữ (hold time)", ""),
            ("clock skew", "độ lệch xung nhịp (clock skew)", ""),
            ("clock jitter", "nhiễu pha xung nhịp (clock jitter)", ""),
            ("clock gating", "cổng hóa xung nhịp (clock gating)", ""),
            ("clock distribution", "phân phối xung nhịp (clock distribution)", ""),
            ("contamination delay", "trễ nhiễm (contamination delay)", ""),
            ("propagation delay", "trễ lan truyền (propagation delay)", ""),
            ("sequencing overhead", "chi phí tuần tự hóa (sequencing overhead)", ""),
            ("time borrowing", "mượn thời gian (time borrowing)", ""),
            ("interconnect", "đường kết nối (interconnect)", ""),
            ("parasitics", "thành phần ký sinh (parasitics)", ""),
            ("parasitic capacitance", "điện dung ký sinh (parasitic capacitance)", ""),
            ("pass transistor", "transistor truyền dẫn (pass transistor)", ""),
            ("transmission gate", "cổng truyền dẫn (transmission gate)", ""),
            ("dynamic logic", "logic động (dynamic logic)", ""),
            ("static CMOS", "CMOS tĩnh (static CMOS)", ""),
            ("domino logic", "logic domino (domino logic)", ""),
            ("skew-tolerant domino", "domino chịu lệch xung nhịp (skew-tolerant domino)", ""),
            ("metastable", "bán ổn định (metastable)", ""),
            ("metastability", "trạng thái bán ổn định (metastability)", ""),
            ("synchronizer", "bộ đồng bộ (synchronizer)", ""),
            ("logical effort", "nỗ lực logic (logical effort)", ""),
            ("electrical effort", "nỗ lực điện (electrical effort)", ""),
            ("branching effort", "nỗ lực phân nhánh (branching effort)", ""),
            ("subthreshold leakage", "dòng rò dưới ngưỡng (subthreshold leakage)", ""),
            ("noise margin", "biên độ nhiễu (noise margin)", ""),
            ("keeper", "mạch giữ mức (keeper)", ""),
            ("charge sharing", "chia sẻ điện tích (charge sharing)", ""),
            ("crosstalk", "nhiễu xuyên âm (crosstalk)", ""),
            ("electromigration", "di chuyển điện tử (electromigration)", ""),
            ("fan-in", "hệ số tải vào (fan-in)", ""),
            ("fan-out", "hệ số tải ra (fan-out)", ""),
            ("critical path", "đường tới hạn (critical path)", ""),
            ("pipeline", "đường ống (pipeline)", ""),
            ("resettable", "có thể đặt lại (resettable)", ""),
            ("synchronous reset", "đặt lại đồng bộ (synchronous reset)", ""),
            ("asynchronous reset", "đặt lại bất đồng bộ (asynchronous reset)", ""),
            ("scan chain", "chuỗi quét (scan chain)", ""),
            ("duty cycle", "chu kỳ làm việc (duty cycle)", ""),
            ("two-phase nonoverlapping clocks", "xung nhịp hai pha không chồng lấn", ""),
            ("pitfalls and fallacies", "Cạm bẫy và Sai lầm", ""),
        ],
    ),
    "cs": (
        [
            "Use clear, idiomatic Vietnamese computer science terminology; keep English terms in parentheses on first introduction when helpful.",
            "Preserve code identifiers, CLI flags, API symbols, Big-O notation, and standard acronyms (CPU, GPU, RAM, OS, TCP, HTTP, SQL, API, AST, DAG) verbatim.",
        ],
        [
            ("hash table", "bảng băm (hash table)", ""),
            ("concurrency", "đồng thời (concurrency)", ""),
            ("parallelism", "song song (parallelism)", ""),
            ("deadlock", "bế tắc (deadlock)", ""),
            ("race condition", "điều kiện tranh chấp (race condition)", ""),
            ("cache coherence", "tính nhất quán bộ nhớ đệm (cache coherence)", ""),
            ("virtual memory", "bộ nhớ ảo (virtual memory)", ""),
            ("throughput", "thông lượng (throughput)", ""),
            ("latency", "độ trễ (latency)", ""),
            ("heuristic", "thuật toán kinh nghiệm (heuristic)", ""),
            ("backtracking", "quay lui (backtracking)", ""),
            ("dynamic programming", "quy hoạch động (dynamic programming)", ""),
            ("garbage collection", "thu gom rác (garbage collection)", ""),
            ("mutex", "khóa loại trừ tương hỗ (mutex)", ""),
            ("semaphore", "đèn hiệu (semaphore)", ""),
            ("stack", "ngăn xếp (stack)", ""),
            ("queue", "hàng đợi (queue)", ""),
            ("graph", "đồ thị (graph)", ""),
        ],
    ),
    "general": (
        [
            "Translate accurately into natural, formal technical prose in the target language.",
            "Keep proper nouns, standard acronyms, symbols, formulas, and code identifiers unchanged.",
        ],
        [],
    ),
}


def _parse_entries_from_obj(data: Any) -> Tuple[List[GlossaryEntry], List[str]]:
    """Parse flexible YAML/JSON glossary structures into (entries, rules)."""
    entries: List[GlossaryEntry] = []
    rules: List[str] = []

    if data is None:
        return entries, rules

    if isinstance(data, dict):
        # Structured format: {"rules": [...], "terms": {... or [...]}}
        # Verify value types so flat glossaries defining literal terms like "rules", "terms",
        # or "entries" (e.g. {"rules": "quy tắc", "latch": "mạch chốt"}) are NOT wiped out!
        is_structured = (
            ("terms" in data and isinstance(data["terms"], (dict, list)))
            or ("entries" in data and isinstance(data["entries"], (dict, list)))
            or ("rules" in data and isinstance(data["rules"], list))
        )
        if is_structured:
            raw_rules = data.get("rules") if isinstance(data.get("rules"), list) else []
            rules.extend(str(r).strip() for r in raw_rules if str(r).strip())
            raw_terms = data.get("terms") if "terms" in data else data.get("entries")
            sub_entries, _ = _parse_entries_from_obj(raw_terms)
            entries.extend(sub_entries)
            return entries, rules

        # Flat mapping format: {"source_term": "target_term" or {"target": ..., "note": ...}}
        for k, v in data.items():
            src = str(k).strip()
            if not src:
                continue
            if isinstance(v, str):
                tgt = v.strip()
                if tgt:
                    entries.append(GlossaryEntry(source=src, target=tgt))
            elif isinstance(v, dict):
                tgt = str(v.get("target") or v.get("translation") or "").strip()
                note = str(v.get("note") or v.get("notes") or "").strip()
                if tgt:
                    entries.append(GlossaryEntry(source=src, target=tgt, note=note))
        return entries, rules

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                src = str(item.get("source") or item.get("term") or item.get("en") or "").strip()
                tgt = str(
                    item.get("target") or item.get("translation") or item.get("vi") or ""
                ).strip()
                note = str(item.get("note") or item.get("notes") or "").strip()
                if src and tgt:
                    entries.append(GlossaryEntry(source=src, target=tgt, note=note))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                src = str(item[0]).strip()
                tgt = str(item[1]).strip()
                note = str(item[2]).strip() if len(item) >= 3 else ""
                if src and tgt:
                    entries.append(GlossaryEntry(source=src, target=tgt, note=note))
        return entries, rules

    raise ValueError(f"Unsupported glossary data structure: {type(data).__name__}")


_MD_SEP_ROW_RE = re.compile(r"^\|?(?:\s*:?-{2,}:?\s*\|)+\s*$")
_MD_BULLET_RE = re.compile(
    r"^\s*[-*+]\s+(?:\*\*)?((?:[^*\n]|(?<!\s)::(?!\s))+?)(?:\*\*)?\s*(?::\s+|->|=>|—|–)\s*(.+)$"
)
_HEADER_WORDS = frozenset({"source", "term", "english", "en", "thuật ngữ", "từ gốc"})


def _is_vietnamese_target(target_lang: str) -> bool:
    low = (target_lang or "").strip().lower()
    return low in ("vietnamese", "vi", "vi-vn", "tiếng việt", "tieng viet")


def _parse_markdown_glossary(text: str) -> Tuple[List[GlossaryEntry], List[str]]:
    """Parse a Markdown glossary containing GFM tables and/or bullet term pairs."""
    entries: List[GlossaryEntry] = []
    rules: List[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("<!--"):
            continue

        # GFM table row: | source | target | optional note |
        if line.startswith("|") and line.endswith("|") and line.count("|") >= 3:
            if _MD_SEP_ROW_RE.match(line):
                continue
            cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
            if len(cells) >= 2:
                src = cells[0].strip("* ").strip()
                tgt = cells[1].strip()
                note = cells[2].strip() if len(cells) >= 3 else ""
                if not src or not tgt:
                    continue
                if src.lower() in _HEADER_WORDS:
                    continue
                entries.append(GlossaryEntry(source=src, target=tgt, note=note))
            continue

        # Bullet format: - **latch**: mạch chốt (latch)
        m = _MD_BULLET_RE.match(line)
        if m:
            src = m.group(1).strip().strip("`")
            tgt = m.group(2).strip()
            if src and tgt:
                entries.append(GlossaryEntry(source=src, target=tgt))

    return entries, rules


@dataclass
class Glossary:
    """Collection of terminology entries and domain translation rules."""

    entries: List[GlossaryEntry] = field(default_factory=list)
    domain: str = "general"
    rules: List[str] = field(default_factory=list)
    target_lang_hint: Optional[str] = None

    @classmethod
    def builtin(cls, domain: str = "general") -> "Glossary":
        """Load one of the built-in domain glossaries (`vlsi`, `cs`, `general`)."""
        key = (domain or "general").strip().lower()
        if key not in _BUILTIN_GLOSSARIES:
            available = ", ".join(BUILTIN_DOMAINS)
            raise ValueError(f"Unknown built-in glossary domain {domain!r}. Expected: {available}")
        rules, raw_entries = _BUILTIN_GLOSSARIES[key]
        return cls(
            entries=[GlossaryEntry(source=s, target=t, note=n) for s, t, n in raw_entries],
            domain=key,
            rules=list(rules),
            target_lang_hint="Vietnamese" if key in ("vlsi", "cs") else None,
        )

    @classmethod
    def from_file(cls, path: Union[Path, str], *, domain: str = "custom") -> "Glossary":
        """Load glossary entries from a `.yaml`/`.yml`, `.json`, or `.md` file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Glossary file not found: {p}")
        text = p.read_text(encoding="utf-8", errors="replace")
        suffix = p.suffix.lower()

        if suffix == ".json":
            data = json.loads(text)
            entries, rules = _parse_entries_from_obj(data)
        elif suffix in (".yaml", ".yml"):
            if yaml is None:
                raise ImportError(
                    "PyYAML is required to load YAML glossaries. Install with: pip install PyYAML"
                )
            data = yaml.safe_load(text)
            entries, rules = _parse_entries_from_obj(data)
        elif suffix in (".md", ".markdown"):
            entries, rules = _parse_markdown_glossary(text)
        else:
            # Attempt JSON -> YAML -> Markdown fallback for extensionless files.
            try:
                data = json.loads(text)
                entries, rules = _parse_entries_from_obj(data)
            except ValueError:
                if yaml is not None:
                    data = yaml.safe_load(text)
                    if isinstance(data, (dict, list)):
                        entries, rules = _parse_entries_from_obj(data)
                    else:
                        entries, rules = _parse_markdown_glossary(text)
                else:
                    entries, rules = _parse_markdown_glossary(text)

        return cls(entries=entries, domain=domain, rules=rules)

    @classmethod
    def load(
        cls,
        path: Optional[Union[Path, str]] = None,
        *,
        domain: Optional[str] = None,
    ) -> "Glossary":
        """Load built-in domain glossary and optionally merge overrides from `path`."""
        base: Optional[Glossary] = None
        if domain:
            base = cls.builtin(domain)
        elif path is None:
            base = cls.builtin("general")

        if path is not None:
            custom = cls.from_file(path, domain=domain or "custom")
            if base is not None:
                return base.merge(custom)
            return custom

        assert base is not None
        return base

    def merge(self, other: "Glossary") -> "Glossary":
        """Merge another glossary on top of this one (`other` overrides matching sources)."""
        by_key: Dict[str, GlossaryEntry] = {}
        for entry in self.entries:
            by_key[entry.normalized_key()] = entry
        for entry in other.entries:
            by_key[entry.normalized_key()] = entry

        merged_rules = list(self.rules)
        for r in other.rules:
            if r not in merged_rules:
                merged_rules.append(r)

        domain_label = self.domain if other.domain == "custom" else other.domain
        hint = other.target_lang_hint if other.target_lang_hint is not None else (
            None if other.entries else self.target_lang_hint
        )
        return Glossary(
            entries=list(by_key.values()),
            domain=domain_label,
            rules=merged_rules,
            target_lang_hint=hint,
        )

    def sorted_entries(self) -> List[GlossaryEntry]:
        """Return entries deterministically sorted by normalized source term."""
        dedup: Dict[str, GlossaryEntry] = {}
        for e in self.entries:
            dedup[e.normalized_key()] = e
        return sorted(dedup.values(), key=lambda e: e.normalized_key())

    def fingerprint(self) -> str:
        """Return a stable 12-char SHA-1 fingerprint independent of input ordering."""
        canonical = {
            "domain": self.domain.strip().lower(),
            "rules": sorted({r.strip() for r in self.rules if r.strip()}),
            "entries": [
                [e.normalized_key(), e.target.strip(), e.note.strip()]
                for e in self.sorted_entries()
            ],
        }
        payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()[:12]

    def prompt_block(self, target_lang: str = "Vietnamese") -> str:
        """Render a deterministic, prompt-cache-friendly terminology block."""
        # Do NOT inject built-in Vietnamese terms/rules when translating into a non-Vietnamese language.
        if self.target_lang_hint == "Vietnamese" and not _is_vietnamese_target(target_lang):
            return (
                f"DOMAIN TERMINOLOGY & GLOSSARY ({self.domain} -> {target_lang}):\n"
                f"- Use standard {target_lang} {self.domain.upper()} engineering terminology consistently across all chunks.\n"
                "- Keep hardware/code identifiers, symbols, formulas, and standard acronyms unchanged."
            )

        sorted_items = self.sorted_entries()
        clean_rules = [r.strip() for r in self.rules if r.strip()]
        if not sorted_items and not clean_rules:
            return ""

        lines: List[str] = [f"DOMAIN TERMINOLOGY & GLOSSARY ({self.domain} -> {target_lang}):"]
        for rule in clean_rules:
            lines.append(f"- {rule}")
        if sorted_items:
            lines.append("Apply these exact translations consistently across all chunks:")
            for entry in sorted_items:
                if entry.note:
                    lines.append(f"  - {entry.source} -> {entry.target} ({entry.note})")
                else:
                    lines.append(f"  - {entry.source} -> {entry.target}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterable[GlossaryEntry]:
        return iter(self.entries)
