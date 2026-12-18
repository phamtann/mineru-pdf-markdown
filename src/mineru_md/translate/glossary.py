"""Domain glossaries and custom glossary loading for consistent parallel translation.

Supports loading glossaries from YAML, JSON, and Markdown tables, plus built-in
technical glossaries (`digital`, `vlsi`, `cs`, `general`), first-class DO-NOT-TRANSLATE
loanword lists (`keep_terms`) and forbidden calque guardrails (`banned_calques`),
deterministic `prompt_block()` generation for prompt-cache hits, and stable
`fingerprint()` hashing for checkpoint invalidation.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from mineru_md.llm.checkpoint import is_vietnamese_lang
from mineru_md.logging_utils import log_warn

try:
    import yaml
except ImportError:  # pragma: no cover - optional fallback when PyYAML absent
    yaml = None  # type: ignore[assignment]

BUILTIN_DOMAINS: Tuple[str, ...] = ("digital", "vlsi", "cs", "general")


@dataclass(frozen=True)
class GlossaryEntry:
    """Single source -> target terminology mapping."""

    source: str
    target: str
    note: str = ""

    def normalized_key(self) -> str:
        return re.sub(r"\s+", " ", self.source.strip().lower())


@dataclass(frozen=True)
class _BuiltinGlossarySpec:
    rules: List[str]
    entries: List[Tuple[str, str, str]]
    keep_terms: List[str] = field(default_factory=list)
    banned_calques: List[Tuple[str, str]] = field(default_factory=list)
    target_lang_hint: Optional[str] = "Vietnamese"


_BUILTIN_GLOSSARIES: Dict[str, _BuiltinGlossarySpec] = {
    "digital": _BuiltinGlossarySpec(
        rules=[
            "Use natural, idiomatic Vietnamese digital-design, HDL, computer-architecture, and embedded-systems terminology.",
            "Keep Tier A international technical loanwords (listed under KEEP IN ENGLISH) verbatim in English inside Vietnamese prose — NEVER translate them into awkward Vietnamese calques or add repetitive 'VN (EN)' bloat.",
            "For Tier B pinned Vietnamese terms below, keep the parenthetical English term on first occurrence in a section only, then use ONLY the single pinned Vietnamese term consistently across all chunks (never mix synonyms such as 'bảng chân lý' vs 'bảng chân trị' or 'cạnh lên' vs 'sườn lên').",
            "Preserve hardware identifiers, signal names, register names, RISC-V/assembly mnemonics, SystemVerilog/VHDL/C keywords, memory section names (.text, .data, .bss), and timing/math variables ($t_{setup}$, $t_{hold}$, $t_{pd}$, $t_{cd}$, $t_{pcq}$, $t_{ccq}$, $T_c$, $V_{DD}$) unchanged.",
        ],
        keep_terms=[
            # Digital Logic & Boolean Algebra
            "minterm",
            "maxterm",
            "implicant",
            "prime implicant",
            "don't care",
            "K-map",
            "SOP",
            "POS",
            "glitch",
            "bubble pushing",
            "one-hot",
            "Gray code",
            "tristate",
            "bus",
            "MSB",
            "LSB",
            # Sequential Logic & Timing
            "flip-flop",
            "latch",
            "metastability",
            "setup time",
            "hold time",
            "propagation delay",
            "contamination delay",
            "clock skew",
            "clock jitter",
            "FSM",
            # Digital Building Blocks & HDL
            "mux",
            "demux",
            "ALU",
            "RTL",
            "HDL",
            "LUT",
            "FPGA",
            "ASIC",
            "PLA",
            "testbench",
            "netlist",
            "blocking",
            "nonblocking",
            "sensitivity list",
            "wordline",
            "bitline",
            "breadboard",
            # Computer Architecture & Microarchitecture (RISC-V)
            "pipeline",
            "hazard",
            "stall",
            "flush",
            "forwarding",
            "datapath",
            "register file",
            "opcode",
            "immediate",
            "little-endian",
            "big-endian",
            # Memory Systems, Embedded I/O & C Programming
            "cache",
            "cache hit",
            "cache miss",
            "hit",
            "miss",
            "miss rate",
            "miss penalty",
            "dirty bit",
            "write-through",
            "write-back",
            "TLB",
            "page table",
            "page fault",
            "ROM",
            "RAM",
            "SRAM",
            "DRAM",
            "DMA",
            "MMIO",
            "stack",
            "heap",
            ".text",
            ".data",
        ],
        entries=[
            ("truth table", "bảng chân trị", "pin consistently; never mix with 'bảng chân lý'"),
            ("rising edge", "cạnh lên", "pin consistently; never mix with 'sườn lên'"),
            ("falling edge", "cạnh xuống", "pin consistently; never mix with 'sườn xuống'"),
            ("asserted", "tích cực (asserted)", "active/driven true; NEVER 'khẳng định'"),
            ("deasserted", "không tích cực (deasserted)", "inactive/driven false; NEVER 'hủy khẳng định'"),
            ("active-high", "tích cực mức cao", ""),
            ("active-low", "tích cực mức thấp", ""),
            ("ripple-carry adder", "bộ cộng ripple-carry", "never 'bộ cộng nhớ gợn sóng'"),
            ("carry-lookahead adder", "bộ cộng carry-lookahead", "never 'cộng nhìn trước'"),
            ("critical path", "đường tới hạn (critical path)", "parenthetical English on first mention only"),
            ("sign extension", "mở rộng dấu (sign extension)", "parenthetical English on first mention only"),
            ("branch prediction", "dự đoán rẽ nhánh (branch prediction)", "parenthetical English on first mention only"),
            ("virtual memory", "bộ nhớ ảo (virtual memory)", "parenthetical English on first mention only"),
            ("synthesis", "tổng hợp phần cứng (synthesis)", "in HDL/RTL context; avoid bare 'tổng hợp'"),
            ("decoder", "bộ giải mã (decoder)", "parenthetical English on first mention only"),
            ("encoder", "bộ mã hóa (encoder)", "parenthetical English on first mention only"),
            ("combinational logic", "logic tổ hợp", ""),
            ("sequential logic", "logic tuần tự", ""),
            ("clock", "xung nhịp", "digital clock signal; never 'đồng hồ'"),
            ("clock cycle", "chu kỳ xung nhịp", ""),
            ("two's complement", "số bù hai", ""),
            ("pitfalls and fallacies", "Cạm bẫy và Sai lầm", ""),
        ],
        banned_calques=[
            ("asserted", "khẳng định -> dùng 'tích cực'/'được kích hoạt'"),
            ("deasserted", "hủy khẳng định -> dùng 'không tích cực'"),
            ("minterm", "tiểu hạng / hạng tối thiểu -> giữ nguyên 'minterm'"),
            ("maxterm", "đại hạng -> giữ nguyên 'maxterm'"),
            ("implicant", "hạng ngụ ý / số hạng ngụ ý -> giữ nguyên 'implicant'"),
            ("don't care", "không quan tâm -> giữ nguyên 'don't care'"),
            ("bubble pushing", "đẩy bong bóng -> giữ nguyên 'bubble pushing'"),
            ("one-hot", "một nóng / một-nóng -> giữ nguyên 'one-hot'"),
            ("testbench", "bàn kiểm thử / bàn thử nghiệm -> giữ nguyên 'testbench'"),
            ("sensitivity list", "danh sách nhạy cảm -> giữ nguyên 'sensitivity list'"),
            ("ripple-carry adder", "bộ cộng nhớ gợn sóng -> dùng 'bộ cộng ripple-carry'"),
            ("little-endian / big-endian", "đầu nhỏ / đầu lớn -> giữ nguyên 'little-endian' / 'big-endian'"),
            (".text / text segment", "phân đoạn văn bản -> dùng 'phân đoạn .text' hoặc 'phân đoạn mã'"),
            ("register file", "tệp thanh ghi -> giữ nguyên 'register file' hoặc 'tập thanh ghi'"),
            ("pipeline / pipelining", "đường ống / đường ống hóa -> giữ nguyên 'pipeline'"),
            ("hazard", "hiểm họa / rủi ro -> giữ nguyên 'hazard'"),
            ("dirty bit", "bit bẩn -> giữ nguyên 'dirty bit'"),
            ("miss penalty", "phạt trượt -> giữ nguyên 'miss penalty'"),
            ("breadboard", "bảng cắm -> giữ nguyên 'breadboard'"),
            ("hold time", "thời gian giữ -> giữ nguyên 'hold time'"),
            ("duty cycle", "chu kỳ nhiệm vụ -> dùng 'chu kỳ làm việc (duty cycle)' hoặc giữ nguyên 'duty cycle'"),
        ],
        target_lang_hint="Vietnamese",
    ),
    "vlsi": _BuiltinGlossarySpec(
        rules=[
            "Use standard Vietnamese CMOS/VLSI engineering terminology; keep Tier A international loanwords (listed under KEEP IN ENGLISH) verbatim in English without awkward calques.",
            "For Tier B Vietnamese terms below, keep the English term in parentheses on first occurrence in a section only (e.g., 'thời gian thiết lập (setup time)'), then use the Vietnamese term cleanly without repetitive 'VN (EN)' bloat.",
            "Keep hardware identifiers, signal names, SPICE directives, Verilog/SystemVerilog keywords, and standard acronyms (CMOS, NMOS, PMOS, MOSFET, VLSI, ASIC, FPGA, SRAM, DRAM, PLL, DLL, MTBF, SPICE, FinFET, SOI) unchanged.",
            "Preserve mathematical timing variables ($t_{setup}$, $t_{hold}$, $t_{pcq}$, $t_{ccq}$, $t_{pdq}$, $t_{cdq}$, $T_c$, $V_{DD}$, $V_{th}$) exactly without translating subscripts.",
        ],
        keep_terms=[
            "latch",
            "pulsed latch",
            "flip-flop",
            "pipeline",
            "contamination delay",
            "logical effort",
            "electrical effort",
            "branching effort",
            "netlist",
            "testbench",
            "RTL",
            "HDL",
        ],
        entries=[
            ("D flip-flop", "flip-flop D", ""),
            ("setup time", "thời gian thiết lập (setup time)", ""),
            ("hold time", "thời gian giữ (hold time)", ""),
            ("clock skew", "độ lệch xung nhịp (clock skew)", ""),
            ("clock jitter", "nhiễu pha xung nhịp (clock jitter)", ""),
            ("clock gating", "cổng hóa xung nhịp (clock gating)", ""),
            ("clock distribution", "phân phối xung nhịp (clock distribution)", ""),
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
            ("subthreshold leakage", "dòng rò dưới ngưỡng (subthreshold leakage)", ""),
            ("noise margin", "biên độ nhiễu (noise margin)", ""),
            ("keeper", "mạch giữ mức (keeper)", ""),
            ("charge sharing", "chia sẻ điện tích (charge sharing)", ""),
            ("crosstalk", "nhiễu xuyên âm (crosstalk)", ""),
            ("electromigration", "di chuyển điện tử (electromigration)", ""),
            ("fan-in", "hệ số tải vào (fan-in)", ""),
            ("fan-out", "hệ số tải ra (fan-out)", ""),
            ("critical path", "đường tới hạn (critical path)", ""),
            ("resettable", "có thể đặt lại (resettable)", ""),
            ("synchronous reset", "đặt lại đồng bộ (synchronous reset)", ""),
            ("asynchronous reset", "đặt lại bất đồng bộ (asynchronous reset)", ""),
            ("scan chain", "chuỗi quét (scan chain)", ""),
            ("duty cycle", "chu kỳ làm việc (duty cycle)", ""),
            ("two-phase nonoverlapping clocks", "xung nhịp hai pha không chồng lấn", ""),
            ("pitfalls and fallacies", "Cạm bẫy và Sai lầm", ""),
        ],
        banned_calques=[
            ("pipeline", "đường ống / đường ống hóa -> giữ nguyên 'pipeline'"),
            ("latch", "mạch chốt -> giữ nguyên 'latch'"),
            ("contamination delay", "trễ nhiễm -> giữ nguyên 'contamination delay'"),
            ("logical/electrical/branching effort", "nỗ lực logic/điện/phân nhánh -> giữ nguyên tiếng Anh"),
            ("asserted", "khẳng định -> dùng 'tích cực'/'được kích hoạt'"),
        ],
        target_lang_hint="Vietnamese",
    ),
    "cs": _BuiltinGlossarySpec(
        rules=[
            "Use clear, idiomatic Vietnamese computer science terminology; keep Tier A international loanwords (listed under KEEP IN ENGLISH) verbatim in English without awkward calques.",
            "For Tier B Vietnamese terms below, keep the English term in parentheses on first occurrence in a section only when helpful, then use the Vietnamese term cleanly.",
            "Preserve code identifiers, CLI flags, API symbols, Big-O notation, and standard acronyms (CPU, GPU, RAM, OS, TCP, HTTP, SQL, API, AST, DAG) verbatim.",
        ],
        keep_terms=[
            "cache",
            "cache coherence",
            "mutex",
            "semaphore",
            "heuristic",
        ],
        entries=[
            ("hash table", "bảng băm (hash table)", ""),
            ("concurrency", "đồng thời (concurrency)", ""),
            ("parallelism", "song song (parallelism)", ""),
            ("deadlock", "bế tắc (deadlock)", ""),
            ("race condition", "điều kiện tranh chấp (race condition)", ""),
            ("virtual memory", "bộ nhớ ảo (virtual memory)", ""),
            ("throughput", "thông lượng (throughput)", ""),
            ("latency", "độ trễ (latency)", ""),
            ("backtracking", "quay lui (backtracking)", ""),
            ("dynamic programming", "quy hoạch động (dynamic programming)", ""),
            ("garbage collection", "thu gom rác (garbage collection)", ""),
            ("stack", "ngăn xếp (stack)", ""),
            ("queue", "hàng đợi (queue)", ""),
            ("graph", "đồ thị (graph)", ""),
        ],
        banned_calques=[
            ("cache coherence", "tính nhất quán bộ nhớ đệm -> giữ nguyên 'cache coherence' hoặc 'nhất quán cache'"),
            ("mutex", "khóa loại trừ tương hỗ -> giữ nguyên 'mutex'"),
            ("semaphore", "đèn hiệu -> giữ nguyên 'semaphore'"),
            ("heuristic", "thuật toán kinh nghiệm -> giữ nguyên 'heuristic'"),
        ],
        target_lang_hint="Vietnamese",
    ),
    "general": _BuiltinGlossarySpec(
        rules=[
            "Translate accurately into natural, formal technical prose in the target language.",
            "Keep proper nouns, standard acronyms, international technical loanwords, symbols, formulas, and code identifiers unchanged.",
        ],
        entries=[],
        keep_terms=[],
        banned_calques=[],
        target_lang_hint=None,
    ),
}


def _normalize_term_key(term: str) -> str:
    return re.sub(r"\s+", " ", term.strip().lower())


def _parse_banned_calques(raw: Any) -> List[Tuple[str, str]]:
    calques: List[Tuple[str, str]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            src = str(k).strip()
            desc = str(v).strip()
            if src and desc:
                calques.append((src, desc))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                src = str(item.get("source") or item.get("term") or item.get("en") or "").strip()
                desc = str(
                    item.get("banned") or item.get("calque") or item.get("avoid") or item.get("note") or ""
                ).strip()
                if src and desc:
                    calques.append((src, desc))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                src = str(item[0]).strip()
                desc = str(item[1]).strip()
                if src and desc:
                    calques.append((src, desc))
    return calques


def _parse_entries_from_obj(
    data: Any,
) -> Tuple[List[GlossaryEntry], List[str], List[str], List[Tuple[str, str]]]:
    """Parse flexible YAML/JSON glossary structures into (entries, rules, keep_terms, banned_calques)."""
    entries: List[GlossaryEntry] = []
    rules: List[str] = []
    keep_terms: List[str] = []
    banned_calques: List[Tuple[str, str]] = []

    if data is None:
        return entries, rules, keep_terms, banned_calques

    if isinstance(data, dict):
        # Structured keys ("rules": list, "keep_terms": list, "banned_calques": list|dict,
        # "terms"/"entries": dict|list) may coexist with top-level flat term mappings
        # (e.g. {"rules": [...], "latch": "latch"}).
        # Track only the keys actually consumed as structured containers so flat entries
        # are NEVER silently dropped (including literal terms like {"rules": "quy tắc"}).
        consumed_keys = set()
        if "rules" in data and isinstance(data["rules"], list):
            consumed_keys.add("rules")
            rules.extend(str(r).strip() for r in data["rules"] if str(r).strip())
        if "keep_terms" in data and isinstance(data["keep_terms"], list):
            consumed_keys.add("keep_terms")
            keep_terms.extend(str(t).strip() for t in data["keep_terms"] if str(t).strip())
        if "banned_calques" in data and isinstance(data["banned_calques"], (list, dict)):
            consumed_keys.add("banned_calques")
            banned_calques.extend(_parse_banned_calques(data["banned_calques"]))
        for container_key in ("terms", "entries"):
            if container_key in data and isinstance(data[container_key], (dict, list)):
                consumed_keys.add(container_key)
                sub_entries, sub_rules, sub_keep, sub_calques = _parse_entries_from_obj(
                    data[container_key]
                )
                entries.extend(sub_entries)
                for r in sub_rules:
                    if r not in rules:
                        rules.append(r)
                keep_terms.extend(sub_keep)
                banned_calques.extend(sub_calques)

        # Parse all remaining flat key-value pairs in the dict.
        for k, v in data.items():
            if k in consumed_keys:
                continue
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
        return entries, rules, keep_terms, banned_calques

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
        return entries, rules, keep_terms, banned_calques

    raise ValueError(f"Unsupported glossary data structure: {type(data).__name__}")


_MD_SEP_ROW_RE = re.compile(r"^\|?(?:\s*:?-{2,}:?\s*\|)+\s*$")
# Supports `- **term:** target`, `- **term**: target`, `- `term`: target`, and `- term -> target`.
_MD_BULLET_BOLD_COLON_RE = re.compile(r"^\s*[-*+]\s+\*\*([^*\n]+?):\*\*\s+(.+)$")
_MD_BULLET_RE = re.compile(
    r"^\s*[-*+]\s+(?:(?P<bold>\*\*[^*\n]+?\*\*)|(?P<code>`[^`\n]+?`)|(?P<plain>(?:[^*\n:]|(?<!\s)::(?!\s))+?))"
    r"\s*(?P<sep>:\s+|->|=>|—|–)\s*(?P<tgt>.+)$"
)
_HEADER_WORDS = frozenset(
    {
        "source",
        "source term",
        "term",
        "english",
        "english term",
        "en",
        "original",
        "thuật ngữ",
        "từ gốc",
    }
)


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

        # Bullet format with colon inside bold: - **latch:** mạch chốt (latch)
        mb = _MD_BULLET_BOLD_COLON_RE.match(line)
        if mb:
            src = mb.group(1).strip().strip("`")
            tgt = mb.group(2).strip()
            if src and tgt:
                entries.append(GlossaryEntry(source=src, target=tgt))
            continue

        # Bullet format: - **latch**: mạch chốt (latch) / - latch -> mạch chốt
        m = _MD_BULLET_RE.match(line)
        if m:
            if m.group("bold") is not None:
                src = m.group("bold")[2:-2].strip().strip("`")
                is_plain = False
            elif m.group("code") is not None:
                src = m.group("code")[1:-1].strip()
                is_plain = False
            else:
                src = (m.group("plain") or "").strip().strip("`")
                is_plain = True
            sep = m.group("sep").strip()
            tgt = m.group("tgt").strip()
            # Guard against misparsing prose bullets containing `:` (e.g. "- Note that when ...: ...")
            if is_plain and sep == ":" and (len(src) > 60 or len(src.split()) > 6):
                continue
            if src and tgt:
                entries.append(GlossaryEntry(source=src, target=tgt))

    return entries, rules


@dataclass
class Glossary:
    """Collection of terminology entries, DO-NOT-TRANSLATE loanwords, calque guards, and domain rules."""

    entries: List[GlossaryEntry] = field(default_factory=list)
    domain: str = "general"
    rules: List[str] = field(default_factory=list)
    keep_terms: List[str] = field(default_factory=list)
    banned_calques: List[Tuple[str, str]] = field(default_factory=list)
    target_lang_hint: Optional[str] = None

    @classmethod
    def builtin(cls, domain: str = "general") -> "Glossary":
        """Load one of the built-in domain glossaries (`digital`, `vlsi`, `cs`, `general`)."""
        key = (domain or "general").strip().lower()
        if key not in _BUILTIN_GLOSSARIES:
            available = ", ".join(BUILTIN_DOMAINS)
            raise ValueError(f"Unknown built-in glossary domain {domain!r}. Expected: {available}")
        spec = _BUILTIN_GLOSSARIES[key]
        return cls(
            entries=[GlossaryEntry(source=s, target=t, note=n) for s, t, n in spec.entries],
            domain=key,
            rules=list(spec.rules),
            keep_terms=list(spec.keep_terms),
            banned_calques=list(spec.banned_calques),
            target_lang_hint=spec.target_lang_hint,
        )

    @classmethod
    def from_file(cls, path: Union[Path, str], *, domain: str = "custom") -> "Glossary":
        """Load glossary entries from a `.yaml`/`.yml`, `.json`, or `.md` file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Glossary file not found: {p}")
        text = p.read_text(encoding="utf-8", errors="replace")
        suffix = p.suffix.lower()
        keep_terms: List[str] = []
        banned_calques: List[Tuple[str, str]] = []

        if suffix == ".json":
            data = json.loads(text)
            entries, rules, keep_terms, banned_calques = _parse_entries_from_obj(data)
        elif suffix in (".yaml", ".yml"):
            if yaml is None:
                raise ImportError(
                    "PyYAML is required to load YAML glossaries. Install with: pip install PyYAML"
                )
            data = yaml.safe_load(text)
            entries, rules, keep_terms, banned_calques = _parse_entries_from_obj(data)
        elif suffix in (".md", ".markdown"):
            entries, rules = _parse_markdown_glossary(text)
        else:
            # Attempt JSON -> YAML -> Markdown fallback for extensionless files.
            try:
                data = json.loads(text)
                entries, rules, keep_terms, banned_calques = _parse_entries_from_obj(data)
            except ValueError:
                if yaml is not None:
                    data = yaml.safe_load(text)
                    if isinstance(data, (dict, list)):
                        entries, rules, keep_terms, banned_calques = _parse_entries_from_obj(data)
                    else:
                        entries, rules = _parse_markdown_glossary(text)
                else:
                    entries, rules = _parse_markdown_glossary(text)

        return cls(
            entries=entries,
            domain=domain,
            rules=rules,
            keep_terms=keep_terms,
            banned_calques=banned_calques,
        )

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
        domain_label = self.domain if other.domain == "custom" else other.domain

        # If both glossaries carry conflicting explicit language hints, do not leak
        # base entries/rules/calques from the mismatched language.
        if (
            self.target_lang_hint is not None
            and other.target_lang_hint is not None
            and self.target_lang_hint.strip().lower() != other.target_lang_hint.strip().lower()
        ):
            by_key = {entry.normalized_key(): entry for entry in other.entries}
            return Glossary(
                entries=list(by_key.values()),
                domain=domain_label,
                rules=list(other.rules),
                keep_terms=list(other.keep_terms),
                banned_calques=list(other.banned_calques),
                target_lang_hint=other.target_lang_hint,
            )

        other_entry_keys = {entry.normalized_key() for entry in other.entries}
        other_keep_keys = {_normalize_term_key(t) for t in other.keep_terms if t.strip()}

        by_key: Dict[str, GlossaryEntry] = {}
        for entry in self.entries:
            key = entry.normalized_key()
            # If `other` explicitly moves a base term into `keep_terms`, drop base translation entry.
            if key in other_keep_keys and key not in other_entry_keys:
                continue
            by_key[key] = entry
        for entry in other.entries:
            by_key[entry.normalized_key()] = entry

        merged_rules = list(self.rules)
        for r in other.rules:
            if r not in merged_rules:
                merged_rules.append(r)

        keep_by_key: Dict[str, str] = {}
        for term in self.keep_terms:
            clean = term.strip()
            if not clean:
                continue
            key = _normalize_term_key(clean)
            # If `other` explicitly overrides this term with a translation entry, honor the override.
            if key in other_entry_keys and key not in other_keep_keys:
                continue
            keep_by_key[key] = clean
        for term in other.keep_terms:
            clean = term.strip()
            if clean:
                keep_by_key[_normalize_term_key(clean)] = clean

        calque_by_key: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for src, desc in (*self.banned_calques, *other.banned_calques):
            s_clean = src.strip()
            d_clean = desc.strip()
            if s_clean and d_clean:
                calque_by_key[(_normalize_term_key(s_clean), _normalize_term_key(d_clean))] = (
                    s_clean,
                    d_clean,
                )

        # Preserve self.target_lang_hint when merging a hintless custom glossary so
        # built-in Vietnamese terms never leak into non-Vietnamese translations.
        hint = other.target_lang_hint if other.target_lang_hint is not None else self.target_lang_hint
        return Glossary(
            entries=list(by_key.values()),
            domain=domain_label,
            rules=merged_rules,
            keep_terms=list(keep_by_key.values()),
            banned_calques=list(calque_by_key.values()),
            target_lang_hint=hint,
        )

    def sorted_entries(self) -> List[GlossaryEntry]:
        """Return entries deterministically sorted by normalized source term."""
        dedup: Dict[str, GlossaryEntry] = {}
        for e in self.entries:
            dedup[e.normalized_key()] = e
        return sorted(dedup.values(), key=lambda e: e.normalized_key())

    def sorted_keep_terms(self) -> List[str]:
        """Return deduplicated DO-NOT-TRANSLATE loanwords sorted deterministically."""
        dedup: Dict[str, str] = {}
        for term in self.keep_terms:
            clean = term.strip()
            if clean:
                dedup[_normalize_term_key(clean)] = clean
        return [dedup[k] for k in sorted(dedup)]

    def sorted_banned_calques(self) -> List[Tuple[str, str]]:
        """Return deduplicated forbidden calque rules sorted deterministically."""
        dedup: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for src, desc in self.banned_calques:
            s_clean = src.strip()
            d_clean = desc.strip()
            if s_clean and d_clean:
                dedup[(_normalize_term_key(s_clean), _normalize_term_key(d_clean))] = (
                    s_clean,
                    d_clean,
                )
        return [dedup[k] for k in sorted(dedup)]

    def fingerprint(self) -> str:
        """Return a stable 12-char SHA-1 fingerprint independent of input ordering."""
        canonical = {
            "domain": self.domain.strip().lower(),
            "rules": sorted({r.strip() for r in self.rules if r.strip()}),
            "keep_terms": [t for t in self.sorted_keep_terms()],
            "banned_calques": [[s, d] for s, d in self.sorted_banned_calques()],
            "entries": [
                [e.normalized_key(), e.target.strip(), e.note.strip()]
                for e in self.sorted_entries()
            ],
        }
        payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()[:12]

    def prompt_block(self, target_lang: str = "Vietnamese") -> str:
        """Render a deterministic, prompt-cache-friendly terminology block."""
        is_vi = is_vietnamese_lang(target_lang)
        # Do NOT inject built-in Vietnamese terms/rules/calques when translating into a non-Vietnamese language.
        if self.target_lang_hint == "Vietnamese" and not is_vi:
            return (
                f"DOMAIN TERMINOLOGY & GLOSSARY ({self.domain} -> {target_lang}):\n"
                f"- Use standard {target_lang} {self.domain.upper()} engineering terminology consistently across all chunks.\n"
                "- Keep hardware/code identifiers, symbols, formulas, international technical loanwords, and standard acronyms unchanged."
            )

        sorted_items = self.sorted_entries()
        clean_rules = [r.strip() for r in self.rules if r.strip()]
        keep_list = self.sorted_keep_terms()
        calque_list = self.sorted_banned_calques() if (is_vi or self.target_lang_hint is None) else []
        if not sorted_items and not clean_rules and not keep_list and not calque_list:
            return ""

        lines: List[str] = [f"DOMAIN TERMINOLOGY & GLOSSARY ({self.domain} -> {target_lang}):"]
        for rule in clean_rules:
            lines.append(f"- {rule}")
        if keep_list:
            if is_vi:
                lines.append(
                    "KEEP IN ENGLISH — NEVER TRANSLATE TO VIETNAMESE "
                    "(use cleanly in English prose without repetitive 'VN (EN)' bloat):"
                )
            else:
                lines.append("KEEP IN ENGLISH — DO NOT TRANSLATE:")
            lines.append("  " + ", ".join(keep_list))
        if calque_list:
            lines.append("FORBIDDEN CALQUES:")
            for src, desc in calque_list:
                lines.append(f"  - {src} != {desc}")
        if sorted_items:
            lines.append(
                "Apply these canonical translations consistently across all chunks "
                "(include parenthetical English '(EN)' on first occurrence in a section only, "
                "and never add repetitive 'VN (EN)' bloat for KEEP IN ENGLISH terms):"
            )
            for entry in sorted_items:
                if entry.note:
                    lines.append(f"  - {entry.source} -> {entry.target} ({entry.note})")
                else:
                    lines.append(f"  - {entry.source} -> {entry.target}")
        rendered = "\n".join(lines)
        if len(sorted_items) > 200 or len(rendered) > 16000:
            log_warn(
                f"Glossary ({self.domain}) contains {len(sorted_items)} entries (~{len(rendered)} chars); "
                "large glossaries add system-prompt token overhead to every chunk."
            )
        return rendered

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterable[GlossaryEntry]:
        return iter(self.entries)
