"""512k-context-safe Antigravity Stage 2 translation bridge.

Splits source Markdown into structure-aware chunks, packs pending chunks into
512k-safe worker slices (``<= max_worker_chars``), validates every translated
chunk against structural/truncation invariants, and merges completed chunks
atomically with seamless ``.pipeline_state.json`` handoff for Stages 3–4.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from mineru_md.llm.checkpoint import is_vietnamese_lang
from mineru_md.llm.registry import (
    DEFAULT_ANTIGRAVITY_CONTEXT_TOKENS,
    DEFAULT_ANTIGRAVITY_MAX_CHUNK_CHARS,
    DEFAULT_ANTIGRAVITY_MAX_WORKER_CHARS,
    ModelRegistry,
    resolve_antigravity_model_alias,
)

from .chunker import split_markdown_chunks, strip_outer_fence
from .engine import _split_leading_frontmatter, validate_chunk_translation
from .glossary import Glossary
from .prompts import PROMPT_VERSION, build_translate_system_prompt

MANIFEST_FILENAME = "manifest.json"
SYSTEM_PROMPT_FILENAME = "system_prompt.md"
PIPELINE_STATE_FILENAME = ".pipeline_state.json"

# Conservative per-worker baseline context overhead (agent system prompt + tool schemas).
_WORKER_OVERHEAD_TOKENS = 12_000


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


@dataclass
class ChunkRecord:
    """Metadata and resume status for a single prepared Stage 2 chunk."""

    index: int
    en_file: str
    vi_file: str
    en_chars: int
    en_sha256: str
    status: str = "pending"  # "pending" | "done"
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorkerSlice:
    """A 512k-context-safe batch of pending chunks assigned to one fresh Antigravity worker."""

    slice_id: int
    chunk_indices: List[int]
    en_files: List[str]
    vi_files: List[str]
    total_en_chars: int
    estimated_context_tokens: int
    context_utilization_pct: float
    exceeds_50pct_budget: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentTranslationPlan:
    """Structured output of :func:`prepare_agent_translation`."""

    input_md: Path
    out_dir: Path
    manifest_path: Path
    system_prompt_path: Path
    model_id: str
    domain: str
    target_lang: str
    prompt_version: str
    glossary_fingerprint: str
    source_sha256: str
    has_frontmatter: bool
    context_window_tokens: int
    max_chunk_chars: int
    max_worker_chars: int
    total_chunks: int
    done_chunks: int
    pending_chunks: int
    chunks: List[ChunkRecord] = field(default_factory=list)
    slices: List[WorkerSlice] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_md": str(self.input_md),
            "out_dir": str(self.out_dir),
            "manifest_path": str(self.manifest_path),
            "system_prompt_path": str(self.system_prompt_path),
            "model_id": self.model_id,
            "domain": self.domain,
            "target_lang": self.target_lang,
            "prompt_version": self.prompt_version,
            "glossary_fingerprint": self.glossary_fingerprint,
            "source_sha256": self.source_sha256,
            "has_frontmatter": self.has_frontmatter,
            "context_window_tokens": self.context_window_tokens,
            "max_chunk_chars": self.max_chunk_chars,
            "max_worker_chars": self.max_worker_chars,
            "total_chunks": self.total_chunks,
            "done_chunks": self.done_chunks,
            "pending_chunks": self.pending_chunks,
            "chunks": [c.to_dict() for c in self.chunks],
            "slices": [s.to_dict() for s in self.slices],
            "warnings": list(self.warnings),
        }


@dataclass
class AgentMergeResult:
    """Structured output of :func:`merge_agent_translation`."""

    output_md: Path
    plan_dir: Path
    source_md: Optional[Path]
    model_id: str
    chunks_merged: int
    output_chars: int
    frontmatter_restored: bool
    state_updated: bool
    state_path: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_md": str(self.output_md),
            "plan_dir": str(self.plan_dir),
            "source_md": str(self.source_md) if self.source_md else None,
            "model_id": self.model_id,
            "chunks_merged": self.chunks_merged,
            "output_chars": self.output_chars,
            "frontmatter_restored": self.frontmatter_restored,
            "state_updated": self.state_updated,
            "state_path": str(self.state_path) if self.state_path else None,
            "warnings": list(self.warnings),
        }


def validate_agent_chunk(
    en_path: Union[Path, str],
    vi_path: Union[Path, str],
    *,
    target_lang: str = "Vietnamese",
) -> Tuple[bool, List[str]]:
    """Validate a single Antigravity-translated chunk against structural & truncation guards.

    Strips accidental outer ````markdown`` fences before running ``validate_chunk_translation``.
    Returns ``(ok, issues)``.
    """
    _ = target_lang  # reserved for future language-specific checks
    en_p = Path(en_path)
    vi_p = Path(vi_path)

    if not en_p.is_file():
        return False, [f"missing_source: Source chunk file not found: {en_p}"]
    if not vi_p.is_file():
        return False, [f"missing_output: Translated chunk file not found: {vi_p}"]

    en_text = en_p.read_text(encoding="utf-8", errors="replace")
    vi_raw = vi_p.read_text(encoding="utf-8", errors="replace")
    cleaned_vi = strip_outer_fence(vi_raw).rstrip()

    raw_issues = validate_chunk_translation(en_text, cleaned_vi, finish_reason="stop")
    issues = [f"{iss.code}: {iss.detail}" for iss in raw_issues]
    return len(issues) == 0, issues


def _estimate_slice_context_tokens(
    total_en_chars: int,
    system_prompt_chars: int,
    *,
    target_lang: str,
) -> int:
    """Conservatively estimate total context tokens used by a fresh worker for one slice.

    Accounts for baseline agent/tool overhead, system prompt, source input tokens,
    output expansion (up to ~4x for Vietnamese), and thinking/reasoning overhead.
    """
    sys_tokens = max(1, int(math.ceil(system_prompt_chars / 3.6)))
    src_tokens = max(1, int(math.ceil(max(0, total_en_chars) / 3.6)))
    multiplier = 6.0 if is_vietnamese_lang(target_lang) else 3.5
    return int(_WORKER_OVERHEAD_TOKENS + sys_tokens + math.ceil(src_tokens * multiplier))


def _pack_worker_slices(
    pending_records: List[ChunkRecord],
    *,
    max_worker_chars: int,
    context_window_tokens: int,
    system_prompt_chars: int,
    target_lang: str,
) -> Tuple[List[WorkerSlice], List[str]]:
    """Pack pending chunks sequentially into 512k-safe worker slices (``<= max_worker_chars``)."""
    slices: List[WorkerSlice] = []
    warnings: List[str] = []
    if not pending_records:
        return slices, warnings

    eff_max_worker = max(1, int(max_worker_chars))
    eff_ctx_window = max(1, int(context_window_tokens))

    groups: List[List[ChunkRecord]] = []
    current: List[ChunkRecord] = []
    current_chars = 0

    for rec in pending_records:
        if current and (current_chars + rec.en_chars > eff_max_worker):
            groups.append(current)
            current = [rec]
            current_chars = rec.en_chars
        else:
            current.append(rec)
            current_chars += rec.en_chars
    if current:
        groups.append(current)

    for slice_id, group in enumerate(groups, start=1):
        total_chars = sum(c.en_chars for c in group)
        est_tokens = _estimate_slice_context_tokens(
            total_chars, system_prompt_chars, target_lang=target_lang
        )
        util_pct = round((est_tokens / float(eff_ctx_window)) * 100.0, 2)
        exceeds_50 = util_pct > 50.0

        if len(group) == 1 and total_chars > eff_max_worker:
            warnings.append(
                f"Chunk {group[0].index:03d} ({total_chars:,} chars) exceeds "
                f"max_worker_chars ({eff_max_worker:,}) and was isolated in slice {slice_id}."
            )
        if exceeds_50:
            warnings.append(
                f"Slice {slice_id} (chunks {[c.index for c in group]}) estimated at "
                f"{est_tokens:,} / {eff_ctx_window:,} tokens ({util_pct:.1f}% > 50% budget). "
                "Consider splitting large atomic blocks or lowering max_chunk_chars."
            )

        slices.append(
            WorkerSlice(
                slice_id=slice_id,
                chunk_indices=[c.index for c in group],
                en_files=[c.en_file for c in group],
                vi_files=[c.vi_file for c in group],
                total_en_chars=total_chars,
                estimated_context_tokens=est_tokens,
                context_utilization_pct=util_pct,
                exceeds_50pct_budget=exceeds_50,
            )
        )

    return slices, warnings


def prepare_agent_translation(
    input_md: Union[Path, str],
    out_dir: Union[Path, str],
    *,
    domain: str = "digital",
    target_lang: str = "Vietnamese",
    glossary_path: Optional[Union[Path, str]] = None,
    max_chunk_chars: int = DEFAULT_ANTIGRAVITY_MAX_CHUNK_CHARS,
    max_worker_chars: int = DEFAULT_ANTIGRAVITY_MAX_WORKER_CHARS,
    model_id: Optional[str] = None,
    context_window_tokens: int = DEFAULT_ANTIGRAVITY_CONTEXT_TOKENS,
    resume: bool = True,
) -> AgentTranslationPlan:
    """Prepare deterministic chunks, system prompt, and 512k-safe worker slices for Antigravity Stage 2.

    Writes:
    - ``<out_dir>/system_prompt.md`` (PROMPT_VERSION v2.1 + domain glossary)
    - ``<out_dir>/chunk_001.en.md`` .. ``chunk_NNN.en.md``
    - ``<out_dir>/manifest.json``
    """
    src_path = Path(input_md).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Input Markdown file not found: {src_path}")

    dest_dir = Path(out_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    eff_model = (
        resolve_antigravity_model_alias(model_id)
        if model_id
        else ModelRegistry.resolve_role("translate").model_id
    )
    eff_max_chunk = max(1, int(max_chunk_chars))
    eff_max_worker = max(1, int(max_worker_chars))
    eff_ctx_tokens = max(1, int(context_window_tokens))

    raw_text = src_path.read_text(encoding="utf-8", errors="replace")
    source_sha256 = _file_sha256(src_path)
    frontmatter, body = _split_leading_frontmatter(raw_text)

    glossary = Glossary.load(glossary_path, domain=domain)
    system_prompt = build_translate_system_prompt(target_lang, glossary)
    system_prompt_path = dest_dir / SYSTEM_PROMPT_FILENAME
    _atomic_write_text(system_prompt_path, system_prompt + "\n")

    raw_chunks = split_markdown_chunks(body, max_chars=eff_max_chunk)

    chunk_records: List[ChunkRecord] = []
    done_count = 0
    pending_records: List[ChunkRecord] = []

    for idx, ch_text in enumerate(raw_chunks, start=1):
        en_name = f"chunk_{idx:03d}.en.md"
        vi_name = f"chunk_{idx:03d}.vi.md"
        en_path = dest_dir / en_name
        vi_path = dest_dir / vi_name
        _atomic_write_text(en_path, ch_text)

        ch_sha = hashlib.sha256(ch_text.encode("utf-8")).hexdigest()
        status = "pending"
        issues: List[str] = []

        if resume and vi_path.is_file():
            ok, val_issues = validate_agent_chunk(en_path, vi_path, target_lang=target_lang)
            if ok:
                status = "done"
                done_count += 1
            else:
                issues = val_issues

        rec = ChunkRecord(
            index=idx,
            en_file=en_name,
            vi_file=vi_name,
            en_chars=len(ch_text),
            en_sha256=ch_sha,
            status=status,
            issues=issues,
        )
        chunk_records.append(rec)
        if status != "done":
            pending_records.append(rec)

    slices, warnings = _pack_worker_slices(
        pending_records,
        max_worker_chars=eff_max_worker,
        context_window_tokens=eff_ctx_tokens,
        system_prompt_chars=len(system_prompt),
        target_lang=target_lang,
    )

    manifest_path = dest_dir / MANIFEST_FILENAME
    plan = AgentTranslationPlan(
        input_md=src_path,
        out_dir=dest_dir,
        manifest_path=manifest_path,
        system_prompt_path=system_prompt_path,
        model_id=eff_model,
        domain=domain,
        target_lang=target_lang,
        prompt_version=PROMPT_VERSION,
        glossary_fingerprint=glossary.fingerprint(),
        source_sha256=source_sha256,
        has_frontmatter=bool(frontmatter),
        context_window_tokens=eff_ctx_tokens,
        max_chunk_chars=eff_max_chunk,
        max_worker_chars=eff_max_worker,
        total_chunks=len(chunk_records),
        done_chunks=done_count,
        pending_chunks=len(pending_records),
        chunks=chunk_records,
        slices=slices,
        warnings=warnings,
    )

    manifest_payload = plan.to_dict()
    manifest_payload["frontmatter"] = frontmatter
    manifest_payload["created_at"] = _utc_now()
    _atomic_write_text(
        manifest_path,
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
    )

    return plan


def _update_sibling_pipeline_state(
    output_md: Path,
    *,
    source_md: Optional[Path],
    source_sha256: str,
    model_id: str,
) -> Path:
    """Record Antigravity Stage 2 completion in sibling ``.pipeline_state.json`` atomically."""
    state_path = output_md.parent / PIPELINE_STATE_FILENAME
    state: Dict[str, Any] = {"stages": {}, "artifacts": {}}
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state = loaded
                state.setdefault("stages", {})
                state.setdefault("artifacts", {})
        except (OSError, json.JSONDecodeError):
            state = {"stages": {}, "artifacts": {}}

    now = _utc_now()
    resolved_out = output_md.resolve()
    out_sha256 = _file_sha256(resolved_out)
    source_str = str(source_md) if source_md is not None else None

    state["stages"]["translate"] = {
        "status": "done",
        "provider": "antigravity",
        "model": model_id,
        "cost_usd": 0.0,
        "input_path": source_str,
        "input_sha256": source_sha256 or None,
        "source_sha256": source_sha256 or None,
        "output_path": str(resolved_out),
        "output_sha256": out_sha256,
        "options_key": "",
        "updated_at": now,
    }

    artifacts = state["artifacts"]
    if source_str and source_md is not None and source_md.is_file():
        artifacts.setdefault("raw_md", source_str)
        artifacts.setdefault("source_md", source_str)
    artifacts["translated_md"] = str(resolved_out)
    artifacts["active_md"] = str(resolved_out)
    state["updated_at"] = now

    _atomic_write_text(state_path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    return state_path


def merge_agent_translation(
    plan_dir: Union[Path, str],
    output_md: Union[Path, str],
    *,
    strict: bool = True,
    update_state: bool = True,
) -> AgentMergeResult:
    """Validate and merge all translated ``chunk_NNN.vi.md`` files into ``output_md`` atomically."""
    pdir = Path(plan_dir).expanduser().resolve()
    manifest_path = pdir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Translation plan manifest not found: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict) or not isinstance(manifest.get("chunks"), list):
        raise ValueError(f"Malformed translation manifest: {manifest_path}")

    chunks_meta = sorted(manifest["chunks"], key=lambda c: int(c.get("index", 0)))
    target_lang = str(manifest.get("target_lang") or "Vietnamese")
    model_id = str(manifest.get("model_id") or ModelRegistry.resolve_role("translate").model_id)
    frontmatter = str(manifest.get("frontmatter") or "")
    source_sha256 = str(manifest.get("source_sha256") or "")
    raw_input_md = manifest.get("input_md")
    source_md = Path(raw_input_md) if raw_input_md else None

    merged_parts: List[str] = []
    errors: List[str] = []
    warnings: List[str] = []

    for rec in chunks_meta:
        idx = int(rec.get("index", 0))
        en_file = str(rec.get("en_file") or f"chunk_{idx:03d}.en.md")
        vi_file = str(rec.get("vi_file") or f"chunk_{idx:03d}.vi.md")
        en_path = pdir / en_file
        vi_path = pdir / vi_file

        if not vi_path.is_file():
            errors.append(f"chunk {idx:03d}: missing translated file {vi_file}")
            continue

        ok, issues = validate_agent_chunk(en_path, vi_path, target_lang=target_lang)
        if not ok:
            detail = "; ".join(issues)
            if strict:
                errors.append(f"chunk {idx:03d} ({vi_file}): {detail}")
                continue
            warnings.append(f"chunk {idx:03d} ({vi_file}): {detail}")

        vi_raw = vi_path.read_text(encoding="utf-8", errors="replace")
        cleaned = strip_outer_fence(vi_raw).rstrip()
        merged_parts.append(cleaned)

    if errors:
        raise ValueError(
            f"Cannot merge translation from {pdir} ({len(errors)} failed chunk(s)):\n- "
            + "\n- ".join(errors)
        )

    body_text = "\n\n".join(merged_parts)
    if body_text and not body_text.endswith("\n"):
        body_text += "\n"
    final_text = f"{frontmatter}{body_text}"

    out_path = Path(output_md).expanduser().resolve()
    _atomic_write_text(out_path, final_text)

    state_path: Optional[Path] = None
    if update_state:
        state_path = _update_sibling_pipeline_state(
            out_path,
            source_md=source_md,
            source_sha256=source_sha256,
            model_id=model_id,
        )

    return AgentMergeResult(
        output_md=out_path,
        plan_dir=pdir,
        source_md=source_md,
        model_id=model_id,
        chunks_merged=len(merged_parts),
        output_chars=len(final_text),
        frontmatter_restored=bool(frontmatter),
        state_updated=update_state,
        state_path=state_path,
        warnings=warnings,
    )


__all__ = [
    "MANIFEST_FILENAME",
    "SYSTEM_PROMPT_FILENAME",
    "ChunkRecord",
    "WorkerSlice",
    "AgentTranslationPlan",
    "AgentMergeResult",
    "prepare_agent_translation",
    "validate_agent_chunk",
    "merge_agent_translation",
]
