"""Console, UTF-8/NFC normalization, Rich progress, and JSON report helpers."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import unicodedata
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Union

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

_CONSOLE: Optional[Console] = None
_QUIET: bool = False


def setup_console(no_color: bool = False, quiet: bool = False) -> Console:
    """Configure UTF-8 stdio on Windows (fixing CP437 mojibake) and return a Rich Console."""
    global _CONSOLE, _QUIET
    _QUIET = quiet

    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                encoding = (getattr(stream, "encoding", None) or "").lower()
                if os.name == "nt" or encoding not in ("utf-8", "utf8"):
                    reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError, AttributeError):
                # Redirected or synthetic test stream that cannot be reconfigured.
                pass

    console = Console(
        no_color=no_color,
        quiet=quiet,
        highlight=False,
        soft_wrap=True,
    )
    _CONSOLE = console
    return console


def get_console() -> Console:
    """Return the active Rich Console, initializing defaults if needed."""
    global _CONSOLE
    if _CONSOLE is None:
        return setup_console()
    return _CONSOLE


def nfc_str(text: str) -> str:
    """Normalize a Unicode string to NFC (canonical Vietnamese precomposed form)."""
    return unicodedata.normalize("NFC", text)


def nfc_path(path: Union[str, Path]) -> Path:
    """Normalize every component of a filesystem path to Unicode NFC."""
    p = Path(path)
    parts = p.parts
    if not parts:
        return p
    # Preserve drive/root anchor verbatim; NFC-normalize subsequent components.
    if p.anchor:
        rest = [unicodedata.normalize("NFC", part) for part in parts[1:]]
        return Path(p.anchor, *rest)
    return Path(*(unicodedata.normalize("NFC", part) for part in parts))


def make_progress(
    description: str = "",
    disable: bool = False,
    console: Optional[Console] = None,
) -> Progress:
    """Create a Rich Progress bar configured for clean Windows/UTF-8 rendering."""
    active_console = console or get_console()
    columns = [
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
    ]
    return Progress(
        *columns,
        console=active_console,
        disable=disable or _QUIET,
        transient=False,
    )


def log_info(msg: str) -> None:
    if not _QUIET:
        get_console().print(msg, markup=False)


def log_success(msg: str) -> None:
    if not _QUIET:
        get_console().print(f"[green]{escape_markup(str(msg))}[/green]")


def log_warn(msg: str) -> None:
    get_console().print(f"[yellow][WARN][/yellow] {escape_markup(str(msg))}")


def log_error(msg: str) -> None:
    get_console().print(f"[red][ERROR][/red] {escape_markup(str(msg))}")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json_report(report_path: Union[str, Path], data: Any) -> Path:
    """Write a structured UTF-8 JSON report to disk (creating parent directories)."""
    dest = nfc_path(report_path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, default=_json_default)
    dest.write_text(payload + "\n", encoding="utf-8")
    return dest


__all__ = [
    "setup_console",
    "get_console",
    "nfc_str",
    "nfc_path",
    "make_progress",
    "log_info",
    "log_success",
    "log_warn",
    "log_error",
    "write_json_report",
]
