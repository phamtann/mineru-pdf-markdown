#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Backward-compatible root entrypoint for mineru-pdf-markdown.

Ensures the local ``src/`` directory is on ``sys.path`` and delegates execution
to :func:`mineru_md.cli.main`.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    src_dir = Path(__file__).resolve().parent / "src"
    src_str = str(src_dir)
    if src_dir.is_dir() and src_str not in sys.path:
        sys.path.insert(0, src_str)


def main(argv: list[str] | None = None) -> int:
    _ensure_src_on_path()
    from mineru_md.cli import main as cli_main

    result = cli_main(argv) if argv is not None else cli_main()
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
