"""Allow invoking the package via ``python -m mineru_md``."""

from __future__ import annotations

from mineru_md.cli import main

if __name__ == "__main__":
    result = main()
    raise SystemExit(0 if result is None else int(result))
