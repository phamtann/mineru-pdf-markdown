"""Offline JavaScript runtime discovery and batched KaTeX -> MathML renderer.

Never creates ``node_modules`` inside an Obsidian vault or document directory.
KaTeX is cached strictly in ``%LOCALAPPDATA%\\mineru-pdf-markdown\\katex`` on
Windows (or ``$XDG_CACHE_HOME/mineru-pdf-markdown/katex`` on POSIX), overridable
via ``MINERU_KATEX_DIR``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Sequence

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
KATEX_BATCH_SCRIPT = ASSETS_DIR / "katex_batch.mjs"


@dataclass(frozen=True)
class JsRuntime:
    """Resolved Node.js, fnm-exec, or Bun runtime."""

    kind: Literal["node", "bun", "fnm-exec"]
    executable: Path
    version: str
    npm_executable: Optional[Path] = None
    source: str = ""

    def run_script_cmd(self, script_path: Path, *extra_args: str) -> list[str]:
        """Build the subprocess command to execute a JS/MJS script."""
        if self.kind == "fnm-exec":
            return [
                str(self.executable),
                "exec",
                "--using=default",
                "--",
                "node",
                str(script_path),
                *extra_args,
            ]
        return [str(self.executable), str(script_path), *extra_args]

    def to_dict(self) -> dict[str, object]:
        npm_str = str(self.npm_executable) if self.npm_executable else None
        return {
            "kind": self.kind,
            "executable": str(self.executable),
            "path": str(self.executable),
            "version": self.version,
            "npm_executable": npm_str,
            "npm_path": npm_str,
            "source": self.source,
        }


class KaTeXRenderError(RuntimeError):
    """Raised when one or more LaTeX expressions fail KaTeX compilation."""

    def __init__(self, failures: list[dict[str, object]]) -> None:
        self.failures = failures
        preview = "; ".join(
            f"{'$$' if f.get('display') else '$'}{str(f.get('latex', ''))[:60]}"
            f"{'$$' if f.get('display') else '$'}: {f.get('error', 'unknown error')}"
            for f in failures[:5]
        )
        more = f" (+{len(failures) - 5} more)" if len(failures) > 5 else ""
        super().__init__(f"KaTeX compilation failed ({len(failures)} error(s)): {preview}{more}")


def _probe_version(executable: Path) -> Optional[str]:
    """Run ``<exe> --version`` and return stripped stdout, or None on failure."""
    try:
        proc = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _probe_fnm_exec_version(fnm_exe: Path) -> Optional[str]:
    """Probe ``fnm exec --using=default -- node --version``."""
    try:
        proc = subprocess.run(
            [str(fnm_exe), "exec", "--using=default", "--", "node", "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _find_sibling_npm(node_exe: Path) -> Optional[Path]:
    """Locate ``npm`` / ``npm.cmd`` alongside a discovered ``node`` binary.

    On Windows, strictly avoids bare POSIX ``npm`` shell scripts (which trigger
    ``WinError 193`` under ``CreateProcessW``).
    """
    parent = node_exe.parent
    names = ("npm.cmd", "npm.exe") if os.name == "nt" else ("npm",)
    for name in names:
        candidate = parent / name
        if candidate.is_file():
            return candidate
    if os.name == "nt":
        for name in ("npm.cmd", "npm.exe"):
            found = shutil.which(name)
            if found:
                return Path(found)
        found = shutil.which("npm")
        if found and Path(found).suffix.lower() in (".cmd", ".exe", ".bat"):
            return Path(found)
        return None
    found = shutil.which("npm")
    return Path(found) if found else None


def _semver_key(name: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", name)]
    return tuple(nums) if nums else (0,)


def _fnm_candidate_roots() -> list[Path]:
    roots: list[Path] = []
    env_fnm = os.environ.get("FNM_DIR")
    if env_fnm:
        roots.append(Path(env_fnm))

    if os.name == "nt":
        userprofile = os.environ.get("USERPROFILE") or str(Path.home())
        appdata = os.environ.get("APPDATA")
        localappdata = os.environ.get("LOCALAPPDATA")
        roots.append(Path(userprofile) / "scoop" / "persist" / "fnm")
        if appdata:
            roots.append(Path(appdata) / "fnm")
        if localappdata:
            roots.append(Path(localappdata) / "fnm")
    else:
        xdg_data = os.environ.get("XDG_DATA_HOME")
        if xdg_data:
            roots.append(Path(xdg_data) / "fnm")
        roots.append(Path.home() / ".local" / "share" / "fnm")
        roots.append(Path.home() / ".fnm")

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[Path] = []
    for root in roots:
        key = str(root).lower() if os.name == "nt" else str(root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _iter_fnm_node_binaries() -> list[Path]:
    """Return candidate ``node`` binaries managed by ``fnm`` (default first, then newest)."""
    candidates: list[Path] = []
    rel_paths = (
        (Path("node.exe"), Path("bin") / "node.exe")
        if os.name == "nt"
        else (Path("bin") / "node", Path("node"))
    )

    for root in _fnm_candidate_roots():
        for rel in rel_paths:
            default_bin = root / "aliases" / "default" / rel
            if default_bin.is_file():
                candidates.append(default_bin)

    # Scan node-versions/*/installation/(bin/)node(.exe) sorted descending by semver
    version_bins: list[tuple[tuple[int, ...], Path]] = []
    for root in _fnm_candidate_roots():
        versions_dir = root / "node-versions"
        if not versions_dir.is_dir():
            continue
        try:
            entries = list(versions_dir.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir():
                continue
            for rel in rel_paths:
                cand = entry / "installation" / rel
                if cand.is_file():
                    version_bins.append((_semver_key(entry.name), cand))
                    break

    version_bins.sort(key=lambda pair: pair[0], reverse=True)
    candidates.extend(path for _, path in version_bins)

    seen: set[str] = set()
    unique: list[Path] = []
    for cand in candidates:
        key = str(cand).lower() if os.name == "nt" else str(cand)
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def _try_node_on_path() -> Optional[JsRuntime]:
    node_path = shutil.which("node")
    if not node_path:
        return None
    exe = Path(node_path)
    ver = _probe_version(exe)
    if ver is None:
        return None
    return JsRuntime(
        kind="node",
        executable=exe,
        version=ver,
        npm_executable=_find_sibling_npm(exe),
        source="PATH",
    )


def _try_fnm_installed() -> Optional[JsRuntime]:
    for cand in _iter_fnm_node_binaries():
        ver = _probe_version(cand)
        if ver is not None:
            return JsRuntime(
                kind="node",
                executable=cand,
                version=ver,
                npm_executable=_find_sibling_npm(cand),
                source="fnm",
            )
    return None


def _try_fnm_exec() -> Optional[JsRuntime]:
    fnm_path = shutil.which("fnm")
    if not fnm_path:
        return None
    exe = Path(fnm_path)
    ver = _probe_fnm_exec_version(exe)
    if ver is None:
        return None
    return JsRuntime(
        kind="fnm-exec",
        executable=exe,
        version=ver,
        npm_executable=None,
        source="fnm-exec",
    )


def _try_bun_on_path() -> Optional[JsRuntime]:
    bun_path = shutil.which("bun")
    if not bun_path:
        return None
    exe = Path(bun_path)
    ver = _probe_version(exe)
    if ver is None:
        return None
    return JsRuntime(
        kind="bun",
        executable=exe,
        version=ver,
        npm_executable=None,
        source="PATH",
    )


def discover_js_runtime(preferred: Optional[str] = None) -> Optional[JsRuntime]:
    """Discover a JavaScript runtime, honoring ``preferred`` or ``MINERU_JS_RUNTIME``.

    Default priority order (when ``preferred`` is ``None`` or ``"auto"``):
    1. ``node`` on ``PATH``
    2. ``fnm`` default or installed Node binary (sorted by semver descending)
    3. ``fnm exec --using=default`` fallback
    4. ``bun`` on ``PATH``

    Returns ``None`` if no working runtime is found.
    """
    pref = (preferred if preferred is not None else os.environ.get("MINERU_JS_RUNTIME", "")).strip()
    pref_lower = pref.lower()

    if pref_lower and pref_lower != "auto":
        if pref_lower == "bun":
            order = (_try_bun_on_path, _try_node_on_path, _try_fnm_installed, _try_fnm_exec)
        elif pref_lower == "fnm":
            order = (_try_fnm_installed, _try_fnm_exec, _try_node_on_path, _try_bun_on_path)
        elif pref_lower == "node":
            order = (_try_node_on_path, _try_fnm_installed, _try_fnm_exec, _try_bun_on_path)
        else:
            # Explicit executable path override
            explicit = Path(pref).expanduser()
            if explicit.is_file():
                ver = _probe_version(explicit)
                if ver is not None:
                    is_bun = "bun" in explicit.stem.lower()
                    return JsRuntime(
                        kind="bun" if is_bun else "node",
                        executable=explicit,
                        version=ver,
                        npm_executable=None if is_bun else _find_sibling_npm(explicit),
                        source="explicit",
                    )
            order = (_try_node_on_path, _try_fnm_installed, _try_fnm_exec, _try_bun_on_path)
    else:
        order = (_try_node_on_path, _try_fnm_installed, _try_fnm_exec, _try_bun_on_path)

    for finder in order:
        rt = finder()
        if rt is not None:
            return rt
    return None


def resolve_js_runtime(preferred: Optional[str] = None) -> JsRuntime:
    """Resolve a JavaScript runtime or raise :class:`RuntimeError` if none is available."""
    rt = discover_js_runtime(preferred=preferred)
    if rt is not None:
        return rt
    raise RuntimeError(
        "No JavaScript runtime found for offline KaTeX rendering. "
        "Install Node.js (or configure fnm) or Bun and ensure it is accessible."
    )


def get_katex_cache_dir(override: Optional[Path | str] = None) -> Path:
    """Return the external KaTeX cache directory (never inside an Obsidian vault).

    Override via ``override`` argument or ``MINERU_KATEX_DIR`` env var. Defaults to:
    - Windows: ``%LOCALAPPDATA%\\mineru-pdf-markdown\\katex``
    - POSIX: ``$XDG_CACHE_HOME/mineru-pdf-markdown/katex`` (or ``~/.cache/...``)
    """
    if override is not None and str(override).strip():
        return Path(str(override).strip()).expanduser().resolve()

    env_override = os.environ.get("MINERU_KATEX_DIR")
    if env_override and env_override.strip():
        return Path(env_override.strip()).expanduser().resolve()

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg_cache) if xdg_cache else (Path.home() / ".cache")
    return base / "mineru-pdf-markdown" / "katex"


def is_katex_installed(cache_dir: Optional[Path] = None) -> bool:
    """Return True if ``katex`` is installed inside ``cache_dir``."""
    target = Path(cache_dir) if cache_dir is not None else get_katex_cache_dir()
    return (target / "node_modules" / "katex" / "package.json").is_file()


def ensure_katex(
    auto_install: bool = True,
    runtime: Optional[JsRuntime] = None,
    cache_dir: Optional[Path] = None,
    preferred_runtime: Optional[str] = None,
) -> Path:
    """Ensure ``katex`` is installed in the external cache directory and return its path.

    Strictly installs into ``cache_dir`` with ``cwd=cache_dir``, a local
    ``package.json``, and ``npm --prefix`` / ``bun add --cwd`` so ``node_modules``
    is never created inside a vault or document directory.
    """
    target = Path(cache_dir) if cache_dir is not None else get_katex_cache_dir()
    if is_katex_installed(target):
        return target

    if not auto_install:
        raise FileNotFoundError(
            f"Offline KaTeX not installed at '{target}'. "
            "Run `mineru-md doctor --install-katex` or pass auto_install=True."
        )

    rt = runtime or resolve_js_runtime(preferred=preferred_runtime)
    target.mkdir(parents=True, exist_ok=True)

    pkg_json = target / "package.json"
    if not pkg_json.exists():
        pkg_json.write_text(
            json.dumps(
                {
                    "name": "mineru-pdf-markdown-katex-cache",
                    "private": True,
                    "description": "External offline KaTeX cache for mineru-pdf-markdown",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    env = os.environ.copy()
    env["PATH"] = f"{rt.executable.parent}{os.pathsep}{env.get('PATH', '')}"

    if rt.kind == "node" and rt.npm_executable is not None:
        cmd = [
            str(rt.npm_executable),
            "install",
            "--prefix",
            str(target),
            "--no-audit",
            "--no-fund",
            "katex",
        ]
    elif rt.kind == "fnm-exec":
        cmd = [
            str(rt.executable),
            "exec",
            "--using=default",
            "--",
            "npm",
            "install",
            "--prefix",
            str(target),
            "--no-audit",
            "--no-fund",
            "katex",
        ]
    elif rt.kind == "bun":
        cmd = [str(rt.executable), "add", "--cwd", str(target), "katex"]
    else:
        bun_fallback = shutil.which("bun")
        if bun_fallback:
            cmd = [bun_fallback, "add", "--cwd", str(target), "katex"]
        else:
            raise RuntimeError(
                f"Resolved Node at '{rt.executable}' but could not locate npm or bun to install katex."
            )

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(target),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Timed out installing offline KaTeX into '{target}' after 180s."
        ) from exc

    if proc.returncode != 0 or not is_katex_installed(target):
        stderr = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"Failed to install offline KaTeX into '{target}' (exit {proc.returncode}): {stderr}"
        )
    return target


def install_katex_cache(
    katex_dir: Optional[Path] = None,
    js_runtime: Optional[JsRuntime] = None,
    preferred_runtime: Optional[str] = None,
) -> tuple[bool, str]:
    """Install KaTeX into the external cache directory and return ``(ok, message)``."""
    try:
        target = ensure_katex(
            auto_install=True,
            runtime=js_runtime,
            cache_dir=katex_dir,
            preferred_runtime=preferred_runtime,
        )
        return True, f"Installed KaTeX into {target}"
    except Exception as exc:
        return False, str(exc)


def _count_preceding_backslashes(text: str, pos: int) -> int:
    count = 0
    idx = pos - 1
    while idx >= 0 and text[idx] == "\\":
        count += 1
        idx -= 1
    return count


def extract_latex_tag(latex: str) -> tuple[str, Optional[str]]:
    """Pre-extract ``\\tag{...}`` (or ``\\tag*{...}``) from a display LaTeX expression.

    Ignores escaped ``\\\\tag{...}`` (odd number of preceding backslashes).
    Returns ``(cleaned_latex, tag_text)`` where outer parentheses around ``tag_text``
    are stripped so HTML CSS Grid ``.eq-num`` can consistently format ``(tag_text)``.
    """
    match: Optional[re.Match[str]] = None
    for cand in re.finditer(r"\\tag\*?\s*\{", latex):
        if _count_preceding_backslashes(latex, cand.start()) % 2 == 0:
            match = cand
            break

    if match is None:
        return latex.strip(), None

    start = match.start()
    brace_start = match.end() - 1
    depth = 0
    end_idx = -1
    i = brace_start
    while i < len(latex):
        ch = latex[i]
        if ch == "\\" and i + 1 < len(latex):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break
        i += 1

    if end_idx == -1:
        return latex.strip(), None

    raw_tag = latex[brace_start + 1 : end_idx].strip()
    if raw_tag.startswith("(") and raw_tag.endswith(")") and len(raw_tag) > 2:
        inner = raw_tag[1:-1].strip()
        if inner:
            raw_tag = inner

    cleaned = (latex[:start] + " " + latex[end_idx + 1 :]).strip()
    return cleaned, (raw_tag or None)


def check_js_syntax(
    js_code: str,
    runtime: Optional[JsRuntime] = None,
    preferred_runtime: Optional[str] = None,
) -> tuple[bool, str]:
    """Validate JavaScript syntax using ``node --check`` or Bun's native parser without executing it."""
    rt = runtime or resolve_js_runtime(preferred=preferred_runtime)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".js", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(js_code)
        tmp_path = Path(tmp.name)

    try:
        env = os.environ.copy()
        if rt.kind == "node":
            cmd = [str(rt.executable), "--check", str(tmp_path)]
        elif rt.kind == "fnm-exec":
            cmd = [str(rt.executable), "exec", "--using=default", "--", "node", "--check", str(tmp_path)]
        else:
            # Parse JS script grammar via Bun.Transpiler (reads path from env var, never executes code)
            env["MINERU_JS_CHECK_FILE"] = str(tmp_path)
            checker = (
                "const fs = require('node:fs');"
                "const src = fs.readFileSync(process.env.MINERU_JS_CHECK_FILE, 'utf8');"
                "if (typeof Bun !== 'undefined' && Bun.Transpiler) {"
                "  new Bun.Transpiler({ loader: 'js' }).transformSync(src);"
                "} else {"
                "  new Function(src);"
                "}"
            )
            cmd = [str(rt.executable), "-e", checker]

        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"JS syntax check timed out after 20s ({rt.kind})"

        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return False, err
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


class KaTeXBatchRenderer:
    """Compile all unique ``(latex, display_mode)`` expressions in one subprocess call."""

    def __init__(
        self,
        runtime: Optional[JsRuntime] = None,
        cache_dir: Optional[Path] = None,
        auto_install: bool = True,
        preferred_runtime: Optional[str] = None,
        timeout: int = 120,
    ) -> None:
        self._runtime = runtime
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.auto_install = auto_install
        self.preferred_runtime = preferred_runtime
        self.timeout = timeout

    def _get_runtime_and_cache(self) -> tuple[JsRuntime, Path]:
        if self._runtime is None:
            self._runtime = resolve_js_runtime(preferred=self.preferred_runtime)
        cache = ensure_katex(
            auto_install=self.auto_install,
            runtime=self._runtime,
            cache_dir=self._cache_dir,
            preferred_runtime=self.preferred_runtime,
        )
        self._cache_dir = cache
        return self._runtime, cache

    def render_batch(
        self,
        items: Sequence[tuple[str, bool]],
    ) -> dict[tuple[str, bool], str]:
        """Compile a batch of ``(latex, display_mode)`` pairs to pure MathML strings.

        Deduplicates inputs and executes a single subprocess call to
        ``assets/katex_batch.mjs``. Raises :class:`KaTeXRenderError` if any
        expression fails KaTeX compilation.
        """
        unique_items: list[tuple[str, bool]] = []
        seen: set[tuple[str, bool]] = set()
        for latex, display in items:
            key = (latex, bool(display))
            if key not in seen:
                seen.add(key)
                unique_items.append(key)

        if not unique_items:
            return {}

        rt, cache_dir = self._get_runtime_and_cache()
        payload = [{"latex": latex, "display": display} for latex, display in unique_items]

        env = os.environ.copy()
        env["MINERU_KATEX_DIR"] = str(cache_dir)

        try:
            proc = subprocess.run(
                rt.run_script_cmd(KATEX_BATCH_SCRIPT, str(cache_dir)),
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"KaTeX batch worker timed out after {self.timeout}s "
                f"(runtime={rt.kind}, expressions={len(unique_items)})"
            ) from exc

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"KaTeX batch worker failed (exit {proc.returncode}, runtime={rt.kind}): {err_msg}"
            )

        try:
            raw_results = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"KaTeX batch worker returned invalid JSON: {exc}; stdout={proc.stdout[:200]!r}"
            ) from exc

        if not isinstance(raw_results, list) or len(raw_results) != len(unique_items):
            raise RuntimeError(
                f"KaTeX batch worker result length mismatch: expected {len(unique_items)}, "
                f"got {len(raw_results) if isinstance(raw_results, list) else type(raw_results).__name__}"
            )

        rendered: dict[tuple[str, bool], str] = {}
        failures: list[dict[str, object]] = []
        for (latex, display), item_res in zip(unique_items, raw_results):
            if isinstance(item_res, dict) and item_res.get("ok"):
                rendered[(latex, display)] = str(item_res.get("mathml", ""))
            else:
                err = (
                    item_res.get("error", "unknown error")
                    if isinstance(item_res, dict)
                    else str(item_res)
                )
                failures.append({"latex": latex, "display": display, "error": err})

        if failures:
            raise KaTeXRenderError(failures)

        return rendered

    def render_one(self, latex: str, display: bool = False) -> str:
        """Render a single LaTeX expression to static MathML."""
        res = self.render_batch([(latex, display)])
        return res[(latex, bool(display))]
