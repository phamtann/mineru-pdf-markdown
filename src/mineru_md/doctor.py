"""Environment & toolchain diagnostics (``mineru-md doctor``)."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.table import Table

from mineru_md.config import AppConfig
from mineru_md.html.katex_runner import (
    JsRuntime,
    discover_js_runtime as _kr_discover_js_runtime,
    get_katex_cache_dir as _kr_get_katex_cache_dir,
    install_katex_cache as _kr_install_katex_cache,
    is_katex_installed as _kr_is_katex_installed,
)
from mineru_md.logging_utils import get_console

MIN_RECOMMENDED_VRAM_MIB = 8192  # 8 GB

_DIST_IMPORT_MAP: Dict[str, str] = {
    "python-dotenv": "dotenv",
    "pillow": "PIL",
    "beautifulsoup4": "bs4",
    "markdown-it-py": "markdown_it",
    "pyyaml": "yaml",
}

_FALLBACK_CORE_DEPENDENCIES: Tuple[Tuple[str, str], ...] = (
    ("httpx", "httpx"),
    ("pypdf", "pypdf"),
    ("python-dotenv", "dotenv"),
    ("Pillow", "PIL"),
    ("beautifulsoup4", "bs4"),
    ("markdown-it-py", "markdown_it"),
    ("PyYAML", "yaml"),
    ("rich", "rich"),
)


def _discover_core_dependencies() -> List[Tuple[str, str]]:
    """Derive core dependencies from package metadata with a safe static fallback."""
    try:
        reqs = importlib.metadata.requires("mineru-pdf-markdown") or []
    except importlib.metadata.PackageNotFoundError:
        return list(_FALLBACK_CORE_DEPENDENCIES)

    deps: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for raw in reqs:
        if "extra ==" in raw or "extra==" in raw:
            continue
        # Respect python_version < '3.11' marker on Python 3.11+
        if ";" in raw:
            req_part, marker = raw.split(";", 1)
            if "python_version" in marker and "<" in marker and "3.11" in marker and sys.version_info >= (3, 11):
                continue
        else:
            req_part = raw
        m = re.match(r"^\s*([A-Za-z0-9._-]+)", req_part)
        if not m:
            continue
        dist_name = m.group(1)
        key = dist_name.lower()
        if key in seen:
            continue
        seen.add(key)
        import_name = _DIST_IMPORT_MAP.get(key, dist_name.replace("-", "_"))
        deps.append((dist_name, import_name))
    return deps or list(_FALLBACK_CORE_DEPENDENCIES)


CORE_DEPENDENCIES: List[Tuple[str, str]] = _discover_core_dependencies()


@dataclass
class DiagnosticCheck:
    name: str
    category: str
    status: str  # "ok" | "warn" | "error" | "info"
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)
    suggestion: Optional[str] = None


@dataclass
class DoctorReport:
    checks: List[DiagnosticCheck]
    ok: bool
    warnings: int
    errors: int
    platform_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "warnings": self.warnings,
            "errors": self.errors,
            "platform_info": self.platform_info,
            "checks": [asdict(c) for c in self.checks],
        }

    def render(self, console: Optional[Console] = None) -> None:
        c = console or get_console()
        table = Table(title="mineru-pdf-markdown Doctor", show_lines=False)
        table.add_column("Category", style="cyan", no_wrap=True)
        table.add_column("Check", style="bold")
        table.add_column("Status", no_wrap=True)
        table.add_column("Summary")

        badge = {
            "ok": "[green]OK[/green]",
            "warn": "[yellow]WARN[/yellow]",
            "error": "[red]ERROR[/red]",
            "info": "[blue]INFO[/blue]",
        }
        for chk in self.checks:
            text = escape_markup(chk.summary)
            if chk.suggestion:
                text += f"\n[dim]Hint: {escape_markup(chk.suggestion)}[/dim]"
            table.add_row(
                escape_markup(chk.category),
                escape_markup(chk.name),
                badge.get(chk.status, escape_markup(chk.status)),
                text,
            )

        c.print(table)
        overall = "[green]PASS[/green]" if self.ok else "[red]FAIL[/red]"
        c.print(f"Overall: {overall} ({self.errors} errors, {self.warnings} warnings)")


def _run_cmd_quiet(cmd: List[str], timeout: int = 8) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


def discover_js_runtime(preferred: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Discover JS runtime via the single source of truth in :mod:`mineru_md.html.katex_runner`."""
    rt = _kr_discover_js_runtime(preferred=preferred)
    return rt.to_dict() if rt is not None else None


def get_default_katex_dir(config: Optional[AppConfig] = None) -> Path:
    """Return the external KaTeX cache directory (NEVER inside an Obsidian vault)."""
    override = config.html.katex_dir if (config and config.html.katex_dir) else None
    return _kr_get_katex_cache_dir(override=override)


def is_katex_installed(katex_dir: Optional[Path] = None) -> bool:
    """Check whether KaTeX is installed in the external cache directory."""
    return _kr_is_katex_installed(cache_dir=katex_dir)


def install_katex_cache(
    katex_dir: Optional[Path] = None,
    js_runtime: Optional[Any] = None,
    preferred_runtime: Optional[str] = None,
) -> Tuple[bool, str]:
    """Install KaTeX into the external cache directory via :mod:`mineru_md.html.katex_runner`."""
    target = katex_dir or get_default_katex_dir()
    rt_obj: Optional[JsRuntime] = None
    if isinstance(js_runtime, JsRuntime):
        rt_obj = js_runtime
    elif isinstance(js_runtime, dict) and js_runtime.get("path"):
        raw_kind = str(js_runtime.get("kind") or "node")
        kind = "bun" if raw_kind == "bun" else ("fnm-exec" if raw_kind == "fnm-exec" else "node")
        npm_raw = js_runtime.get("npm_executable") or js_runtime.get("npm_path")
        rt_obj = JsRuntime(
            kind=kind,  # type: ignore[arg-type]
            executable=Path(str(js_runtime.get("executable") or js_runtime["path"])),
            version=str(js_runtime.get("version") or "unknown"),
            npm_executable=Path(str(npm_raw)) if npm_raw else None,
            source=str(js_runtime.get("source") or ""),
        )
    return _kr_install_katex_cache(
        katex_dir=target,
        js_runtime=rt_obj,
        preferred_runtime=preferred_runtime,
    )


def probe_gpu_vram() -> Optional[Dict[str, Any]]:
    """Query NVIDIA GPU name, VRAM (MiB), and driver version via nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    rc, out, _ = _run_cmd_quiet(
        [
            smi,
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=8,
    )
    if rc != 0 or not out:
        return None
    first_line = out.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 2:
        return None
    try:
        vram_mib = int(float(parts[1]))
    except ValueError:
        vram_mib = 0
    return {
        "name": parts[0],
        "vram_mib": vram_mib,
        "vram_gb": round(vram_mib / 1024.0, 2) if vram_mib else 0.0,
        "driver_version": parts[2] if len(parts) > 2 else "unknown",
    }


def _check_python_and_venv() -> DiagnosticCheck:
    ver = platform.python_version()
    in_venv = sys.prefix != sys.base_prefix or bool(os.environ.get("VIRTUAL_ENV"))
    status = "ok"
    suggestion: Optional[str] = None
    notes = [f"Python {ver} ({sys.executable})"]
    if in_venv:
        notes.append("venv active")
    else:
        status = "warn"
        notes.append("no active virtualenv")
        suggestion = "Use an isolated venv: uv sync --extra dev --extra modal"
    if sys.version_info >= (3, 13):
        notes.append("Note: local mineru ML wheels may prefer Python 3.11-3.12")
    return DiagnosticCheck(
        name="python",
        category="Runtime",
        status=status,
        summary="; ".join(notes),
        details={"version": ver, "executable": sys.executable, "in_venv": in_venv},
        suggestion=suggestion,
    )


def _check_dependencies() -> DiagnosticCheck:
    missing: List[str] = []
    present: List[str] = []
    for pkg_name, import_name in CORE_DEPENDENCIES:
        try:
            importlib.import_module(import_name)
            present.append(pkg_name)
        except ImportError:
            missing.append(pkg_name)

    if missing:
        return DiagnosticCheck(
            name="core-deps",
            category="Python",
            status="error",
            summary=f"Missing core packages: {', '.join(missing)}",
            details={"present": present, "missing": missing},
            suggestion="Install dependencies: uv sync --extra dev (or pip install -e .)",
        )
    return DiagnosticCheck(
        name="core-deps",
        category="Python",
        status="ok",
        summary=f"All {len(present)} core packages installed",
        details={"present": present, "missing": []},
    )


def _check_js_and_katex(
    config: AppConfig, install_katex: bool
) -> Tuple[DiagnosticCheck, DiagnosticCheck]:
    preferred_rt = config.html.js_runtime
    if preferred_rt:
        try:
            js_raw = discover_js_runtime(preferred=preferred_rt)
        except TypeError:
            js_raw = discover_js_runtime()
    else:
        js_raw = discover_js_runtime()

    js: Optional[Dict[str, Any]]
    if isinstance(js_raw, JsRuntime):
        js = js_raw.to_dict()
    else:
        js = js_raw

    if js:
        rt_path = js.get("path") or js.get("executable") or ""
        js_check = DiagnosticCheck(
            name="js-runtime",
            category="HTML/KaTeX",
            status="ok",
            summary=f"{js['kind']} {js['version']} ({rt_path})",
            details=dict(js),
        )
    else:
        js_check = DiagnosticCheck(
            name="js-runtime",
            category="HTML/KaTeX",
            status="warn",
            summary="No JS runtime (node / fnm / bun) found; Stage 4 MathML build requires Node or Bun",
            details={},
            suggestion="Install Node.js (e.g., via fnm) or Bun so Stage 4 can render offline MathML.",
        )

    katex_dir = get_default_katex_dir(config)
    installed = is_katex_installed(katex_dir)
    if not installed and install_katex:
        ok, msg = install_katex_cache(
            katex_dir,
            js_runtime=js,
            preferred_runtime=preferred_rt,
        )
        installed = ok and is_katex_installed(katex_dir)
        if installed:
            katex_check = DiagnosticCheck(
                name="katex-cache",
                category="HTML/KaTeX",
                status="ok",
                summary=f"Installed KaTeX in external cache: {katex_dir}",
                details={"katex_dir": str(katex_dir), "installed": True, "auto_installed": True},
            )
            return js_check, katex_check
        katex_check = DiagnosticCheck(
            name="katex-cache",
            category="HTML/KaTeX",
            status="error",
            summary=msg,
            details={"katex_dir": str(katex_dir), "installed": False},
        )
        return js_check, katex_check

    if installed:
        katex_check = DiagnosticCheck(
            name="katex-cache",
            category="HTML/KaTeX",
            status="ok",
            summary=f"KaTeX ready at {katex_dir}",
            details={"katex_dir": str(katex_dir), "installed": True},
        )
    else:
        katex_check = DiagnosticCheck(
            name="katex-cache",
            category="HTML/KaTeX",
            status="warn",
            summary=f"KaTeX not cached yet at {katex_dir}",
            details={"katex_dir": str(katex_dir), "installed": False},
            suggestion="Run 'mineru-md doctor --install-katex' (keeps node_modules out of your vault).",
        )
    return js_check, katex_check


def _check_gpu() -> DiagnosticCheck:
    gpu = probe_gpu_vram()
    if not gpu:
        return DiagnosticCheck(
            name="gpu-vram",
            category="Hardware",
            status="info",
            summary="No NVIDIA GPU detected via nvidia-smi (Modal L4 / Cloud API / Colab recommended for Stage 1)",
            details={},
        )
    vram_mib = gpu["vram_mib"]
    if vram_mib < MIN_RECOMMENDED_VRAM_MIB:
        return DiagnosticCheck(
            name="gpu-vram",
            category="Hardware",
            status="warn",
            summary=(
                f"{gpu['name']} ({vram_mib} MiB / {gpu['vram_gb']} GB VRAM, driver {gpu['driver_version']}) "
                f"— below 8 GB recommended for local MinerU VLM"
            ),
            details=gpu,
            suggestion="Use Modal Serverless L4 (--backend modal), MinerU Cloud API (--backend cloud), or Colab GPU (--backend colab) for Stage 1.",
        )
    return DiagnosticCheck(
        name="gpu-vram",
        category="Hardware",
        status="ok",
        summary=f"{gpu['name']} ({vram_mib} MiB / {gpu['vram_gb']} GB VRAM, driver {gpu['driver_version']})",
        details=gpu,
    )


def _check_local_mineru() -> DiagnosticCheck:
    mineru_kit = shutil.which("mineru-kit")
    mineru_bin = shutil.which("mineru")
    found = mineru_kit or mineru_bin
    if found:
        return DiagnosticCheck(
            name="local-mineru",
            category="Stage 1",
            status="ok",
            summary=f"Found local MinerU CLI: {found}",
            details={"mineru_kit": mineru_kit, "mineru": mineru_bin},
        )
    return DiagnosticCheck(
        name="local-mineru",
        category="Stage 1",
        status="info",
        summary="Local 'mineru' / 'mineru-kit' CLI not installed (optional; Modal L4, Cloud API & Colab work without it)",
        details={"mineru_kit": None, "mineru": None},
    )


def _check_cloud_clis() -> DiagnosticCheck:
    from mineru_md.extract.colab import check_colab_auth, find_colab_cli

    colab_bin = find_colab_cli()
    colab_status = check_colab_auth(colab_bin)
    gcloud_cli = shutil.which("gcloud")
    gh_cli = shutil.which("gh")

    gh_authed = False
    if gh_cli:
        rc, _, _ = _run_cmd_quiet([gh_cli, "auth", "status"], timeout=6)
        gh_authed = rc == 0

    gcloud_authed = False
    if gcloud_cli:
        rc, out, _ = _run_cmd_quiet(
            [gcloud_cli, "auth", "list", "--filter=status:ACTIVE", "--format=value(account)"],
            timeout=6,
        )
        gcloud_authed = rc == 0 and bool(out.strip())

    if colab_status.installed and colab_status.logged_in:
        if colab_status.balance_cu is not None:
            colab_label = f"authed ({colab_status.balance_cu:.2f} CU)"
        else:
            colab_label = "authed"
    elif colab_status.installed:
        colab_label = "installed/unauthed"
    else:
        colab_label = "absent"

    parts = [
        f"colab={colab_label}",
        f"gcloud={'authed' if gcloud_authed else ('installed/unauthed' if gcloud_cli else 'absent')}",
        f"gh={'authed' if gh_authed else ('installed/unauthed' if gh_cli else 'absent')}",
    ]

    if not colab_status.installed:
        suggestion: Optional[str] = (
            "Install google-colab-cli ('uv sync --extra colab') or use "
            "'mineru-md colab generate' + 'mineru-md colab ingest'."
        )
    elif not colab_status.logged_in:
        suggestion = "Authenticate Colab CLI by running 'colab usage' (or configure ADC)."
    else:
        suggestion = None

    return DiagnosticCheck(
        name="cloud-clis",
        category="Colab/Auth",
        status="ok" if colab_status.logged_in else "info",
        summary=", ".join(parts),
        details={
            "colab_cli": colab_status.installed,
            "colab_path": str(colab_status.binary_path) if colab_status.binary_path else None,
            "colab_authed": colab_status.logged_in,
            "colab_balance_cu": colab_status.balance_cu,
            "colab_usage_rate": colab_status.usage_rate,
            "colab_active_assignments": colab_status.active_assignments,
            "gcloud_installed": bool(gcloud_cli),
            "gcloud_authed": gcloud_authed,
            "gh_installed": bool(gh_cli),
            "gh_authed": gh_authed,
        },
        suggestion=suggestion,
    )


def _check_modal(config: AppConfig) -> DiagnosticCheck:
    from mineru_md.extract.modal_backend import check_modal_status

    eff_profile = (config.modal.profile or "").strip() or None
    use_toml_profile = bool(eff_profile and eff_profile.lower() != "env")
    st = check_modal_status(
        token_id=None if use_toml_profile else (config.modal.token_id or None),
        token_secret=None if use_toml_profile else (config.modal.token_secret or None),
        app_name=config.modal.app_name,
        function_name=config.modal.function_name,
        check_deployed=False,
        profile=eff_profile,
    )
    auth_ok = bool(st.has_token_id and st.has_token_secret)
    sdk_ver = st.sdk_version or "installed"
    available_profiles = list(getattr(st, "available_profiles", []) or [])
    active_profile = getattr(st, "profile", None)
    profiles_note = f"; profiles=[{', '.join(available_profiles)}]" if available_profiles else ""
    details: Dict[str, Any] = {
        "sdk_installed": bool(st.sdk_installed),
        "sdk_version": st.sdk_version,
        "auth_source": st.auth_source,
        "profile": active_profile,
        "available_profiles": available_profiles,
        "has_token_id": bool(st.has_token_id),
        "has_token_secret": bool(st.has_token_secret),
        "authenticated": auth_ok,
        "app_name": config.modal.app_name,
        "function_name": config.modal.function_name,
    }
    if not st.sdk_installed:
        auth_note = f"auth={st.auth_source}" if auth_ok else "auth=none"
        return DiagnosticCheck(
            name="modal",
            category="Modal/GPU",
            status="warn" if config.mineru.backend == "modal" else "info",
            summary=f"modal Python SDK not installed ({auth_note}{profiles_note}; optional fast parallel L4 GPU)",
            details=details,
            suggestion="Install Modal SDK: uv sync --extra modal (then run 'mineru-md modal deploy').",
        )
    if not auth_ok:
        detail_msg = (
            st.detail
            if st.detail and st.auth_source.startswith("modal.toml:")
            else f"modal {sdk_ver} installed; auth not configured (no MODAL_TOKEN_ID/SECRET or ~/.modal.toml){profiles_note}"
        )
        return DiagnosticCheck(
            name="modal",
            category="Modal/GPU",
            status="warn" if config.mineru.backend == "modal" else "info",
            summary=detail_msg,
            details=details,
            suggestion="Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in .env (or run 'modal token set --profile <name>').",
        )
    return DiagnosticCheck(
        name="modal",
        category="Modal/GPU",
        status="ok",
        summary=f"modal {sdk_ver} installed; auth={st.auth_source} (app={config.modal.app_name}){profiles_note}",
        details=details,
    )


def _check_api_keys(config: AppConfig) -> DiagnosticCheck:
    # Report presence ONLY (boolean), never expose raw key values or prefixes.
    keys_status = {
        "MINERU_API_KEY": bool(config.mineru.api_key),
        "MODAL_TOKEN_ID": bool(config.modal.token_id),
        "MODAL_TOKEN_SECRET": bool(config.modal.token_secret),
        "DEEPSEEK_API_KEY": bool(config.llm.deepseek_api_key),
        "GEMINI_API_KEY": bool(config.llm.gemini_api_key),
        "QWEN_API_KEY": bool(config.llm.qwen_api_key),
        "GLM_API_KEY": bool(config.llm.glm_api_key),
        "LLM_API_KEY": bool(config.llm.api_key),
        "OPENAI_API_KEY": bool(config.llm.openai_api_key),
    }
    present = [k for k, v in keys_status.items() if v]
    missing_core = []
    if not keys_status["MINERU_API_KEY"] and config.mineru.backend == "cloud":
        missing_core.append("MINERU_API_KEY")
    from mineru_md.extract.modal_backend import _modal_toml_path

    if (
        config.mineru.backend == "modal"
        and not (keys_status["MODAL_TOKEN_ID"] and keys_status["MODAL_TOKEN_SECRET"])
        and not _modal_toml_path().is_file()
    ):
        missing_core.append("MODAL_TOKEN_ID/MODAL_TOKEN_SECRET")
    if not any(
        keys_status[k]
        for k in (
            "DEEPSEEK_API_KEY",
            "GEMINI_API_KEY",
            "QWEN_API_KEY",
            "GLM_API_KEY",
            "LLM_API_KEY",
            "OPENAI_API_KEY",
        )
    ):
        missing_core.append("LLM provider key (e.g. DEEPSEEK_API_KEY)")

    if missing_core:
        return DiagnosticCheck(
            name="api-keys",
            category="Config",
            status="warn",
            summary=(
                f"Configured: {', '.join(present) or 'none'}; missing: {', '.join(missing_core)}"
            ),
            details={"configured": keys_status},
            suggestion="Copy .env.example to .env and configure your API keys.",
        )
    return DiagnosticCheck(
        name="api-keys",
        category="Config",
        status="ok",
        summary=f"Configured keys: {', '.join(present)}",
        details={"configured": keys_status},
    )


def _check_network_connectivity(config: AppConfig) -> DiagnosticCheck:
    from mineru_md.llm.presets import PROVIDER_PRESETS

    targets = [
        ("MinerU", config.mineru.base_url),
    ]
    provider_urls = {
        name: preset.base_url
        for name, preset in PROVIDER_PRESETS.items()
        if preset.base_url
    }
    _, resolved_base, _ = config.resolve_llm_endpoint(config.llm.provider)
    llm_url = resolved_base or provider_urls.get(config.llm.provider) or config.llm.openai_base_url
    if llm_url:
        targets.append((f"LLM ({config.llm.provider})", llm_url))

    results: Dict[str, Any] = {}
    unreachable: List[str] = []
    with httpx.Client(timeout=6.0, follow_redirects=True) as client:
        for label, url in targets:
            try:
                resp = client.head(url)
                results[label] = {"reachable": True, "status_code": resp.status_code}
            except httpx.HTTPError as exc:
                results[label] = {"reachable": False, "error": type(exc).__name__}
                unreachable.append(label)

    if unreachable:
        return DiagnosticCheck(
            name="network",
            category="Network",
            status="warn",
            summary=f"Could not reach: {', '.join(unreachable)}",
            details=results,
        )
    return DiagnosticCheck(
        name="network",
        category="Network",
        status="ok",
        summary=f"Reachable endpoints: {', '.join(results.keys())}",
        details=results,
    )


def run_doctor(
    check_network: bool = False,
    install_katex: bool = False,
    config: Optional[AppConfig] = None,
) -> DoctorReport:
    """Run all environment, dependency, hardware, runtime, and credential diagnostics."""
    cfg = config or AppConfig.load()
    checks: List[DiagnosticCheck] = [
        _check_python_and_venv(),
        _check_dependencies(),
    ]
    js_chk, katex_chk = _check_js_and_katex(cfg, install_katex=install_katex)
    checks.extend(
        [
            js_chk,
            katex_chk,
            _check_gpu(),
            _check_local_mineru(),
            _check_cloud_clis(),
            _check_modal(cfg),
            _check_api_keys(cfg),
        ]
    )
    if check_network:
        checks.append(_check_network_connectivity(cfg))

    errors = sum(1 for c in checks if c.status == "error")
    warnings = sum(1 for c in checks if c.status == "warn")

    platform_info = {
        "os": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "stdout_encoding": getattr(sys.stdout, "encoding", None),
        "config_path": str(cfg.config_path) if cfg.config_path else None,
        "env_files": [str(p) for p in cfg.env_files],
    }

    return DoctorReport(
        checks=checks,
        ok=(errors == 0),
        warnings=warnings,
        errors=errors,
        platform_info=platform_info,
    )


__all__ = [
    "MIN_RECOMMENDED_VRAM_MIB",
    "DiagnosticCheck",
    "DoctorReport",
    "discover_js_runtime",
    "get_default_katex_dir",
    "is_katex_installed",
    "install_katex_cache",
    "probe_gpu_vram",
    "run_doctor",
]
