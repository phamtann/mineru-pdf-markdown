"""Unified application configuration with precedence: CLI > env > mineru-md.toml > defaults."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from dotenv import dotenv_values

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

DEFAULT_MINERU_BASE_URL = "https://api.302.ai/mineru/api/v4"
MINERU_NET_BASE_URL = "https://mineru.net/api/v4"
DEFAULT_CONFIG_FILENAME = "mineru-md.toml"
VALID_BACKENDS: Tuple[str, ...] = ("cloud", "local", "colab", "modal")


def _repo_root() -> Optional[Path]:
    """Locate the repository root relative to this module (editable checkouts only)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return None


def _parse_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def _parse_int(val: Any, default: Optional[int]) -> Optional[int]:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _parse_float(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_optional_positive_int(val: Any) -> Optional[int]:
    v = _parse_int(val, None)
    if v is None or v <= 0:
        return None
    return v


def _load_toml_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    if tomllib is None:
        raise RuntimeError(
            f"Found config file {path}, but tomllib/tomli is unavailable on Python <3.11. "
            "Install 'tomli' or upgrade to Python 3.11+."
        )
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return data if isinstance(data, dict) else {}


def _redact(value: Optional[str]) -> str:
    if not value:
        return ""
    if len(value) <= 6:
        return "***"
    return f"{value[:3]}***({len(value)} chars)"


@dataclass
class MinerUConfig:
    backend: str = "cloud"
    api_key: str = ""
    base_url: str = DEFAULT_MINERU_BASE_URL
    model_version: str = "vlm"
    language: str = "ch"
    ocr: bool = False
    enable_formula: bool = True
    enable_table: bool = True
    pages_per_split: int = 100
    timeout: int = 1800
    poll_interval: int = 5
    max_workers: int = 4
    local_url: Optional[str] = None
    local_mode: str = "standard"
    local_bin: Optional[str] = None


@dataclass
class LLMConfig:
    provider: str = "deepseek"
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    max_chars: int = 20000
    workers: Optional[int] = None
    rpm: Optional[int] = None
    thinking_level: Optional[str] = None
    gemini_thinking_level: Optional[str] = None
    target_lang: str = "Vietnamese"
    glossary: Optional[str] = None
    deepseek_api_key: str = ""
    gemini_api_key: str = ""
    qwen_api_key: str = ""
    glm_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: Optional[str] = None
    openai_model: Optional[str] = None
    provider_api_keys: Dict[str, str] = field(default_factory=dict)
    provider_base_urls: Dict[str, str] = field(default_factory=dict)
    provider_models: Dict[str, str] = field(default_factory=dict)


@dataclass
class HtmlConfig:
    katex_dir: Optional[str] = None
    offline_strict: bool = False
    js_runtime: Optional[str] = None
    theme_default: str = "dark"


@dataclass
class ModalConfig:
    token_id: str = field(default="", repr=False)
    token_secret: str = field(default="", repr=False)
    profile: Optional[str] = None
    app_name: str = "mineru-pdf-markdown"
    function_name: str = "parse_pdf_part"
    tier: str = "standard"
    pages_per_split: int = 64
    max_parallel: int = 4


@dataclass
class ModelsConfig:
    translate_backend: str = "antigravity"
    antigravity_translate_model: str = "gemini-4-hydrogen-medium"
    antigravity_polish_model: str = "gemini-4-neon-high"
    antigravity_context_window_tokens: int = 512_000
    antigravity_max_worker_chars: int = 60_000
    antigravity_max_chunk_chars: int = 20_000
    antigravity_max_parallel_workers: int = 4
    custom_providers: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class AppConfig:
    mineru: MinerUConfig = field(default_factory=MinerUConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    html: HtmlConfig = field(default_factory=HtmlConfig)
    modal: ModalConfig = field(default_factory=ModalConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    config_path: Optional[Path] = None
    env_files: List[Path] = field(default_factory=list)
    _cli_llm_api_key: Optional[str] = field(default=None, repr=False, compare=False)
    _cli_llm_base_url: Optional[str] = field(default=None, repr=False, compare=False)
    _cli_llm_model: Optional[str] = field(default=None, repr=False, compare=False)

    @classmethod
    def load(
        cls,
        config_file: Optional[Path] = None,
        cli_overrides: Optional[Dict[str, Any]] = None,
        env: Optional[Mapping[str, str]] = None,
        load_dotenv_files: bool = True,
        cwd: Optional[Path] = None,
    ) -> "AppConfig":
        """Load configuration with strict precedence: CLI > env > mineru-md.toml > defaults."""
        work_cwd = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
        repo = _repo_root()

        # 1) Discover & load .env files without mutating global os.environ
        # (cwd takes priority over repo root; explicit env/os.environ wins over both)
        loaded_env_files: List[Path] = []
        merged_env: Dict[str, str] = {}

        if load_dotenv_files:
            candidates: List[Path] = []
            if repo is not None:
                candidates.append(repo / ".env")
            candidates.append(work_cwd / ".env")
            # Deduplicate while preserving low->high priority order: repo_root/.env then cwd/.env
            seen: set[Path] = set()
            ordered_candidates: List[Path] = []
            for p in candidates:
                rp = p.resolve()
                if rp not in seen and rp.is_file():
                    seen.add(rp)
                    ordered_candidates.append(rp)

            for env_path in ordered_candidates:
                loaded_env_files.append(env_path)
                raw = dotenv_values(env_path)
                for k, v in raw.items():
                    if v is not None:
                        merged_env[k] = v

        source_env = env if env is not None else os.environ
        for k, v in source_env.items():
            merged_env[k] = v

        # 2) Discover & load optional mineru-md.toml
        toml_path: Optional[Path] = None
        if config_file is not None:
            toml_path = Path(config_file).expanduser().resolve()
            toml_data = _load_toml_file(toml_path)
        else:
            toml_data = {}
            toml_candidates: List[Path] = [work_cwd / DEFAULT_CONFIG_FILENAME]
            if repo is not None:
                toml_candidates.append(repo / DEFAULT_CONFIG_FILENAME)
            for candidate in toml_candidates:
                if candidate.is_file():
                    toml_path = candidate.resolve()
                    toml_data = _load_toml_file(toml_path)
                    break

        mineru_cfg = MinerUConfig()
        llm_cfg = LLMConfig()
        html_cfg = HtmlConfig()
        modal_cfg = ModalConfig()
        models_cfg = ModelsConfig()

        # 3) Apply TOML layer
        t_mineru = toml_data.get("mineru", {})
        if isinstance(t_mineru, dict):
            cls._apply_mineru_mapping(mineru_cfg, t_mineru)

        t_llm = toml_data.get("llm", {})
        if isinstance(t_llm, dict):
            cls._apply_llm_mapping(llm_cfg, t_llm)

        t_html = toml_data.get("html", {})
        if isinstance(t_html, dict):
            cls._apply_html_mapping(html_cfg, t_html)

        t_modal = toml_data.get("modal", {})
        if isinstance(t_modal, dict):
            cls._apply_modal_mapping(modal_cfg, t_modal)

        t_models = toml_data.get("models", {})
        if isinstance(t_models, dict):
            cls._apply_models_mapping(models_cfg, t_models)

        # Register declarative [models.providers.<name>] entries BEFORE _apply_env
        # so custom provider API key / base_url / model env vars are resolved automatically.
        if models_cfg.custom_providers:
            from mineru_md.llm.registry import register_custom_providers_from_config

            register_custom_providers_from_config(
                cls(
                    mineru=mineru_cfg,
                    llm=llm_cfg,
                    html=html_cfg,
                    modal=modal_cfg,
                    models=models_cfg,
                )
            )

        # 4) Apply Environment layer (overrides TOML)
        cls._apply_env(mineru_cfg, llm_cfg, html_cfg, merged_env, modal_cfg, models_cfg)

        # 5) Apply CLI overrides (highest priority)
        cli_llm_api_key: Optional[str] = None
        cli_llm_base_url: Optional[str] = None
        cli_llm_model: Optional[str] = None
        if cli_overrides:
            cli_llm_api_key, cli_llm_base_url, cli_llm_model = cls._apply_cli_overrides(
                mineru_cfg, llm_cfg, html_cfg, cli_overrides, modal_cfg, models_cfg
            )

        cfg_obj = cls(
            mineru=mineru_cfg,
            llm=llm_cfg,
            html=html_cfg,
            modal=modal_cfg,
            models=models_cfg,
            config_path=toml_path,
            env_files=loaded_env_files,
            _cli_llm_api_key=cli_llm_api_key,
            _cli_llm_base_url=cli_llm_base_url,
            _cli_llm_model=cli_llm_model,
        )
        if models_cfg.custom_providers:
            from mineru_md.llm.registry import register_custom_providers_from_config

            register_custom_providers_from_config(cfg_obj)
        return cfg_obj

    @staticmethod
    def _apply_mineru_mapping(cfg: MinerUConfig, data: Mapping[str, Any]) -> None:
        if data.get("backend"):
            cfg.backend = str(data["backend"]).strip().lower()
        if data.get("api_key") is not None:
            cfg.api_key = str(data["api_key"])
        if data.get("base_url"):
            cfg.base_url = str(data["base_url"]).rstrip("/")
        if data.get("model_version"):
            cfg.model_version = str(data["model_version"])
        if data.get("language"):
            cfg.language = str(data["language"])
        if "ocr" in data and data["ocr"] is not None:
            cfg.ocr = _parse_bool(data["ocr"], cfg.ocr)
        if "enable_formula" in data and data["enable_formula"] is not None:
            cfg.enable_formula = _parse_bool(data["enable_formula"], cfg.enable_formula)
        if "enable_table" in data and data["enable_table"] is not None:
            cfg.enable_table = _parse_bool(data["enable_table"], cfg.enable_table)
        if data.get("pages_per_split") is not None:
            v = _parse_int(data["pages_per_split"], cfg.pages_per_split)
            if v is not None and v >= 1:
                cfg.pages_per_split = v
        if data.get("timeout") is not None:
            v = _parse_int(data["timeout"], cfg.timeout)
            if v is not None and v >= 1:
                cfg.timeout = v
        if data.get("poll_interval") is not None:
            v = _parse_int(data["poll_interval"], cfg.poll_interval)
            if v is not None and v >= 1:
                cfg.poll_interval = v
        if data.get("max_workers") is not None:
            v = _parse_int(data["max_workers"], cfg.max_workers)
            if v is not None and v >= 1:
                cfg.max_workers = v
        if data.get("local_url"):
            cfg.local_url = str(data["local_url"]).rstrip("/")
        if data.get("local_mode"):
            cfg.local_mode = str(data["local_mode"]).strip().lower()
        if data.get("local_bin"):
            cfg.local_bin = str(data["local_bin"])

    @staticmethod
    def _apply_llm_mapping(cfg: LLMConfig, data: Mapping[str, Any]) -> None:
        if data.get("provider"):
            cfg.provider = str(data["provider"]).strip().lower()
        if data.get("model"):
            cfg.model = str(data["model"])
        if data.get("api_key"):
            cfg.api_key = str(data["api_key"])
        if data.get("base_url"):
            cfg.base_url = str(data["base_url"]).rstrip("/")
        if data.get("temperature") is not None:
            cfg.temperature = _parse_float(data["temperature"], cfg.temperature)
        if "max_tokens" in data and data["max_tokens"] is not None:
            cfg.max_tokens = _parse_optional_positive_int(data["max_tokens"])
        if data.get("max_chars") is not None:
            v = _parse_int(data["max_chars"], cfg.max_chars)
            if v is not None and v >= 1:
                cfg.max_chars = v
        if data.get("workers") is not None:
            v = _parse_int(data["workers"], cfg.workers)
            if v is not None and v >= 1:
                cfg.workers = v
        if "rpm" in data and data["rpm"] is not None:
            cfg.rpm = _parse_optional_positive_int(data["rpm"])
        if data.get("thinking_level"):
            cfg.thinking_level = str(data["thinking_level"]).strip().lower()
        if data.get("target_lang"):
            cfg.target_lang = str(data["target_lang"])
        if data.get("glossary"):
            cfg.glossary = str(data["glossary"])

    @staticmethod
    def _apply_html_mapping(cfg: HtmlConfig, data: Mapping[str, Any]) -> None:
        if data.get("katex_dir"):
            cfg.katex_dir = str(data["katex_dir"])
        if "offline_strict" in data and data["offline_strict"] is not None:
            cfg.offline_strict = _parse_bool(data["offline_strict"], cfg.offline_strict)
        if data.get("js_runtime"):
            cfg.js_runtime = str(data["js_runtime"])
        theme_val = data.get("theme_default") or data.get("theme")
        if theme_val:
            norm_theme = str(theme_val).strip().lower()
            if norm_theme in ("dark", "light"):
                cfg.theme_default = norm_theme

    @staticmethod
    def _apply_modal_mapping(cfg: ModalConfig, data: Mapping[str, Any]) -> None:
        if data.get("token_id") is not None:
            cfg.token_id = str(data["token_id"]).strip()
        if data.get("token_secret") is not None:
            cfg.token_secret = str(data["token_secret"]).strip()
        if data.get("profile") is not None:
            prof = str(data["profile"]).strip()
            cfg.profile = prof or None
        if data.get("app_name"):
            cfg.app_name = str(data["app_name"]).strip()
        if data.get("function_name"):
            cfg.function_name = str(data["function_name"]).strip()
        if data.get("tier"):
            cfg.tier = str(data["tier"]).strip().lower()
        if data.get("pages_per_split") is not None:
            v = _parse_int(data["pages_per_split"], cfg.pages_per_split)
            if v is not None and v >= 1:
                cfg.pages_per_split = v
        if data.get("max_parallel") is not None:
            v = _parse_int(data["max_parallel"], cfg.max_parallel)
            if v is not None and v >= 1:
                cfg.max_parallel = v

    @staticmethod
    def _apply_models_mapping(cfg: ModelsConfig, data: Mapping[str, Any]) -> None:
        if data.get("translate_backend"):
            cfg.translate_backend = str(data["translate_backend"]).strip().lower()
        if data.get("antigravity_translate_model"):
            cfg.antigravity_translate_model = str(data["antigravity_translate_model"]).strip()
        if data.get("antigravity_polish_model"):
            cfg.antigravity_polish_model = str(data["antigravity_polish_model"]).strip()
        if data.get("antigravity_context_window_tokens") is not None:
            v = _parse_int(data["antigravity_context_window_tokens"], cfg.antigravity_context_window_tokens)
            if v is not None and v >= 1:
                cfg.antigravity_context_window_tokens = v
        if data.get("antigravity_max_worker_chars") is not None:
            v = _parse_int(data["antigravity_max_worker_chars"], cfg.antigravity_max_worker_chars)
            if v is not None and v >= 1:
                cfg.antigravity_max_worker_chars = v
        if data.get("antigravity_max_chunk_chars") is not None:
            v = _parse_int(data["antigravity_max_chunk_chars"], cfg.antigravity_max_chunk_chars)
            if v is not None and v >= 1:
                cfg.antigravity_max_chunk_chars = v
        if data.get("antigravity_max_parallel_workers") is not None:
            v = _parse_int(data["antigravity_max_parallel_workers"], cfg.antigravity_max_parallel_workers)
            if v is not None and v >= 1:
                cfg.antigravity_max_parallel_workers = v

        # Nested [models.antigravity] section
        t_ag = data.get("antigravity")
        if isinstance(t_ag, Mapping):
            t_mod = t_ag.get("translate_model") or t_ag.get("antigravity_translate_model")
            if t_mod:
                cfg.antigravity_translate_model = str(t_mod).strip()
            p_mod = t_ag.get("polish_model") or t_ag.get("antigravity_polish_model")
            if p_mod:
                cfg.antigravity_polish_model = str(p_mod).strip()
            ctx = (
                t_ag.get("context_window_tokens")
                if t_ag.get("context_window_tokens") is not None
                else t_ag.get("context_tokens")
            )
            if ctx is not None:
                v = _parse_int(ctx, cfg.antigravity_context_window_tokens)
                if v is not None and v >= 1:
                    cfg.antigravity_context_window_tokens = v
            if t_ag.get("max_worker_chars") is not None:
                v = _parse_int(t_ag["max_worker_chars"], cfg.antigravity_max_worker_chars)
                if v is not None and v >= 1:
                    cfg.antigravity_max_worker_chars = v
            if t_ag.get("max_chunk_chars") is not None:
                v = _parse_int(t_ag["max_chunk_chars"], cfg.antigravity_max_chunk_chars)
                if v is not None and v >= 1:
                    cfg.antigravity_max_chunk_chars = v
            par = (
                t_ag.get("max_parallel_workers")
                if t_ag.get("max_parallel_workers") is not None
                else t_ag.get("max_parallel")
            )
            if par is not None:
                v = _parse_int(par, cfg.antigravity_max_parallel_workers)
                if v is not None and v >= 1:
                    cfg.antigravity_max_parallel_workers = v

        # Nested [models.providers.<name>] or custom_providers mapping
        for prov_container_key in ("providers", "custom_providers"):
            t_provs = data.get(prov_container_key)
            if isinstance(t_provs, Mapping):
                for prov_name, prov_spec in t_provs.items():
                    if isinstance(prov_spec, Mapping):
                        norm = str(prov_name).strip().lower()
                        if norm:
                            cfg.custom_providers[norm] = dict(prov_spec)

    @staticmethod
    def _apply_env(
        mineru_cfg: MinerUConfig,
        llm_cfg: LLMConfig,
        html_cfg: HtmlConfig,
        env: Mapping[str, str],
        modal_cfg: Optional[ModalConfig] = None,
        models_cfg: Optional[ModelsConfig] = None,
    ) -> None:
        # MinerU env vars
        if env.get("MINERU_BACKEND"):
            mineru_cfg.backend = env["MINERU_BACKEND"].strip().lower()
        if env.get("MINERU_API_KEY"):
            mineru_cfg.api_key = env["MINERU_API_KEY"].strip()
        if env.get("MINERU_BASE_URL"):
            mineru_cfg.base_url = env["MINERU_BASE_URL"].strip().rstrip("/")
        if env.get("MINERU_MODEL_VERSION"):
            mineru_cfg.model_version = env["MINERU_MODEL_VERSION"].strip()
        if env.get("MINERU_LANGUAGE"):
            mineru_cfg.language = env["MINERU_LANGUAGE"].strip()
        if env.get("MINERU_LOCAL_URL"):
            mineru_cfg.local_url = env["MINERU_LOCAL_URL"].strip().rstrip("/")
        if env.get("MINERU_LOCAL_MODE"):
            mineru_cfg.local_mode = env["MINERU_LOCAL_MODE"].strip().lower()
        if env.get("MINERU_LOCAL_BIN"):
            mineru_cfg.local_bin = env["MINERU_LOCAL_BIN"].strip()

        # Data-driven provider-specific env vars from PROVIDER_PRESETS
        # (loads all api_key_envs, base_url_envs, model_envs — including GOOGLE_API_KEY,
        # DEEPSEEK_MODEL, GEMINI_MODEL, GEMINI_LITE_MODEL, QWEN_MODEL, GLM_MODEL, etc.)
        from mineru_md.llm.presets import PROVIDER_PRESETS

        for prov_name, preset in PROVIDER_PRESETS.items():
            for env_name in preset.api_key_envs:
                val = env.get(env_name, "").strip()
                if val:
                    llm_cfg.provider_api_keys[prov_name] = val
                    break
            for env_name in preset.base_url_envs:
                val = env.get(env_name, "").strip().rstrip("/")
                if val:
                    llm_cfg.provider_base_urls[prov_name] = val
                    break
            for env_name in preset.model_envs:
                val = env.get(env_name, "").strip()
                if val:
                    llm_cfg.provider_models[prov_name] = val
                    break

        # Backward-compatible provider-specific fields
        llm_cfg.deepseek_api_key = llm_cfg.provider_api_keys.get("deepseek", "")
        llm_cfg.gemini_api_key = llm_cfg.provider_api_keys.get("gemini", "")
        llm_cfg.qwen_api_key = llm_cfg.provider_api_keys.get("qwen", "")
        llm_cfg.glm_api_key = llm_cfg.provider_api_keys.get("glm", "")
        llm_cfg.openai_api_key = env.get("OPENAI_API_KEY", "").strip()
        llm_cfg.openai_base_url = env.get("OPENAI_BASE_URL", "").strip().rstrip("/") or None
        llm_cfg.openai_model = env.get("OPENAI_MODEL", "").strip() or None

        # Generic LLM env vars
        if env.get("LLM_PROVIDER"):
            llm_cfg.provider = env["LLM_PROVIDER"].strip().lower()
        if env.get("LLM_MODEL"):
            llm_cfg.model = env["LLM_MODEL"].strip()
        if env.get("LLM_API_KEY"):
            llm_cfg.api_key = env["LLM_API_KEY"].strip()
        if env.get("LLM_BASE_URL"):
            llm_cfg.base_url = env["LLM_BASE_URL"].strip().rstrip("/")
        if env.get("LLM_TEMPERATURE"):
            llm_cfg.temperature = _parse_float(env["LLM_TEMPERATURE"], llm_cfg.temperature)
        if env.get("LLM_MAX_TOKENS"):
            llm_cfg.max_tokens = _parse_optional_positive_int(env["LLM_MAX_TOKENS"])
        elif env.get("OPENAI_MAX_TOKENS") and llm_cfg.max_tokens is None:
            llm_cfg.max_tokens = _parse_optional_positive_int(env["OPENAI_MAX_TOKENS"])
        if env.get("LLM_MAX_CHARS"):
            v = _parse_int(env["LLM_MAX_CHARS"], llm_cfg.max_chars)
            if v is not None and v >= 1:
                llm_cfg.max_chars = v
        if env.get("LLM_WORKERS"):
            v = _parse_int(env["LLM_WORKERS"], llm_cfg.workers)
            if v is not None and v >= 1:
                llm_cfg.workers = v
        if env.get("LLM_RPM"):
            llm_cfg.rpm = _parse_optional_positive_int(env["LLM_RPM"])
        if env.get("GEMINI_THINKING_LEVEL"):
            llm_cfg.gemini_thinking_level = env["GEMINI_THINKING_LEVEL"].strip().lower()
        if env.get("LLM_THINKING_LEVEL"):
            llm_cfg.thinking_level = env["LLM_THINKING_LEVEL"].strip().lower()
        if env.get("LLM_TARGET_LANG"):
            llm_cfg.target_lang = env["LLM_TARGET_LANG"].strip()
        if env.get("LLM_GLOSSARY"):
            llm_cfg.glossary = env["LLM_GLOSSARY"].strip()

        # HTML / KaTeX env vars
        if env.get("MINERU_KATEX_DIR"):
            html_cfg.katex_dir = env["MINERU_KATEX_DIR"].strip()
        if env.get("MINERU_OFFLINE_STRICT"):
            html_cfg.offline_strict = _parse_bool(
                env["MINERU_OFFLINE_STRICT"], html_cfg.offline_strict
            )
        if env.get("MINERU_JS_RUNTIME"):
            html_cfg.js_runtime = env["MINERU_JS_RUNTIME"].strip()
        if env.get("MINERU_HTML_THEME"):
            norm_theme = env["MINERU_HTML_THEME"].strip().lower()
            if norm_theme in ("dark", "light"):
                html_cfg.theme_default = norm_theme

        # Modal Serverless L4 env vars (loaded without mutating global os.environ)
        if modal_cfg is not None:
            if env.get("MODAL_TOKEN_ID"):
                modal_cfg.token_id = env["MODAL_TOKEN_ID"].strip()
            if env.get("MODAL_TOKEN_SECRET"):
                modal_cfg.token_secret = env["MODAL_TOKEN_SECRET"].strip()
            if env.get("MODAL_PROFILE"):
                modal_cfg.profile = env["MODAL_PROFILE"].strip() or None
            if env.get("MODAL_APP_NAME"):
                modal_cfg.app_name = env["MODAL_APP_NAME"].strip()
            if env.get("MODAL_FUNCTION_NAME"):
                modal_cfg.function_name = env["MODAL_FUNCTION_NAME"].strip()
            if env.get("MODAL_TIER"):
                modal_cfg.tier = env["MODAL_TIER"].strip().lower()
            if env.get("MODAL_PAGES_PER_SPLIT"):
                v = _parse_int(env["MODAL_PAGES_PER_SPLIT"], modal_cfg.pages_per_split)
                if v is not None and v >= 1:
                    modal_cfg.pages_per_split = v
            if env.get("MODAL_MAX_PARALLEL"):
                v = _parse_int(env["MODAL_MAX_PARALLEL"], modal_cfg.max_parallel)
                if v is not None and v >= 1:
                    modal_cfg.max_parallel = v

        # Modular ModelsConfig env vars
        if models_cfg is not None:
            if env.get("MINERU_TRANSLATE_BACKEND"):
                models_cfg.translate_backend = env["MINERU_TRANSLATE_BACKEND"].strip().lower()
            if env.get("MINERU_ANTIGRAVITY_TRANSLATE_MODEL"):
                models_cfg.antigravity_translate_model = env[
                    "MINERU_ANTIGRAVITY_TRANSLATE_MODEL"
                ].strip()
            if env.get("MINERU_ANTIGRAVITY_POLISH_MODEL"):
                models_cfg.antigravity_polish_model = env[
                    "MINERU_ANTIGRAVITY_POLISH_MODEL"
                ].strip()
            if env.get("MINERU_ANTIGRAVITY_CONTEXT_TOKENS"):
                v = _parse_int(
                    env["MINERU_ANTIGRAVITY_CONTEXT_TOKENS"],
                    models_cfg.antigravity_context_window_tokens,
                )
                if v is not None and v >= 1:
                    models_cfg.antigravity_context_window_tokens = v
            if env.get("MINERU_ANTIGRAVITY_MAX_WORKER_CHARS"):
                v = _parse_int(
                    env["MINERU_ANTIGRAVITY_MAX_WORKER_CHARS"],
                    models_cfg.antigravity_max_worker_chars,
                )
                if v is not None and v >= 1:
                    models_cfg.antigravity_max_worker_chars = v
            if env.get("MINERU_ANTIGRAVITY_MAX_CHUNK_CHARS"):
                v = _parse_int(
                    env["MINERU_ANTIGRAVITY_MAX_CHUNK_CHARS"],
                    models_cfg.antigravity_max_chunk_chars,
                )
                if v is not None and v >= 1:
                    models_cfg.antigravity_max_chunk_chars = v
            if env.get("MINERU_ANTIGRAVITY_MAX_PARALLEL"):
                v = _parse_int(
                    env["MINERU_ANTIGRAVITY_MAX_PARALLEL"],
                    models_cfg.antigravity_max_parallel_workers,
                )
                if v is not None and v >= 1:
                    models_cfg.antigravity_max_parallel_workers = v

    @classmethod
    def _apply_cli_overrides(
        cls,
        mineru_cfg: MinerUConfig,
        llm_cfg: LLMConfig,
        html_cfg: HtmlConfig,
        overrides: Mapping[str, Any],
        modal_cfg: Optional[ModalConfig] = None,
        models_cfg: Optional[ModelsConfig] = None,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        cli_llm_api_key: Optional[str] = None
        cli_llm_base_url: Optional[str] = None
        cli_llm_model: Optional[str] = None
        # Support nested section dicts
        if isinstance(overrides.get("mineru"), Mapping):
            cls._apply_mineru_mapping(mineru_cfg, overrides["mineru"])
        if isinstance(overrides.get("llm"), Mapping):
            cls._apply_llm_mapping(llm_cfg, overrides["llm"])
            if overrides["llm"].get("api_key"):
                cli_llm_api_key = str(overrides["llm"]["api_key"])
            if overrides["llm"].get("base_url"):
                cli_llm_base_url = str(overrides["llm"]["base_url"]).rstrip("/")
            if overrides["llm"].get("model"):
                cli_llm_model = str(overrides["llm"]["model"])
        if isinstance(overrides.get("html"), Mapping):
            cls._apply_html_mapping(html_cfg, overrides["html"])
        if modal_cfg is not None and isinstance(overrides.get("modal"), Mapping):
            cls._apply_modal_mapping(modal_cfg, overrides["modal"])
        if models_cfg is not None and isinstance(overrides.get("models"), Mapping):
            cls._apply_models_mapping(models_cfg, overrides["models"])

        # Also support convenient flat CLI keys
        flat_mineru_keys = {
            "backend",
            "api_key",
            "base_url",
            "model_version",
            "language",
            "ocr",
            "enable_formula",
            "enable_table",
            "pages_per_split",
            "timeout",
            "poll_interval",
            "max_workers",
            "local_url",
            "local_mode",
            "local_bin",
        }
        flat_mineru = {
            k: v for k, v in overrides.items() if k in flat_mineru_keys and v is not None
        }
        if flat_mineru:
            cls._apply_mineru_mapping(mineru_cfg, flat_mineru)

        flat_llm_keys = {
            "provider",
            "model",
            "temperature",
            "max_tokens",
            "max_chars",
            "workers",
            "rpm",
            "thinking_level",
            "target_lang",
            "glossary",
        }
        flat_llm = {k: v for k, v in overrides.items() if k in flat_llm_keys and v is not None}
        if overrides.get("model"):
            cli_llm_model = str(overrides["model"])
        if overrides.get("llm_api_key"):
            flat_llm["api_key"] = str(overrides["llm_api_key"])
            cli_llm_api_key = str(overrides["llm_api_key"])
        if overrides.get("llm_base_url"):
            flat_llm["base_url"] = overrides["llm_base_url"]
            cli_llm_base_url = str(overrides["llm_base_url"]).rstrip("/")
        if overrides.get("openai_key"):
            llm_cfg.openai_api_key = str(overrides["openai_key"])
            flat_llm.setdefault("api_key", str(overrides["openai_key"]))
            if not cli_llm_api_key:
                cli_llm_api_key = str(overrides["openai_key"])
        if overrides.get("openai_base_url"):
            llm_cfg.openai_base_url = str(overrides["openai_base_url"]).rstrip("/")
            flat_llm.setdefault("base_url", llm_cfg.openai_base_url)
            if not cli_llm_base_url:
                cli_llm_base_url = llm_cfg.openai_base_url
        if flat_llm:
            cls._apply_llm_mapping(llm_cfg, flat_llm)

        flat_html_keys = {"katex_dir", "offline_strict", "js_runtime", "theme", "theme_default"}
        flat_html = {k: v for k, v in overrides.items() if k in flat_html_keys and v is not None}
        if flat_html:
            cls._apply_html_mapping(html_cfg, flat_html)

        if modal_cfg is not None:
            flat_modal: Dict[str, Any] = {}
            if overrides.get("modal_token_id") is not None:
                flat_modal["token_id"] = overrides["modal_token_id"]
            if overrides.get("modal_token_secret") is not None:
                flat_modal["token_secret"] = overrides["modal_token_secret"]
            if overrides.get("modal_profile") is not None:
                flat_modal["profile"] = overrides["modal_profile"]
            if overrides.get("modal_app") is not None:
                flat_modal["app_name"] = overrides["modal_app"]
            if overrides.get("modal_app_name") is not None:
                flat_modal["app_name"] = overrides["modal_app_name"]
            if overrides.get("modal_function_name") is not None:
                flat_modal["function_name"] = overrides["modal_function_name"]
            if overrides.get("modal_tier") is not None:
                flat_modal["tier"] = overrides["modal_tier"]
            if overrides.get("modal_pages_per_split") is not None:
                flat_modal["pages_per_split"] = overrides["modal_pages_per_split"]
            if overrides.get("modal_max_parallel") is not None:
                flat_modal["max_parallel"] = overrides["modal_max_parallel"]
            if flat_modal:
                cls._apply_modal_mapping(modal_cfg, flat_modal)

        if models_cfg is not None:
            flat_models_keys = {
                "translate_backend",
                "antigravity_translate_model",
                "antigravity_polish_model",
                "antigravity_context_window_tokens",
                "antigravity_max_worker_chars",
                "antigravity_max_chunk_chars",
                "antigravity_max_parallel_workers",
            }
            flat_models = {
                k: v for k, v in overrides.items() if k in flat_models_keys and v is not None
            }
            if flat_models:
                cls._apply_models_mapping(models_cfg, flat_models)
        return cli_llm_api_key, cli_llm_base_url, cli_llm_model

    @staticmethod
    def _canonical_provider(provider: str) -> str:
        prov = (provider or "deepseek").strip().lower()
        try:
            from mineru_md.llm.presets import get_preset

            return get_preset(prov).name
        except Exception:
            return prov

    def resolve_llm_api_key(self, provider: Optional[str] = None) -> str:
        """Resolve the API key for a given LLM provider.

        Precedence:
        1. Explicit CLI ``--api-key`` / ``--openai-key`` override
        2. Provider-specific env var (``DEEPSEEK_API_KEY``, ``GEMINI_API_KEY``/``GOOGLE_API_KEY``, etc.)
        3. Generic ``LLM_API_KEY`` fallback (and ``OPENAI_API_KEY`` ONLY for ``custom``)
        """
        prov = (provider or self.llm.provider or "deepseek").strip().lower()
        if self._cli_llm_api_key:
            return self._cli_llm_api_key
        canonical = self._canonical_provider(prov)
        if canonical == "custom":
            return (
                self.llm.provider_api_keys.get("custom", "")
                or self.llm.api_key
                or self.llm.openai_api_key
                or ""
            )
        legacy_attr_map = {
            "deepseek": self.llm.deepseek_api_key,
            "gemini": self.llm.gemini_api_key,
            "gemini-lite": self.llm.gemini_api_key,
            "qwen": self.llm.qwen_api_key,
            "glm": self.llm.glm_api_key,
        }
        return (
            legacy_attr_map.get(canonical, "")
            or self.llm.provider_api_keys.get(canonical, "")
            or self.llm.api_key
            or ""
        )

    def resolve_thinking_level(self, provider: Optional[str] = None) -> Optional[str]:
        """Resolve thinking_level scoped strictly to providers that support it (e.g. Gemini)."""
        prov = (provider or self.llm.provider or "deepseek").strip().lower()
        try:
            from mineru_md.llm.presets import get_preset

            if get_preset(prov).supports_thinking_level:
                return self.llm.thinking_level or self.llm.gemini_thinking_level
            return None
        except Exception:
            if prov in ("gemini", "gemini-lite"):
                return self.llm.thinking_level or self.llm.gemini_thinking_level
            return None

    def resolve_llm_workers(self, provider: Optional[str] = None) -> int:
        """Return configured worker count, deferring to ProviderPreset.default_workers when unset."""
        if self.llm.workers is not None:
            return self.llm.workers
        prov = (provider or self.llm.provider or "deepseek").strip().lower()
        try:
            from mineru_md.llm.presets import get_preset

            return get_preset(prov).default_workers
        except Exception:
            return 6

    def resolve_llm_endpoint(
        self, provider: Optional[str] = None
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """Return ``(api_key, base_url, model)`` resolved from config for the provider."""
        prov = (provider or self.llm.provider or "deepseek").strip().lower()
        canonical = self._canonical_provider(prov)
        api_key = self.resolve_llm_api_key(prov)
        if canonical == "custom":
            base_url = (
                self._cli_llm_base_url
                or self.llm.provider_base_urls.get("custom")
                or self.llm.base_url
                or self.llm.openai_base_url
            )
            model = (
                self._cli_llm_model
                or self.llm.provider_models.get("custom")
                or self.llm.model
                or self.llm.openai_model
            )
        else:
            base_url = (
                self._cli_llm_base_url
                or self.llm.provider_base_urls.get(canonical)
                or self.llm.base_url
            )
            model = (
                self._cli_llm_model
                or self.llm.provider_models.get(canonical)
                or self.llm.model
            )
        return api_key, base_url, model

    def to_dict(self, redact_secrets: bool = True) -> Dict[str, Any]:
        """Serialize configuration to a plain dict, optionally redacting API keys."""
        data = {
            "mineru": asdict(self.mineru),
            "llm": asdict(self.llm),
            "html": asdict(self.html),
            "modal": asdict(self.modal),
            "models": asdict(self.models),
            "config_path": str(self.config_path) if self.config_path else None,
            "env_files": [str(p) for p in self.env_files],
        }
        if redact_secrets:
            data["mineru"]["api_key"] = _redact(data["mineru"]["api_key"])
            data["modal"]["token_id"] = _redact(data["modal"].get("token_id"))
            data["modal"]["token_secret"] = _redact(data["modal"].get("token_secret"))
            custom_provs = data["models"].get("custom_providers")
            if isinstance(custom_provs, dict):
                for _pname, pspec in custom_provs.items():
                    if isinstance(pspec, dict) and pspec.get("api_key"):
                        pspec["api_key"] = _redact(str(pspec["api_key"]))
            for secret_field in (
                "api_key",
                "deepseek_api_key",
                "gemini_api_key",
                "qwen_api_key",
                "glm_api_key",
                "openai_api_key",
            ):
                data["llm"][secret_field] = _redact(data["llm"].get(secret_field))
            prov_keys = data["llm"].get("provider_api_keys")
            if isinstance(prov_keys, dict):
                data["llm"]["provider_api_keys"] = {
                    k: _redact(v) for k, v in prov_keys.items()
                }
        return data


__all__ = [
    "DEFAULT_MINERU_BASE_URL",
    "MINERU_NET_BASE_URL",
    "DEFAULT_CONFIG_FILENAME",
    "VALID_BACKENDS",
    "MinerUConfig",
    "LLMConfig",
    "HtmlConfig",
    "ModalConfig",
    "ModelsConfig",
    "AppConfig",
]
