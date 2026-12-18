"""Unit tests for Stage 2 LLM transport, presets, checkpointing, chunker, glossary, and translation engine."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

from mineru_md.llm import (
    DEFAULT_PROVIDER,
    MAX_WORKERS,
    PROVIDER_PRESETS,
    ChatResponse,
    CheckpointStore,
    LLMAuthError,
    LLMBudgetExceededError,
    LLMCancelledError,
    LLMClient,
    LLMContextLengthError,
    LLMError,
    LLMRateLimitError,
    TokenBucketRateLimiter,
    build_salt,
    get_preset,
    is_vietnamese_lang,
    resolve_provider_settings,
)
from mineru_md.polish.llm_polish import (
    LLMPolishOptions,
    build_semantic_polish_system_prompt,
    clean_before_toc,
    llm_polish_markdown,
    validate_chunk_preservation,
)
from mineru_md.translate import (
    BUILTIN_DOMAINS,
    PROMPT_VERSION,
    Glossary,
    TranslateOptions,
    build_translate_system_prompt,
    estimate_translation,
    split_markdown_chunks,
    strip_outer_fence,
    translate_markdown,
    validate_chunk_translation,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _ok_json_response(
    content: str,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 120,
    model: str = "deepseek-v4.1-flash-1214",
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        },
    )


# --------------------------------------------------------------------------- #
# 1. Provider Presets
# --------------------------------------------------------------------------- #
class TestProviderPresets:
    def test_default_provider_is_deepseek(self) -> None:
        assert DEFAULT_PROVIDER == "deepseek"
        ds = get_preset()
        assert ds.name == "deepseek"
        assert ds.default_model == "deepseek-flash"
        assert "deepseek-chat" in ds.aliases
        assert "deepseek-v4.1-flash-1214" in ds.aliases
        assert ds.resolve_model(override="deepseek-v4.1-flash-1214") == "deepseek-flash"
        assert ds.base_url == "https://api.deepseek.com/v1"
        assert ds.default_temperature == 0.2
        assert ds.default_workers == 8
        assert ds.max_output_tokens == 65536
        assert ds.input_cost_per_1m == pytest.approx(0.30)
        assert ds.output_cost_per_1m == pytest.approx(1.20)

    def test_all_required_presets_present_and_neutral(self) -> None:
        for name in ("deepseek", "gemini", "gemini-lite", "qwen", "glm", "custom"):
            assert name in PROVIDER_PRESETS

        gem = PROVIDER_PRESETS["gemini"]
        assert gem.default_model == "gemini-4-hydrogen"
        assert gem.supports_thinking_level is True
        assert gem.default_thinking_level == "low"
        assert set(gem.thinking_levels) == {"minimal", "low", "medium", "high"}
        assert gem.input_cost_per_1m == pytest.approx(1.50)
        assert gem.output_cost_per_1m == pytest.approx(7.50)

        gem_lite = PROVIDER_PRESETS["gemini-lite"]
        assert gem_lite.default_model == "gemini-3.1-flash-lite"
        assert gem_lite.default_thinking_level == "low"
        assert gem_lite.input_cost_per_1m == pytest.approx(0.20)
        assert gem_lite.output_cost_per_1m == pytest.approx(1.00)

        qwen = PROVIDER_PRESETS["qwen"]
        assert qwen.default_model == "qwen3.8-flash"
        assert "QWEN_API_KEY" in qwen.api_key_envs
        assert "DASHSCOPE_API_KEY" in qwen.api_key_envs

        glm = PROVIDER_PRESETS["glm"]
        assert glm.default_model == "glm-5.3-flash"
        assert "GLM_API_KEY" in glm.api_key_envs
        assert "ZHIPU_API_KEY" in glm.api_key_envs

    def test_custom_preset_env_precedence_and_legacy_openai_fallback(self) -> None:
        legacy_env = {
            "OPENAI_API_KEY": "sk-legacy",
            "OPENAI_BASE_URL": "https://legacy.example/v1/",
            "OPENAI_MODEL": "legacy-model",
        }
        cfg = resolve_provider_settings("custom", env=legacy_env)
        assert cfg.api_key == "sk-legacy"
        assert cfg.base_url == "https://legacy.example/v1"
        assert cfg.model == "legacy-model"

        modern_env = {
            **legacy_env,
            "LLM_API_KEY": "sk-modern",
            "LLM_BASE_URL": "https://modern.example/v1",
            "LLM_MODEL": "modern-model",
        }
        cfg2 = resolve_provider_settings("custom", env=modern_env)
        assert cfg2.api_key == "sk-modern"
        assert cfg2.base_url == "https://modern.example/v1"
        assert cfg2.model == "modern-model"

    def test_invalid_provider_and_thinking_level_raise(self) -> None:
        with pytest.raises(ValueError, match="Unknown LLM provider preset"):
            get_preset("nonexistent-provider")

        with pytest.raises(ValueError, match="Invalid thinking_level"):
            resolve_provider_settings("gemini", thinking_level="ultra-turbo")

    def test_cost_estimation_math(self) -> None:
        ds = get_preset("deepseek")
        assert ds.estimate_cost(1_000_000, 1_000_000) == pytest.approx(1.50)
        assert ds.estimate_cost(500_000, 250_000) == pytest.approx(0.15 + 0.30)


# --------------------------------------------------------------------------- #
# 2. Thread-Safe LLMClient
# --------------------------------------------------------------------------- #
class TestLLMClient:
    def test_per_thread_httpx_client_isolation(self) -> None:
        transport = httpx.MockTransport(lambda req: _ok_json_response("ok"))
        client = LLMClient(
            api_key="sk-test",
            model="deepseek-v4.1-flash-1214",
            base_url="https://api.deepseek.com/v1",
            transport=transport,
        )
        seen_ids: Dict[int, int] = {}
        lock = threading.Lock()
        barrier = threading.Barrier(4)

        def worker() -> None:
            barrier.wait()
            c = client._get_thread_client()
            resp = client.chat_response("sys", "hello")
            assert resp.text == "ok"
            with lock:
                seen_ids[threading.get_ident()] = id(c)

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(worker) for _ in range(4)]
            for f in futs:
                f.result()

        assert len(seen_ids) == 4
        assert len(set(seen_ids.values())) == 4
        client.close()

    def test_thinking_level_passed_only_when_configured(self) -> None:
        captured: List[Dict[str, Any]] = []

        def handler(req: httpx.Request) -> httpx.Response:
            captured.append(json.loads(req.content.decode("utf-8")))
            return _ok_json_response("ok")

        transport = httpx.MockTransport(handler)

        # Without thinking_level -> omitted from JSON body
        c1 = LLMClient.from_preset(
            "deepseek", api_key="sk-test", transport=transport, sleep_fn=lambda _: None
        )
        c1.chat_response("sys", "user")
        assert "reasoning_effort" not in captured[-1]
        assert captured[-1]["temperature"] == pytest.approx(0.2)
        c1.close()

        # Gemini preset defaults thinking_level="low" -> included cleanly
        c2 = LLMClient.from_preset(
            "gemini", api_key="sk-test", transport=transport, sleep_fn=lambda _: None
        )
        c2.chat_response("sys", "user")
        assert captured[-1]["reasoning_effort"] == "low"
        c2.close()

    def test_retry_on_429_retry_after_and_503_and_timeout(self) -> None:
        calls = {"n": 0}
        slept: List[float] = []

        def handler(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "3.5"}, text="rate limited")
            if calls["n"] == 2:
                return httpx.Response(503, text="service unavailable")
            if calls["n"] == 3:
                raise httpx.ReadTimeout("timed out")
            return _ok_json_response("recovered", prompt_tokens=50, completion_tokens=60)

        transport = httpx.MockTransport(handler)
        with LLMClient(
            api_key="sk-test",
            model="test-model",
            base_url="https://api.example.com/v1",
            max_retries=5,
            transport=transport,
            sleep_fn=slept.append,
        ) as client:
            resp = client.chat_response("sys", "hello")
            assert resp == ChatResponse(
                text="recovered",
                finish_reason="stop",
                prompt_tokens=50,
                completion_tokens=60,
                model="deepseek-v4.1-flash-1214",
            )
            assert calls["n"] == 4
            assert len(slept) == 3
            assert slept[0] == pytest.approx(3.5)

    def test_auth_error_does_not_retry(self) -> None:
        calls = {"n": 0}

        def handler(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(401, text="invalid key")

        with LLMClient(
            api_key="bad-key",
            model="test-model",
            base_url="https://api.example.com/v1",
            max_retries=4,
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _: None,
        ) as client:
            with pytest.raises(LLMAuthError):
                client.chat_response("sys", "hello")
        assert calls["n"] == 1

    def test_rate_limit_exhausted_raises_rate_limit_error(self) -> None:
        transport = httpx.MockTransport(lambda req: httpx.Response(429, text="slow down"))
        with LLMClient(
            api_key="sk-test",
            model="test-model",
            base_url="https://api.example.com/v1",
            max_retries=2,
            transport=transport,
            sleep_fn=lambda _: None,
        ) as client:
            with pytest.raises(LLMRateLimitError):
                client.chat_response("sys", "hello")

    def test_token_bucket_rate_limiter_paces_requests(self) -> None:
        now = {"t": 0.0}
        sleeps: List[float] = []

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now["t"] += dt

        # 60 RPM => 1 req/sec, initial burst capped at min(rpm, 10) = 10; use rpm=2 -> burst 2
        limiter = TokenBucketRateLimiter(rpm=2, clock=lambda: now["t"], sleep_fn=fake_sleep)
        assert limiter.acquire() == 0.0
        assert limiter.acquire() == 0.0
        waited = limiter.acquire()
        assert waited == pytest.approx(30.0)
        assert len(sleeps) == 1


# --------------------------------------------------------------------------- #
# 3. Thread-Safe CheckpointStore
# --------------------------------------------------------------------------- #
class TestCheckpointStore:
    def test_resilient_load_skips_corrupted_lines(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "run.jsonl"
        salt = build_salt(
            op="translate",
            provider="deepseek",
            model="deepseek-v4.1-flash-1214",
            target_lang="Vietnamese",
            glossary_hash="abc123",
            prompt_v="v2.0",
        )
        store = CheckpointStore(ckpt, salt=salt)
        k1 = store.put("chunk one", "đoạn một", index=1)

        # Simulate crash leaving truncated/corrupted JSONL lines on disk
        with open(ckpt, "a", encoding="utf-8") as f:
            f.write('{"i": 2, "hash": "partial-cut-off\n')
            f.write("not json at all\n")
            f.write('{"i": 3, "hash": "missing-result"}\n')

        reloaded = CheckpointStore(ckpt, salt=salt)
        assert len(reloaded) == 1
        assert reloaded.get("chunk one") == "đoạn một"
        assert reloaded.get_by_key(k1) == "đoạn một"
        assert reloaded.skipped_corrupt_lines == 3

    def test_concurrent_checkpoint_writes_thread_safe(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "concurrent.jsonl"
        store = CheckpointStore(ckpt, salt="translate|deepseek|m|vi|g|v2")

        def write_item(i: int) -> None:
            store.put(f"chunk-{i}", f"kết-quả-{i}", index=i)

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(write_item, range(40)))

        reloaded = CheckpointStore(ckpt, salt="translate|deepseek|m|vi|g|v2")
        assert len(reloaded) == 40
        assert reloaded.skipped_corrupt_lines == 0
        for i in range(40):
            assert reloaded.get(f"chunk-{i}") == f"kết-quả-{i}"

    def test_salt_isolates_different_models_and_glossaries(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "salt.jsonl"
        s1 = build_salt(op="translate", provider="deepseek", model="m1", target_lang="vi", glossary_hash="g1", prompt_v="v2")
        s2 = build_salt(op="translate", provider="deepseek", model="m2", target_lang="vi", glossary_hash="g1", prompt_v="v2")
        s3 = build_salt(op="translate", provider="deepseek", model="m1", target_lang="vi", glossary_hash="g2", prompt_v="v2")

        store1 = CheckpointStore(ckpt, salt=s1)
        store1.put("same text", "translated-by-m1")

        assert CheckpointStore(ckpt, salt=s1).get("same text") == "translated-by-m1"
        assert CheckpointStore(ckpt, salt=s2).get("same text") is None
        assert CheckpointStore(ckpt, salt=s3).get("same text") is None


# --------------------------------------------------------------------------- #
# 4. Structure-Aware Chunker
# --------------------------------------------------------------------------- #
class TestChunker:
    def test_never_splits_inside_fenced_code_blocks(self) -> None:
        code_block = "```verilog\n" + "\n".join(f"assign w{i} = a{i} & b{i};" for i in range(30)) + "\n```"
        tilde_block = "~~~\n" + "\n".join(f"line {i} inside tilde fence" for i in range(25)) + "\n~~~"
        md = f"# Intro\n\nSome prose.\n\n{code_block}\n\nMiddle prose.\n\n{tilde_block}\n\nEnding."

        chunks = split_markdown_chunks(md, max_chars=250)
        assert len(chunks) >= 2
        for ch in chunks:
            # Every chunk must have balanced ``` and ~~~ fences
            assert ch.count("```") % 2 == 0
            assert ch.count("~~~") % 2 == 0
        assert any("assign w0" in ch and "assign w29" in ch for ch in chunks)
        assert any("line 0 inside tilde" in ch and "line 24 inside tilde" in ch for ch in chunks)

    def test_never_splits_inside_multiline_display_math(self) -> None:
        math_block = (
            "$$\n\\begin{aligned}\n"
            + "\n".join(f"t_{{pd,{i}}} &= t_{{pcq}} + t_{{setup}} + {i} \\\\" for i in range(20))
            + "\n\\end{aligned}\n$$"
        )
        md = f"## 10.1 Timing\n\nSingle line math $$E = mc^2$$ here.\n\n{math_block}\n\nAfter math paragraph."
        chunks = split_markdown_chunks(md, max_chars=200)
        assert len(chunks) >= 2
        for ch in chunks:
            assert ch.count("$$") % 2 == 0
        assert any("t_{pd,0}" in ch and "t_{pd,19}" in ch for ch in chunks)

    def test_never_splits_inside_html_table_or_details(self) -> None:
        table = "<table>\n" + "\n".join(f"<tr><td>Row {i}</td><td>Val {i}</td></tr>" for i in range(20)) + "\n</table>"
        details = "<details>\n<summary>Click</summary>\n" + "\n".join(f"Detail line {i}" for i in range(15)) + "\n</details>"
        md = f"# Section\n\nBefore table.\n\n{table}\n\nBetween.\n\n{details}\n\nAfter."

        chunks = split_markdown_chunks(md, max_chars=200)
        assert len(chunks) >= 2
        assert any("<table>" in ch and "</table>" in ch and "Row 19" in ch for ch in chunks)
        assert any("<details>" in ch and "</details>" in ch and "Detail line 14" in ch for ch in chunks)

    def test_never_splits_inside_obsidian_callout(self) -> None:
        callout = (
            "> [!example] Ví dụ 10.1\n"
            + "\n".join(f"> Line {i} of the worked example describing sequential timing." for i in range(15))
            + "\n>\n> **Lời giải:** Final line of the callout."
        )
        md = f"## 10.2 Examples\n\nIntro text.\n\n{callout}\n\n## 10.3 Next Section\n\nNext body."
        chunks = split_markdown_chunks(md, max_chars=220)
        assert len(chunks) >= 2
        assert any("> [!example]" in ch and "Final line of the callout." in ch for ch in chunks)

    def test_prefers_headings_and_respects_hard_cap(self) -> None:
        # Dense lines without headings or blank lines must still be split at <= 2 * max_chars
        dense = "\n".join(f"Dense sentence number {i:03d} with extra filler text." for i in range(80))
        chunks = split_markdown_chunks(dense, max_chars=400)
        assert len(chunks) >= 4
        for ch in chunks:
            assert len(ch) <= 400 * 2 + 120

        # Heading boundary split
        s1 = "## Section 1\n\n" + ("Word " * 80)
        s2 = "## Section 2\n\n" + ("More " * 80)
        chunks_h = split_markdown_chunks(f"{s1}\n\n{s2}", max_chars=450)
        assert len(chunks_h) == 2
        assert chunks_h[1].startswith("## Section 2")

    def test_strip_outer_fence(self) -> None:
        assert strip_outer_fence("```markdown\n# Title\n\nHello\n```") == "# Title\n\nHello"
        assert strip_outer_fence("```\n## Heading\n\nText\n```") == "## Heading\n\nText"
        # Pure python code block must NOT be stripped
        code = "```python\nx = 1\n```"
        assert strip_outer_fence(code) == code


# --------------------------------------------------------------------------- #
# 5. Glossary & Prompts
# --------------------------------------------------------------------------- #
class TestGlossaryAndPrompts:
    def test_builtin_vlsi_glossary_contains_key_terms(self) -> None:
        g = Glossary.builtin("vlsi")
        sources = {e.normalized_key() for e in g.entries}
        keeps = {t.lower() for t in g.keep_terms}
        for term in (
            "latch",
            "flip-flop",
            "pipeline",
            "contamination delay",
            "logical effort",
            "electrical effort",
            "branching effort",
        ):
            assert term in keeps
            assert term not in sources
        for term in (
            "setup time",
            "hold time",
            "clock skew",
            "interconnect",
            "parasitics",
            "pass transistor",
            "dynamic logic",
            "metastable",
        ):
            assert term in sources
        block = g.prompt_block("Vietnamese")
        assert "KEEP IN ENGLISH — NEVER TRANSLATE TO VIETNAMESE" in block
        assert "FORBIDDEN CALQUES:" in block
        assert "thời gian thiết lập (setup time)" in block
        assert "mạch chốt (latch)" not in block
        assert "đường ống (pipeline)" not in block
        assert "trễ nhiễm (contamination delay)" not in block
        assert "nỗ lực logic (logical effort)" not in block

    def test_load_yaml_json_markdown_and_fingerprint_stability(self, tmp_path: Path) -> None:
        json_path = tmp_path / "g.json"
        json_path.write_text(
            json.dumps({"latch": "mạch chốt (latch)", "setup time": "thời gian thiết lập (setup time)"}),
            encoding="utf-8",
        )
        # Same terms in reversed order in Markdown table
        md_path = tmp_path / "g.md"
        md_path.write_text(
            "| Source | Target |\n|---|---|\n| setup time | thời gian thiết lập (setup time) |\n| latch | mạch chốt (latch) |\n",
            encoding="utf-8",
        )
        yaml_path = tmp_path / "g.yaml"
        yaml_path.write_text(
            "terms:\n  - source: setup time\n    target: thời gian thiết lập (setup time)\n  - source: latch\n    target: mạch chốt (latch)\n",
            encoding="utf-8",
        )

        g_json = Glossary.from_file(json_path)
        g_md = Glossary.from_file(md_path)
        g_yaml = Glossary.from_file(yaml_path)

        assert g_json.fingerprint() == g_md.fingerprint() == g_yaml.fingerprint()

        # Modifying one target changes fingerprint
        json_path.write_text(
            json.dumps({"latch": "chốt tín hiệu", "setup time": "thời gian thiết lập (setup time)"}),
            encoding="utf-8",
        )
        g_changed = Glossary.from_file(json_path)
        assert g_changed.fingerprint() != g_json.fingerprint()

    def test_prompt_cache_friendly_static_prefix(self) -> None:
        g = Glossary.builtin("vlsi")
        p1 = build_translate_system_prompt("Vietnamese", g)
        p2 = build_translate_system_prompt("Vietnamese", g)
        assert p1 == p2
        assert "Hình X.y" in p1
        assert "Bảng X.y" in p1
        assert "Phương trình (X.y)" in p1


# --------------------------------------------------------------------------- #
# 6. Concurrent Engine, Checkpoint Resume, Truncation Guard & Dry-Run
# --------------------------------------------------------------------------- #
class TestTranslateEngine:
    def test_parallel_translation_preserves_exact_order_and_resumes(self, tmp_path: Path) -> None:
        # Build 4 distinct heading sections that will become 4 chunks
        sections = [
            f"## 10.{i} Section {i}\n\n" + (f"Detailed VLSI timing explanation for section {i}. " * 10)
            for i in range(1, 5)
        ]
        doc = "\n\n".join(sections)

        seen_calls: List[str] = []
        lock = threading.Lock()

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            user_text = body["messages"][1]["content"]
            # Reverse sleep so later chunks finish BEFORE earlier chunks!
            if "Section 1" in user_text:
                time.sleep(0.06)
            elif "Section 2" in user_text:
                time.sleep(0.04)
            elif "Section 3" in user_text:
                time.sleep(0.02)
            with lock:
                seen_calls.append(user_text[:20])
            translated = user_text.replace("Section", "Mục").replace(
                "Detailed VLSI timing explanation", "Giải thích chi tiết về định thời VLSI"
            )
            return _ok_json_response(translated, prompt_tokens=100, completion_tokens=110)

        ckpt = tmp_path / "translate.jsonl"
        transport = httpx.MockTransport(handler)
        client = LLMClient(
            api_key="sk-test",
            model="deepseek-v4.1-flash-1214",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=transport,
        )

        progress_events: List[tuple[int, int, str]] = []
        opts = TranslateOptions(
            provider="deepseek",
            target_lang="Vietnamese",
            max_chars=450,
            workers=4,
            checkpoint_path=ckpt,
            keep_checkpoint=True,
        )
        res = translate_markdown(
            doc,
            opts,
            llm_client=client,
            progress_cb=lambda done, total, msg: progress_events.append((done, total, msg)),
        )
        assert res.chunk_count == 4
        assert res.translated_chunks == 4
        assert res.cached_chunks == 0
        assert res.incomplete_chunks == 0
        assert res.prompt_tokens == 400
        assert res.completion_tokens == 440
        assert len(progress_events) == 4
        # Exact chunk ordering preserved despite reverse latency!
        pos = [res.text.index(f"## 10.{i} Mục {i}") for i in range(1, 5)]
        assert pos == sorted(pos)
        assert ckpt.exists()

        # Second run with same checkpoint must reuse all 4 cached chunks (0 API calls)
        seen_calls.clear()
        res2 = translate_markdown(doc, opts, llm_client=client)
        assert res2.cached_chunks == 4
        assert res2.translated_chunks == 0
        assert len(seen_calls) == 0
        assert res2.text == res.text
        client.close()

    def test_silent_truncation_guard_triggers_recursive_split(self, tmp_path: Path) -> None:
        # Simulates #5 Ch10 L528 bug: model returns finish_reason="stop" on a large chunk
        # while silently dropping section 10.4.2 and cutting off mid-sentence ("...tối thiểu trên").
        para_a = (
            "## 10.4.1 Latch Timing\n\n"
            + ("The latch holds the minimum voltage level across the storage node during clock phase one. " * 14)
            + "\n\n![](images/fig10_41.png)\n\n$$\nt_{pd} = t_{pdq} + t_{setup}\n$$"
        )
        para_b = (
            "## 10.4.2 Flip-Flop Timing\n\n"
            + ("The flip-flop samples data on the rising clock edge and prevents race conditions reliably. " * 14)
            + "\n\n![](images/fig10_42.png)\n\n$$\nt_{cd} = t_{ccq} + t_{hold}\n$$"
        )
        big_chunk = f"{para_a}\n\n{para_b}"
        assert len(big_chunk) > 2500

        call_lengths: List[int] = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            u = body["messages"][1]["content"]
            call_lengths.append(len(u))
            # If whole chunk (> 2000 chars), simulate silent drop + mid-sentence cutoff!
            if len(u) > 2000:
                return _ok_json_response(
                    "## 10.4.1 Định thời mạch chốt\n\nMạch chốt giữ mức điện áp tối thiểu trên",
                    finish_reason="stop",
                )
            # Smaller sub-chunks translate completely and pass all invariants
            translated = (
                u.replace("Latch Timing", "Định thời mạch chốt")
                .replace("Flip-Flop Timing", "Định thời flip-flop")
                .replace("The latch holds", "Mạch chốt giữ")
                .replace("The flip-flop samples", "Flip-flop lấy mẫu")
            )
            return _ok_json_response(translated, finish_reason="stop")

        ckpt = tmp_path / "guard.jsonl"
        client = LLMClient(
            api_key="sk-test",
            model="deepseek-v4.1-flash-1214",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(handler),
        )
        opts = TranslateOptions(
            provider="deepseek",
            max_chars=20000,
            min_chunk_chars=1200,
            workers=1,
            checkpoint_path=ckpt,
            keep_checkpoint=True,
        )
        res = translate_markdown(big_chunk, opts, llm_client=client)
        assert res.split_retries >= 1
        assert res.incomplete_chunks == 0
        assert "## 10.4.1 Định thời mạch chốt" in res.text
        assert "## 10.4.2 Định thời flip-flop" in res.text
        assert "![](images/fig10_41.png)" in res.text
        assert "![](images/fig10_42.png)" in res.text
        # First call was full chunk, subsequent calls were split sub-chunks
        assert call_lengths[0] > 2000
        assert all(n < 2000 for n in call_lengths[1:])
        client.close()

    def test_incomplete_chunk_is_never_cached(self, tmp_path: Path) -> None:
        # Short chunk below min_chunk_chars that keeps failing finish_reason='length'
        short_chunk = "## 10.1 Short\n\n" + ("Some important sentence about VLSI design. " * 8)
        assert len(short_chunk) < 1200

        transport = httpx.MockTransport(
            lambda req: _ok_json_response("## 10.1 Ngắn\n\nCắt cụt", finish_reason="length")
        )
        ckpt = tmp_path / "never_cache.jsonl"
        client = LLMClient(
            api_key="sk-test",
            model="deepseek-v4.1-flash-1214",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=transport,
        )
        opts = TranslateOptions(
            provider="deepseek",
            min_chunk_chars=1200,
            workers=1,
            checkpoint_path=ckpt,
        )
        res = translate_markdown(short_chunk, opts, llm_client=client)
        assert res.incomplete_chunks == 1
        assert len(res.warnings) >= 1
        # Checkpoint must NOT have stored the truncated result
        assert not ckpt.exists() or len(CheckpointStore(ckpt)) == 0
        client.close()

    def test_validate_chunk_catches_each_invariant_individually(self) -> None:
        # 1. Missing image
        src_img = "See figure below.\n\n![](images/a.png)\n\nDone."
        out_img = "Xem hình bên dưới.\n\nXong."
        codes = {i.code for i in validate_chunk_translation(src_img, out_img, "stop")}
        assert "missing_images" in codes

        # 2. Display math mismatch
        src_math = "Equation:\n\n$$\nx = y + 1\n$$\n\nEnd."
        out_math = "Phương trình:\n\nKết thúc."
        codes = {i.code for i in validate_chunk_translation(src_math, out_math, "stop")}
        assert "math_block_mismatch" in codes

        # 3. Heading count mismatch
        src_h = "## 10.1 One\n\nText.\n\n### 10.1.1 Sub\n\nMore."
        out_h = "## 10.1 Một\n\nVăn bản thêm dài hơn."
        codes = {i.code for i in validate_chunk_translation(src_h, out_h, "stop")}
        assert "heading_count_mismatch" in codes

        # 4. Abrupt mid-sentence cutoff (Ch10 L528 pattern)
        src_cut = "This circuit guarantees minimum voltage stability on the storage node."
        out_cut = "Mạch này đảm bảo ổn định điện áp tối thiểu trên"
        codes = {i.code for i in validate_chunk_translation(src_cut, out_cut, "stop")}
        assert "abrupt_truncation" in codes

    def test_dry_run_cost_estimator_makes_zero_api_calls(self, tmp_path: Path) -> None:
        doc = "\n\n".join(
            f"## Section {i}\n\n" + ("CMOS VLSI timing analysis text. " * 25)
            for i in range(6)
        )
        opts = TranslateOptions(
            provider="deepseek",
            domain="vlsi",
            max_chars=1200,
            dry_run=True,
        )
        est = estimate_translation(doc, opts)
        assert est.provider == "deepseek"
        assert est.model == "deepseek-flash"
        assert est.chunk_count >= 3
        assert est.pending_chunks == est.chunk_count
        assert est.cached_chunks == 0
        assert est.estimated_input_tokens > 0
        assert est.estimated_output_tokens > 0
        assert est.estimated_cost_usd > 0.0
        assert est.glossary_fingerprint == Glossary.builtin("vlsi").fingerprint()

        # Calling translate_markdown with dry_run=True needs no API key and makes no calls
        res = translate_markdown(doc, opts)
        assert res.translated_chunks == 0
        assert res.chunk_count == est.chunk_count
        assert res.estimated_cost_usd == pytest.approx(est.estimated_cost_usd)


# --------------------------------------------------------------------------- #
# 7. Stage 2 P0/P1 Regression Tests
# --------------------------------------------------------------------------- #
class TestStage2Regressions:
    def test_preset_aliases_max_tokens_and_thinking_level_gating(self) -> None:
        assert get_preset("deepseek-chat").name == "deepseek"
        assert get_preset("deepseek-v4-pro").name == "deepseek"

        cfg_flash = resolve_provider_settings("deepseek", model="deepseek-flash")
        assert cfg_flash.max_tokens == 65536
        cfg_chat = resolve_provider_settings("deepseek", model="deepseek-chat")
        assert cfg_chat.max_tokens == 8192

        # Non-Gemini providers MUST ignore leaked GEMINI_THINKING_LEVEL overrides
        cfg_ds = resolve_provider_settings("deepseek", thinking_level="low")
        assert cfg_ds.thinking_level is None
        cfg_qwen = resolve_provider_settings("qwen", thinking_level="high")
        assert cfg_qwen.thinking_level is None

    def test_llm_client_handles_non_dict_json_and_base_url_suffix(self) -> None:
        from mineru_md.llm import LLMError

        seen_urls: List[str] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen_urls.append(str(req.url))
            return httpx.Response(200, json=["unexpected", "list"])

        with LLMClient(
            api_key="sk-test",
            model="test-model",
            base_url="https://api.example.com/v1/chat/completions",
            max_retries=2,
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _: None,
        ) as client:
            with pytest.raises(LLMError, match="Malformed JSON"):
                client.chat_response("sys", "hi")
        assert seen_urls == ["https://api.example.com/v1/chat/completions"] * 2

    def test_checkpoint_repairs_missing_trailing_newline_after_crash(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "crash.jsonl"
        salt = "translate|deepseek|m|vi|g|v2"
        store1 = CheckpointStore(ckpt, salt=salt)
        store1.put("c1", "r1", index=1)
        # Simulate crash leaving truncated line WITHOUT trailing newline
        with open(ckpt, "a", encoding="utf-8") as fh:
            fh.write('{"i": 2, "hash": "truncated-no-newline')

        store2 = CheckpointStore(ckpt, salt=salt)
        assert store2.skipped_corrupt_lines == 1
        store2.put("c2", "r2", index=2)

        # Reloading must preserve BOTH c1 and c2 without corruption!
        store3 = CheckpointStore(ckpt, salt=salt)
        assert store3.get("c1") == "r1"
        assert store3.get("c2") == "r2"

    def test_chunker_recovers_from_unclosed_blocks_and_protects_table_with_math(self) -> None:
        # Unclosed $$ must NOT lock chunker until EOF
        body = "\n\n".join(f"Paragraph {i} with enough text to force splitting cleanly." for i in range(40))
        chunks_math = split_markdown_chunks(f"$$x = 1$\n\n{body}", max_chars=250)
        assert len(chunks_math) >= 4

        # Unclosed <table> must NOT lock chunker until EOF
        chunks_tbl = split_markdown_chunks(f"<table><tr><td>oops\n\n{body}", max_chars=250)
        assert len(chunks_tbl) >= 4

        # Unclosed code fence must NOT lock chunker until EOF
        chunks_fence = split_markdown_chunks(f"```python\nx = 1\n\n{body}", max_chars=250)
        assert len(chunks_fence) >= 4

        # <table> opening on same line as multiline $$ must NOT split mid-table
        combo = (
            "Intro paragraph before table.\n\n"
            "<table><tr><td>$$\n"
            + "\n".join(f"row_{i} = {i}" for i in range(12))
            + "\n$$</td></tr>\n<tr><td>Second row after math</td></tr></table>\n\n"
            "Trailing paragraph after table."
        )
        chunks_combo = split_markdown_chunks(combo, max_chars=120)
        assert any("<table>" in ch and "</table>" in ch and "Second row after math" in ch for ch in chunks_combo)

    def test_strip_outer_fence_does_not_corrupt_separate_start_and_end_fences(self) -> None:
        sample = (
            "```markdown\n# Example\n```\n\n"
            "Translated explanation paragraph.\n\n"
            "```python\nprint('ok')\n```"
        )
        assert strip_outer_fence(sample) == sample

    def test_validate_chunk_catches_code_table_inline_math_and_uppercase_finish(self) -> None:
        # Dropped fenced code block
        src_code = "Intro.\n\n```c\nint x = 1;\n```\n\nEnd."
        out_code = "Giới thiệu.\n\nKết thúc."
        assert "code_block_mismatch" in {
            i.code for i in validate_chunk_translation(src_code, out_code, "stop")
        }

        # Dropped table
        src_tbl = "Summary:\n\n| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n\nDone."
        out_tbl = "Tóm tắt:\n\nXong."
        assert "table_mismatch" in {
            i.code for i in validate_chunk_translation(src_tbl, out_tbl, "stop")
        }

        # Unbalanced inline math
        src_inline = "Given $V_{DD} = 1.0$ V and $I_D = 2$ mA."
        out_inline = "Cho $V_{DD} = 1.0 V và $I_D = 2$ mA."
        assert "inline_math_unbalanced" in {
            i.code for i in validate_chunk_translation(src_inline, out_inline, "stop")
        }

        # Uppercase / filtered finish_reason
        assert "finish_reason_length" in {
            i.code for i in validate_chunk_translation("Hello.", "Xin chào.", "MAX_TOKENS")
        }
        assert "finish_reason_length" in {
            i.code for i in validate_chunk_translation("Hello.", "Xin chào.", "content_filter")
        }

    def test_dry_run_no_resume_preserves_checkpoint_and_extra_instructions_salt(
        self, tmp_path: Path
    ) -> None:
        ckpt = tmp_path / "keep_me.jsonl"
        ckpt.write_text('{"i": 1, "hash": "dummy", "result": "ok"}\n', encoding="utf-8")

        res = translate_markdown(
            "# Hello\n\nSome text.",
            TranslateOptions(checkpoint_path=ckpt, no_resume=True, dry_run=True),
        )
        assert res.translated_chunks == 0
        # dry_run MUST NOT delete checkpoint even with no_resume=True
        assert ckpt.is_file()

        # extra_instructions changes cache salt
        calls = {"n": 0}

        def handler(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _ok_json_response("# Xin chào\n\nMột đoạn văn bản.")

        client = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(handler),
        )
        ckpt2 = tmp_path / "extra.jsonl"
        translate_markdown(
            "# Hello\n\nSome text.",
            TranslateOptions(checkpoint_path=ckpt2, keep_checkpoint=True, extra_instructions="Use formal tone."),
            llm_client=client,
        )
        translate_markdown(
            "# Hello\n\nSome text.",
            TranslateOptions(checkpoint_path=ckpt2, keep_checkpoint=True, extra_instructions="Use casual tone."),
            llm_client=client,
        )
        assert calls["n"] == 2
        client.close()

    def test_glossary_non_vietnamese_gate_and_flat_reserved_keys(self, tmp_path: Path) -> None:
        g_vlsi = Glossary.builtin("vlsi")
        fr_block = g_vlsi.prompt_block("French")
        assert "thời gian thiết lập" not in fr_block
        assert "FORBIDDEN CALQUES:" not in fr_block
        assert "French" in fr_block

        # Flat glossary with literal keys "rules", "terms", "entries" must NOT be wiped
        flat_path = tmp_path / "flat.json"
        flat_path.write_text(
            json.dumps({"rules": "quy tắc", "terms": "thuật ngữ", "latch": "mạch chốt"}),
            encoding="utf-8",
        )
        g_flat = Glossary.from_file(flat_path)
        keys = {e.normalized_key() for e in g_flat.entries}
        assert keys == {"rules", "terms", "latch"}


# --------------------------------------------------------------------------- #
# 8. Audit #7 Wave 1 P0/P1/P2 Regression Tests
# --------------------------------------------------------------------------- #
class TestAuditWave1Fixes:
    def test_cjk_terminal_punctuation_prevents_abrupt_truncation_split_loop(
        self, tmp_path: Path
    ) -> None:
        # Repro from Audit #7 P0-1: English -> Chinese faithful translation must complete in 1 call.
        src = (
            "## 10.1 Sequential Circuits\n\n"
            + " ".join(
                f"Sentence {i}: The CMOS latch maintains stable output voltage across the entire clock phase without metastability."
                for i in range(1, 15)
            )
        )
        zh_out = (
            "## 10.1 时序电路\n\n"
            + "".join(
                f"第{i}句：CMOS锁存器在整个时钟相位期间保持稳定的输出电压并且不会发生亚稳态现象。"
                for i in range(1, 15)
            )
        )
        # Verify all CJK terminal punctuation characters pass validation
        for punct in ("。", "！", "？", "：", "；", "》", "」", "』", "）"):
            issues = validate_chunk_translation(
                "This circuit ensures reliable sequential operation under heavy load.",
                "该电路确保在重载条件下实现高度可靠的时序操作与稳定电压保持状态" + punct,
                "stop",
            )
            assert "abrupt_truncation" not in {i.code for i in issues}, f"Failed for {punct!r}"

        calls = {"n": 0}

        def handler(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _ok_json_response(zh_out, finish_reason="stop")

        client = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(handler),
        )
        ckpt = tmp_path / "cjk.jsonl"
        res = translate_markdown(
            src,
            TranslateOptions(
                target_lang="Chinese",
                max_chars=20000,
                min_chunk_chars=600,
                max_split_depth=4,
                checkpoint_path=ckpt,
                keep_checkpoint=True,
            ),
            llm_client=client,
        )
        assert calls["n"] == 1
        assert res.incomplete_chunks == 0
        assert res.split_retries == 0
        assert len(CheckpointStore(ckpt)) == 1
        client.close()

    def test_budget_circuit_breakers_max_calls_and_max_cost_usd(self) -> None:
        doc = "\n\n".join(
            f"## Section {i}\n\n" + (f"Unique VLSI paragraph {i} explaining timing margin cleanly. " * 6)
            for i in range(1, 6)
        )

        # 1. max_calls circuit breaker stops at <= 2 calls
        calls = {"n": 0}

        def handler(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            body = json.loads(req.content.decode("utf-8"))
            return _ok_json_response(body["messages"][1]["content"], prompt_tokens=100_000, completion_tokens=100_000)

        client = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(LLMBudgetExceededError):
            translate_markdown(
                doc,
                TranslateOptions(max_chars=350, workers=1, max_calls=2),
                llm_client=client,
            )
        assert calls["n"] == 2

        # 2. max_cost_usd circuit breaker trips after first expensive chunk ($0.15 > $0.05)
        calls["n"] = 0
        cancel_ev = threading.Event()
        with pytest.raises(LLMBudgetExceededError):
            translate_markdown(
                doc,
                TranslateOptions(
                    max_chars=350,
                    workers=1,
                    max_cost_usd=0.05,
                    cancel_event=cancel_ev,
                ),
                llm_client=client,
            )
        assert calls["n"] == 1
        assert cancel_ev.is_set()
        client.close()

    def test_cancel_event_interrupts_backoff_and_parallel_workers_promptly(self) -> None:
        # 1. LLMClient retry sleep wakes immediately on cancel_event.set() (using real time.sleep / ev.wait)
        ev = threading.Event()
        started = threading.Event()

        def retry_handler(req: httpx.Request) -> httpx.Response:
            started.set()
            return httpx.Response(503, text="overloaded")

        client = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            max_retries=5,
            base_backoff=30.0,
            transport=httpx.MockTransport(retry_handler),
            cancel_event=ev,
        )

        def trigger_cancel() -> None:
            started.wait(timeout=2.0)
            time.sleep(0.05)
            ev.set()

        t = threading.Thread(target=trigger_cancel, daemon=True)
        t.start()
        t0 = time.monotonic()
        with pytest.raises(LLMCancelledError):
            client.chat_response("sys", "hello")
        elapsed = time.monotonic() - t0
        t.join(timeout=1.0)
        assert elapsed < 2.0
        client.close()

        # 2. Parallel workers: HTTP 401 in one worker immediately cancels sleeping 503 sibling
        doc = "\n\n".join(
            f"## Sec {i}\n\n" + (f"Independent chunk {i} with sufficient length for splitting. " * 6)
            for i in range(1, 5)
        )
        call_num = {"n": 0}
        lock = threading.Lock()

        def mixed_handler(req: httpx.Request) -> httpx.Response:
            with lock:
                call_num["n"] += 1
                idx = call_num["n"]
            if idx == 1:
                return httpx.Response(503, text="slow retry")
            return httpx.Response(401, text="bad key")

        c2 = LLMClient(
            api_key="sk-bad",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            max_retries=5,
            base_backoff=30.0,
            transport=httpx.MockTransport(mixed_handler),
        )
        t0 = time.monotonic()
        with pytest.raises(LLMAuthError):
            translate_markdown(
                doc,
                TranslateOptions(max_chars=300, workers=4),
                llm_client=c2,
            )
        assert time.monotonic() - t0 < 2.5
        c2.close()

    def test_chunker_html_inline_code_multiline_table_blockquote_fence_math_and_gfm_table(
        self,
    ) -> None:
        # 1. Inline code `</table>` inside real <table> must NOT prematurely drop html_depth
        html_with_code = (
            "Before.\n\n"
            "<table>\n"
            + "\n".join(
                f"<tr><td>Row {i} mentions `</table>` tag safely</td></tr>" for i in range(15)
            )
            + "\n</table>\n\nAfter."
        )
        chunks_html = split_markdown_chunks(html_with_code, max_chars=200)
        assert any("<table>" in c and "</table>" in c and "Row 14" in c for c in chunks_html)
        for c in chunks_html:
            assert c.count("<table>") == c.count("</table>") - c.count("`</table>`")

        # 2. Multiline <table\n border="1"> open tag must NOT split
        multiline_tbl = (
            "Intro.\n\n"
            "<table\n border=\"1\"\n class=\"wide\">\n"
            + "\n".join(f"<tr><td>Cell {i} data content here</td></tr>" for i in range(12))
            + "\n</table>\n\nOutro."
        )
        chunks_ml = split_markdown_chunks(multiline_tbl, max_chars=180)
        assert any("<table\n" in c and "</table>" in c and "Cell 11" in c for c in chunks_ml)

        # 3. Blockquote-prefixed fenced code (`> ```python ... > ``` `) must NOT split mid-fence
        bq_fence = (
            "Before quote.\n\n"
            "> Here is quoted code:\n"
            "> ```python\n"
            + "\n".join(f"> x_{i} = {i} * 2  # quoted line {i}" for i in range(18))
            + "\n> ```\n\nAfter quote."
        )
        chunks_bq = split_markdown_chunks(bq_fence, max_chars=200)
        assert any("> ```python" in c and "x_17" in c and c.count("```") == 2 for c in chunks_bq)

        # 4. `~~~` inside multiline `$$...$$` display math must NOT split display math
        math_tilde = (
            "Intro.\n\n"
            "$$\n"
            "a ~~~ b \\\\\n"
            + "\n".join(f"x_{i} = y_{i} + z_{i} \\\\" for i in range(15))
            + "\n$$\n\nAfter math."
        )
        chunks_math = split_markdown_chunks(math_tilde, max_chars=180)
        assert all(c.count("$$") % 2 == 0 for c in chunks_math)
        assert any("a ~~~ b" in c and "x_14" in c for c in chunks_math)

        # 5. GFM pipe table exceeding max_chars must NOT split mid-table
        gfm_tbl = (
            "Intro paragraph before table.\n\n"
            "| Signal | Description | Delay |\n"
            "| --- | --- | --- |\n"
            + "\n".join(f"| sig_{i} | Timing description for signal {i} | {i} ps |" for i in range(20))
            + "\n\nTrailing paragraph after table."
        )
        chunks_gfm = split_markdown_chunks(gfm_tbl, max_chars=220)
        assert any("| Signal |" in c and "| sig_19 |" in c for c in chunks_gfm)

    def test_llm_polish_consolidated_fixes(self, tmp_path: Path) -> None:
        # 1. Corrupted JSONL cache ([1, 2, 3] + invalid UTF-8) does NOT crash
        ckpt = tmp_path / "corrupt_polish.jsonl"
        ckpt.write_bytes(b"[1, 2, 3]\n\xff\xfe invalid utf8\n{\"hash\": \"x\"}\n")
        sample = "## 1.1 Intro\n\nComplete technical paragraph describing CMOS timing clearly."
        client = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(lambda req: _ok_json_response(sample, prompt_tokens=50, completion_tokens=60)),
        )
        res = llm_polish_markdown(
            client,
            sample,
            LLMPolishOptions(checkpoint_path=ckpt, keep_checkpoint=True),
        )
        assert res.chunks_accepted == 1
        assert res.chunks_rejected == 0
        assert res.prompt_tokens == 50
        assert res.completion_tokens == 60
        assert res.estimated_cost_usd > 0.0
        client.close()

        # 2. Case-insensitive MAX_TOKENS and content_filter are rejected
        for fr in ("MAX_TOKENS", "content_filter", "LENGTH"):
            c_trunc = LLMClient(
                api_key="sk-test",
                model="deepseek-flash",
                base_url="https://api.deepseek.com/v1",
                provider="deepseek",
                transport=httpx.MockTransport(lambda req, _fr=fr: _ok_json_response(sample, finish_reason=_fr)),
            )
            r_trunc = llm_polish_markdown(c_trunc, sample, LLMPolishOptions())
            assert r_trunc.chunks_rejected == 1
            assert r_trunc.chunks_accepted == 0
            c_trunc.close()

        # 3. Dynamic target_lang templating (no hardcoded Vietnamese for French)
        captured_sys: List[str] = []

        def cap_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            captured_sys.append(body["messages"][0]["content"])
            return _ok_json_response(body["messages"][1]["content"])

        c_fr = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(cap_handler),
        )
        llm_polish_markdown(c_fr, sample, LLMPolishOptions(target_lang="French"))
        assert captured_sys and "French" in captured_sys[0]
        assert "Vietnamese" not in captured_sys[0]
        c_fr.close()

        # 4. Separate start/end code fences are NOT corrupted by llm_polish
        fenced_doc = (
            "```markdown\n# Example\n```\n\n"
            "Explanation paragraph with sufficient details.\n\n"
            "```python\nprint('ok')\n```"
        )
        c_fence = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(lambda req: _ok_json_response(fenced_doc)),
        )
        r_fence = llm_polish_markdown(c_fence, fenced_doc, LLMPolishOptions())
        assert r_fence.chunks_accepted == 1
        assert "```markdown\n# Example\n```" in r_fence.text
        assert "```python\nprint('ok')\n```" in r_fence.text
        c_fence.close()

        # 5. Unclosed $$ does NOT lock llm_polish chunker into 1 giant chunk
        unclosed_doc = "$$x = 1$\n\n" + "\n\n".join(
            f"Paragraph {i} with plenty of prose content to split across chunks." for i in range(30)
        )
        c_unclosed = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(
                lambda req: _ok_json_response(json.loads(req.content.decode("utf-8"))["messages"][1]["content"])
            ),
        )
        r_unclosed = llm_polish_markdown(c_unclosed, unclosed_doc, LLMPolishOptions(max_chars=300, workers=3))
        assert r_unclosed.chunks_total >= 4
        assert r_unclosed.chunks_accepted == r_unclosed.chunks_total
        c_unclosed.close()

        # 6. Counter multiplicity check catches swapped duplicate images
        orig_imgs = "![](images/a.png)\n\n![](images/a.png)\n\n![](images/b.png)"
        swapped_imgs = "![](images/a.png)\n\n![](images/b.png)\n\n![](images/b.png)"
        ok, reasons = validate_chunk_preservation(orig_imgs, swapped_imgs)
        assert ok is False
        assert any("Missing image" in r for r in reasons)

        # 7. clean_before_toc propagates LLMAuthError instead of swallowing it
        c_auth = LLMClient(
            api_key="sk-bad",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(lambda req: httpx.Response(401, text="Unauthorized")),
        )
        with pytest.raises(LLMAuthError):
            clean_before_toc(c_auth, "# Cover\n\n## Table of Contents\n\nCh 1\n")
        c_auth.close()

    def test_presets_validation_reasoning_gating_and_dead_code_removed(self) -> None:
        import mineru_md.llm as llm_mod
        import mineru_md.llm.presets as presets_mod

        assert not hasattr(llm_mod, "list_presets")
        assert not hasattr(presets_mod, "list_presets")

        # Alias resolves to exact model & cap
        cfg_chat = resolve_provider_settings("deepseek-chat")
        assert cfg_chat.provider == "deepseek"
        assert cfg_chat.model == "deepseek-chat"
        assert cfg_chat.max_tokens == 8192

        cfg_legacy = resolve_provider_settings("deepseek-v4.1-flash-1214")
        assert cfg_legacy.model == "deepseek-flash"
        assert cfg_legacy.max_tokens == 65536

        # Clamping max_tokens to model cap & workers to MAX_WORKERS
        cfg_clamped = resolve_provider_settings("deepseek", model="deepseek-chat", max_tokens=65536, workers=500)
        assert cfg_clamped.max_tokens == 8192
        assert cfg_clamped.workers == MAX_WORKERS

        # Invalid max_tokens<=0 and invalid temperature raise ValueError
        with pytest.raises(ValueError, match="max_tokens"):
            resolve_provider_settings("deepseek", max_tokens=0)
        with pytest.raises(ValueError, match="temperature"):
            resolve_provider_settings("deepseek", temperature=-5.0)
        with pytest.raises(ValueError, match="temperature"):
            LLMClient(api_key="sk", model="m", base_url="https://x.test/v1", temperature=3.0)
        with pytest.raises(ValueError, match="max_tokens"):
            LLMClient(api_key="sk", model="m", base_url="https://x.test/v1", max_tokens=0)

        # reasoning_effort gated by supports_thinking_level + per-call "none" omitted
        captured: List[Dict[str, Any]] = []

        def handler(req: httpx.Request) -> httpx.Response:
            captured.append(json.loads(req.content.decode("utf-8")))
            return _ok_json_response("ok")

        transport = httpx.MockTransport(handler)
        c_ds = LLMClient.from_preset(
            "deepseek", api_key="sk-test", reasoning_effort="high", transport=transport
        )
        c_ds.chat_response("sys", "hi")
        assert "reasoning_effort" not in captured[-1]
        c_ds.close()

        c_gem = LLMClient.from_preset("gemini", api_key="sk-test", transport=transport)
        c_gem.chat_response("sys", "hi", thinking_level="none")
        assert "reasoning_effort" not in captured[-1]
        c_gem.close()

    def test_http_200_error_json_context_length_autosplit_and_shared_transport_close(
        self,
    ) -> None:
        # 1. HTTP 200 {"error": {"code": 401}} raises LLMAuthError immediately (1 call, 0 retries)
        calls = {"n": 0}

        def auth200(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(200, json={"error": {"code": 401, "message": "Invalid API key"}})

        with LLMClient(
            api_key="sk-test",
            model="m",
            base_url="https://x.test/v1",
            max_retries=4,
            transport=httpx.MockTransport(auth200),
            sleep_fn=lambda _: None,
        ) as client:
            with pytest.raises(LLMAuthError):
                client.chat_response("sys", "hi")
        assert calls["n"] == 1

        # 2. HTTP 400 context_length_exceeded raises LLMContextLengthError & triggers auto-split
        p1 = "## Part 1\n\n" + ("Sentence about CMOS transistor delay modeling. " * 20)
        p2 = "## Part 2\n\n" + ("Sentence about sequential clocking and skew. " * 20)
        big = f"{p1}\n\n{p2}"

        def ctx_handler(req: httpx.Request) -> httpx.Response:
            u = json.loads(req.content.decode("utf-8"))["messages"][1]["content"]
            if len(u) > 1500:
                return httpx.Response(
                    400,
                    json={"error": {"code": "context_length_exceeded", "message": "Maximum context length exceeded"}},
                )
            return _ok_json_response(u.replace("Part", "Phần"))

        c_ctx = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(ctx_handler),
        )
        res = translate_markdown(
            big,
            TranslateOptions(max_chars=20000, min_chunk_chars=600, workers=1),
            llm_client=c_ctx,
        )
        assert res.incomplete_chunks == 0
        assert res.split_retries >= 1
        assert "## Phần 1" in res.text and "## Phần 2" in res.text
        c_ctx.close()

        # 3. Caller-owned injected transport is NOT closed N times on client.close()
        close_count = {"n": 0}

        class _CountingTransport(httpx.BaseTransport):
            def handle_request(self, request: httpx.Request) -> httpx.Response:
                return _ok_json_response("ok")

            def close(self) -> None:
                close_count["n"] += 1

        ct = _CountingTransport()
        c_multi = LLMClient(
            api_key="sk-test",
            model="m",
            base_url="https://x.test/v1",
            transport=ct,
        )
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda _: c_multi.chat_response("sys", "hi"), range(4)))
        c_multi.close()
        assert close_count["n"] == 0

    def test_checkpoint_dry_run_read_only_and_atomic_put_on_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. dry_run / estimate_translation MUST NOT mutate checkpoint file missing trailing newline
        ckpt = tmp_path / "no_newline.jsonl"
        raw_bytes = b'{"i": 1, "hash": "dummy", "result": "ok"}'  # intentionally no trailing \n
        ckpt.write_bytes(raw_bytes)

        est = estimate_translation("# Hello\n\nWorld.", TranslateOptions(checkpoint_path=ckpt, dry_run=True))
        assert est.chunk_count == 1
        assert ckpt.read_bytes() == raw_bytes

        ro_store = CheckpointStore(ckpt, salt="s", read_only=True)
        with pytest.raises(RuntimeError, match="read-only"):
            ro_store.put("a", "b")

        # 2. put() writes to disk BEFORE mutating _entries on OSError
        ckpt2 = tmp_path / "fail_write.jsonl"
        store = CheckpointStore(ckpt2, salt="s")

        real_open = open

        def failing_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if Path(file) == ckpt2 and "a" in mode:
                raise OSError("disk full")
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", failing_open)
        with pytest.raises(OSError, match="disk full"):
            store.put("chunk-x", "result-x")
        assert store.get("chunk-x") is None

    def test_validation_guards_frontmatter_pricing_subchunk_cache_rejoin_and_salt(
        self, tmp_path: Path
    ) -> None:
        # 1. Unified Vietnamese detector + salt normalization
        assert is_vietnamese_lang("vi")
        assert is_vietnamese_lang("vi-VN")
        assert is_vietnamese_lang("Tiếng Việt")
        assert not is_vietnamese_lang("French")
        s_vi = build_salt(op="translate", provider="deepseek", model="m", target_lang="vi")
        s_full = build_salt(op="translate", provider="deepseek", model="m", target_lang="Vietnamese")
        assert s_vi == s_full

        # 2. Inline math wipe caught, currency $ NOT false positive, wikilink image caught, hallucination caught
        src_wipe = "Here $a = 1$, $b = 2$, $c = 3$, and $d = 4$ hold."
        out_wipe = "Ở đây a = 1, b = 2, c = 3, và d = 4 đều đúng."
        assert "inline_math_wiped" in {i.code for i in validate_chunk_translation(src_wipe, out_wipe, "stop")}

        src_curr = "The chip costs $5 in volume and $20 in retail."
        out_curr = "Con chip có giá 5 USD số lượng lớn và $20 bán lẻ."
        assert "inline_math_unbalanced" not in {
            i.code for i in validate_chunk_translation(src_curr, out_curr, "stop")
        }

        src_wiki = "See schematic below.\n\n![[images/fig1.png|480]]\n\nEnd."
        out_wiki = "Xem sơ đồ bên dưới.\n\nKết thúc."
        assert "missing_images" in {i.code for i in validate_chunk_translation(src_wiki, out_wiki, "stop")}

        src_normal = " ".join(f"Distinct sentence number {i} explains transistor sizing." for i in range(1, 10))
        out_10x = (" ".join(f"Câu khác biệt số {i} giải thích kích thước bóng bán dẫn." for i in range(1, 10)) + " ") * 10
        codes_hall = {i.code for i in validate_chunk_translation(src_normal, out_10x, "stop")}
        assert "hallucination_expansion" in codes_hall
        assert "repetition_loop" in codes_hall

        # 3. Leading YAML frontmatter preserved verbatim & actual llm_client.provider pricing used
        doc_fm = "---\ntitle: Chapter 10\ntags: [vlsi]\n---\n\n# Heading\n\nBody paragraph here."
        seen_users: List[str] = []

        def gem_handler(req: httpx.Request) -> httpx.Response:
            u = json.loads(req.content.decode("utf-8"))["messages"][1]["content"]
            seen_users.append(u)
            return _ok_json_response(
                u.replace("Heading", "Tiêu đề").replace("Body paragraph here.", "Đoạn nội dung ở đây."),
                prompt_tokens=1_000_000,
                completion_tokens=1_000_000,
            )

        gem_client = LLMClient(
            api_key="sk-gem",
            model="gemini-4-hydrogen",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            provider="gemini",
            transport=httpx.MockTransport(gem_handler),
        )
        res_fm = translate_markdown(
            doc_fm,
            TranslateOptions(provider="deepseek"),  # intentionally differs from gem_client.provider!
            llm_client=gem_client,
        )
        assert res_fm.text.startswith("---\ntitle: Chapter 10\ntags: [vlsi]\n---\n\n")
        assert all("title: Chapter 10" not in u for u in seen_users)
        # Must use Gemini pricing ($1.50 + $7.50 = $9.00), NOT DeepSeek ($1.50)!
        assert res_fm.provider == "gemini"
        assert res_fm.estimated_cost_usd == pytest.approx(9.00)
        gem_client.close()

        # 4. Recursive split sub-chunks cached individually + clean single-\n rejoin on force_line_split
        dense_list = "\n".join(
            f"- Item {i:02d}: Detailed timing note for sequential element number {i:02d}."
            for i in range(1, 25)
        )
        ckpt_sub = tmp_path / "subchunk.jsonl"
        run_state = {"fail_second": True, "calls": 0}

        def sub_handler(req: httpx.Request) -> httpx.Response:
            run_state["calls"] += 1
            u = json.loads(req.content.decode("utf-8"))["messages"][1]["content"]
            if len(u) > 1000:
                return _ok_json_response("truncated", finish_reason="length")
            if run_state["fail_second"] and "Item 24" in u:
                return _ok_json_response("truncated", finish_reason="length")
            return _ok_json_response(u.replace("Item", "Mục"), finish_reason="stop")

        c_sub = LLMClient(
            api_key="sk-test",
            model="deepseek-flash",
            base_url="https://api.deepseek.com/v1",
            provider="deepseek",
            transport=httpx.MockTransport(sub_handler),
        )
        opts_sub = TranslateOptions(
            max_chars=20000,
            min_chunk_chars=600,
            max_split_depth=1,
            workers=1,
            checkpoint_path=ckpt_sub,
            keep_checkpoint=True,
        )
        res_r1 = translate_markdown(dense_list, opts_sub, llm_client=c_sub)
        assert res_r1.incomplete_chunks == 1  # sub-chunk 2 failed, but sub-chunk 1 was cached!
        assert len(CheckpointStore(ckpt_sub)) >= 1

        # Second run fixes sub-chunk 2 -> sub-chunk 1 MUST come from cache (only parent + sub2 called)
        run_state["fail_second"] = False
        run_state["calls"] = 0
        res_r2 = translate_markdown(dense_list, opts_sub, llm_client=c_sub)
        assert res_r2.incomplete_chunks == 0
        assert run_state["calls"] == 2  # parent (triggers split) + sub2 only (sub1 hit cache!)
        # Clean force_line_split rejoin: NO spurious blank line injected inside dense list!
        assert "\n\n- Mục " not in res_r2.text
        c_sub.close()

    def test_glossary_merge_preserves_lang_hint_flat_rules_and_md_bullets(
        self, tmp_path: Path
    ) -> None:
        # 1. Glossary.builtin("vlsi").merge(custom) MUST NOT leak Vietnamese into French
        custom_path = tmp_path / "custom.json"
        custom_path.write_text(
            json.dumps({"rules": ["Preserve signal names."], "custom term": "terme personnalisé"}),
            encoding="utf-8",
        )
        custom = Glossary.from_file(custom_path)
        # Flat entry alongside "rules" list MUST NOT be dropped!
        assert len(custom.rules) == 1
        assert any(e.source == "custom term" for e in custom.entries)

        merged = Glossary.builtin("vlsi").merge(custom)
        assert merged.target_lang_hint == "Vietnamese"
        fr_block = merged.prompt_block("French")
        assert "thời gian thiết lập" not in fr_block
        vi_block = merged.prompt_block("Vietnamese")
        assert "thời gian thiết lập" in vi_block
        assert "custom term" in vi_block

        # 2. Markdown bullet parser handles `**term:**`, ignores prose bullets, and skips `English Term` header
        md_g = tmp_path / "bullets.md"
        md_g.write_text(
            "| English Term | Vietnamese |\n"
            "| --- | --- |\n"
            "| setup time | thời gian thiết lập |\n\n"
            "- **hold time:** thời gian giữ\n"
            "- Note that when translating this textbook chapter carefully: keep formulas unchanged.\n",
            encoding="utf-8",
        )
        g_md = Glossary.from_file(md_g)
        keys = {e.normalized_key() for e in g_md.entries}
        assert "setup time" in keys
        assert "hold time" in keys
        assert "english term" not in keys
        assert not any("note that" in k for k in keys)


# --------------------------------------------------------------------------- #
# 9. Terminology Engine, Digital Domain & Translation Cache Invalidation
# --------------------------------------------------------------------------- #
class TestTerminologyEngineAndCacheInvalidation:
    def test_builtin_digital_domain_and_all_domains_consistency(self) -> None:
        assert BUILTIN_DOMAINS == ("digital", "vlsi", "cs", "general")

        g = Glossary.builtin("digital")
        assert g.domain == "digital"
        assert g.target_lang_hint == "Vietnamese"

        keeps = {t.lower() for t in g.keep_terms}
        required_keep = (
            "minterm",
            "maxterm",
            "implicant",
            "prime implicant",
            "don't care",
            "k-map",
            "sop",
            "pos",
            "glitch",
            "bubble pushing",
            "one-hot",
            "flip-flop",
            "latch",
            "mux",
            "demux",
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
            "cache",
            "hit",
            "miss",
            "miss penalty",
            "dirty bit",
            "write-through",
            "write-back",
            "tlb",
            "testbench",
            "netlist",
            "blocking",
            "nonblocking",
            "sensitivity list",
            "wordline",
            "bitline",
            "tristate",
            "metastability",
            "setup time",
            "hold time",
            "propagation delay",
            "contamination delay",
            "clock skew",
            "fsm",
            "alu",
            "rtl",
            "hdl",
            "lut",
            "fpga",
            "asic",
            "dma",
            "mmio",
            "stack",
            "heap",
            ".text",
            ".data",
            "breadboard",
        )
        for term in required_keep:
            assert term in keeps, f"Missing Tier A keep_term {term!r} in digital domain"

        entry_map = {e.normalized_key(): e.target for e in g.entries}
        expected_entries = {
            "truth table": "bảng chân trị",
            "rising edge": "cạnh lên",
            "falling edge": "cạnh xuống",
            "asserted": "tích cực (asserted)",
            "deasserted": "không tích cực (deasserted)",
            "ripple-carry adder": "bộ cộng ripple-carry",
            "carry-lookahead adder": "bộ cộng carry-lookahead",
            "critical path": "đường tới hạn (critical path)",
            "sign extension": "mở rộng dấu (sign extension)",
            "branch prediction": "dự đoán rẽ nhánh (branch prediction)",
            "virtual memory": "bộ nhớ ảo (virtual memory)",
            "synthesis": "tổng hợp phần cứng (synthesis)",
        }
        for src, tgt in expected_entries.items():
            assert entry_map.get(src) == tgt

        # Verify CS domain no longer forces awkward calques
        g_cs = Glossary.builtin("cs")
        cs_keeps = {t.lower() for t in g_cs.keep_terms}
        for term in ("cache coherence", "mutex", "semaphore", "heuristic"):
            assert term in cs_keeps
        cs_block = g_cs.prompt_block("Vietnamese")
        assert "khóa loại trừ tương hỗ (mutex)" not in cs_block
        assert "đèn hiệu (semaphore)" not in cs_block
        assert "thuật toán kinh nghiệm (heuristic)" not in cs_block

        # No built-in domain should have contradictory overlap between keep_terms and entries
        for dom in BUILTIN_DOMAINS:
            dg = Glossary.builtin(dom)
            overlap = {t.lower() for t in dg.keep_terms} & {e.normalized_key() for e in dg.entries}
            assert not overlap, f"Domain {dom!r} has overlapping keep_terms/entries: {overlap}"

    def test_keep_terms_banned_calques_prompt_block_fingerprint_and_merge(
        self, tmp_path: Path
    ) -> None:
        g_dig = Glossary.builtin("digital")
        vi_block = g_dig.prompt_block("Vietnamese")
        assert "KEEP IN ENGLISH — NEVER TRANSLATE TO VIETNAMESE" in vi_block
        assert "FORBIDDEN CALQUES:" in vi_block
        assert "minterm" in vi_block
        assert "tiểu hạng" in vi_block
        assert "asserted != khẳng định" in vi_block
        assert "first occurrence in a section only" in vi_block

        # Non-Vietnamese target must NOT leak Vietnamese banned calques or entries
        fr_block = g_dig.prompt_block("French")
        assert "NEVER TRANSLATE TO VIETNAMESE" not in fr_block
        assert "tiểu hạng" not in fr_block
        assert "bảng chân trị" not in fr_block

        # Fingerprint sensitivity & order-independence for keep_terms and banned_calques
        g1 = Glossary(
            domain="custom",
            keep_terms=["minterm", "maxterm"],
            banned_calques=[("asserted", "khẳng định"), ("minterm", "tiểu hạng")],
        )
        g2 = Glossary(
            domain="custom",
            keep_terms=["maxterm", "minterm"],
            banned_calques=[("minterm", "tiểu hạng"), ("asserted", "khẳng định")],
        )
        g3 = Glossary(
            domain="custom",
            keep_terms=["minterm", "maxterm", "hazard"],
            banned_calques=[("asserted", "khẳng định"), ("minterm", "tiểu hạng")],
        )
        g4 = Glossary(
            domain="custom",
            keep_terms=["minterm", "maxterm"],
            banned_calques=[("asserted", "khẳng định"), ("minterm", "tiểu hạng"), ("maxterm", "đại hạng")],
        )
        assert g1.fingerprint() == g2.fingerprint()
        assert g1.fingerprint() != g3.fingerprint()
        assert g1.fingerprint() != g4.fingerprint()

        # Merge preserves keep_terms & banned_calques from both sides and supports JSON loading
        custom_json = tmp_path / "extra_terms.json"
        custom_json.write_text(
            json.dumps(
                {
                    "keep_terms": ["warp", "SIMD"],
                    "banned_calques": [["dirty bit", "bit bẩn"]],
                    "clock tree": "cây xung nhịp",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        custom = Glossary.from_file(custom_json)
        assert "warp" in custom.keep_terms
        assert ("dirty bit", "bit bẩn") in custom.banned_calques

        merged = g1.merge(custom)
        merged_keeps = {t.lower() for t in merged.keep_terms}
        assert {"minterm", "maxterm", "warp", "simd"} <= merged_keeps
        assert ("asserted", "khẳng định") in merged.banned_calques
        assert ("dirty bit", "bit bẩn") in merged.banned_calques
        assert any(e.normalized_key() == "clock tree" for e in merged.entries)

    def test_prompt_version_v2_1_and_loanword_rules_in_translate_and_polish(self) -> None:
        assert PROMPT_VERSION == "v2.1"

        t_prompt_vi = build_translate_system_prompt("Vietnamese", Glossary.builtin("digital"))
        assert "STANDARD TECHNICAL LOANWORDS" in t_prompt_vi
        for calque in (
            "minterm != tiểu hạng",
            "maxterm != đại hạng",
            "asserted != khẳng định",
            "hazard != hiểm họa",
            "testbench != bàn kiểm thử",
            "dirty bit != bit bẩn",
            "pipeline != đường ống hóa",
            "register file != tệp thanh ghi",
        ):
            assert calque in t_prompt_vi

        p_prompt_vi = build_semantic_polish_system_prompt("Vietnamese")
        assert "STANDARD TECHNICAL LOANWORDS" in p_prompt_vi
        assert "minterm != tiểu hạng" in p_prompt_vi
        assert "asserted != khẳng định" in p_prompt_vi

        p_prompt_fr = build_semantic_polish_system_prompt("French")
        assert "STANDARD TECHNICAL LOANWORDS" in p_prompt_fr
        assert "Vietnamese" not in p_prompt_fr
        assert "tiểu hạng" not in p_prompt_fr

    def test_stage_options_key_translate_invalidates_on_domain_glossary_and_prompt(
        self, tmp_path: Path
    ) -> None:
        from mineru_md.config import AppConfig
        from mineru_md.pipeline.models import PipelineOptions
        from mineru_md.pipeline.single import _stage_options_key

        cfg = AppConfig()
        k_default = _stage_options_key("translate", PipelineOptions(), cfg)
        k_vlsi = _stage_options_key("translate", PipelineOptions(domain="vlsi"), cfg)
        k_digital = _stage_options_key("translate", PipelineOptions(domain="digital"), cfg)

        assert f"prompt_v={PROMPT_VERSION}" in k_default
        assert "domain=general" in k_default
        assert "domain=vlsi" in k_vlsi
        assert "domain=digital" in k_digital
        assert Glossary.builtin("vlsi").fingerprint() in k_vlsi
        assert Glossary.builtin("digital").fingerprint() in k_digital
        assert k_default != k_vlsi != k_digital

        # Modifying a custom glossary file changes the translate stage options key
        gfile = tmp_path / "custom_glossary.json"
        gfile.write_text(json.dumps({"keep_terms": ["minterm"]}), encoding="utf-8")
        k_custom_1 = _stage_options_key(
            "translate", PipelineOptions(domain="digital", glossary_path=gfile), cfg
        )
        gfile.write_text(json.dumps({"keep_terms": ["minterm", "warp"]}), encoding="utf-8")
        k_custom_2 = _stage_options_key(
            "translate", PipelineOptions(domain="digital", glossary_path=gfile), cfg
        )
        assert k_custom_1 != k_custom_2


# --------------------------------------------------------------------------- #
# 10. Modular Model Registry, Antigravity 512k Bridge & Calibrated Dry-Run
# --------------------------------------------------------------------------- #
class TestModularModelsAndAgentBridge:
    def test_model_registry_defaults_aliases_future_passthrough_and_custom_toml_provider(
        self, tmp_path: Path
    ) -> None:
        from mineru_md.config import AppConfig, LLMConfig, ModalConfig, ModelsConfig
        from mineru_md.llm import (
            ModelRegistry,
            ProviderPreset,
            list_available_models,
            list_provider_presets,
            register_provider_preset,
            resolve_antigravity_model_alias,
        )

        # 1. Defaults: Hydrogen zero-cost Antigravity translate, Neon polish, Modal split=64, LLM backward-compat
        assert ModalConfig().pages_per_split == 64
        assert LLMConfig().provider == "deepseek"
        assert ModelsConfig().translate_backend == "antigravity"

        default_cfg = AppConfig()
        t_spec = ModelRegistry.resolve_role("translate", default_cfg)
        assert t_spec.backend == "antigravity"
        assert t_spec.model_id == "gemini-4-hydrogen-medium"
        assert t_spec.zero_api_cost is True
        assert t_spec.context_window_tokens == 512_000
        assert t_spec.max_worker_chars == 60_000
        assert t_spec.max_chunk_chars == 20_000
        assert t_spec.max_parallel_workers == 4

        p_spec = ModelRegistry.resolve_role("polish", default_cfg)
        assert p_spec.backend == "antigravity"
        assert p_spec.model_id == "gemini-4-neon-high"
        assert p_spec.zero_api_cost is True

        a_spec = ModelRegistry.resolve_role("audit", default_cfg)
        assert a_spec.model_id == "gemini-4-neon-high"
        assert a_spec.zero_api_cost is True

        # 2. Alias resolution + arbitrary future model ID pass-through verbatim
        assert resolve_antigravity_model_alias("hydrogen") == "gemini-4-hydrogen-medium"
        assert resolve_antigravity_model_alias("hydrogen-high") == "gemini-4-hydrogen-high"
        assert resolve_antigravity_model_alias("hydrogen-low") == "gemini-4-hydrogen-low"
        assert resolve_antigravity_model_alias("neon") == "gemini-4-neon-high"
        assert resolve_antigravity_model_alias("carbon") == "gemini-4-carbon-high"
        assert (
            resolve_antigravity_model_alias("gemini-5-helium-ultra")
            == "gemini-5-helium-ultra"
        )

        # 3. Declarative TOML [models], [models.antigravity], [models.providers.<name>] + env precedence
        toml_path = tmp_path / "mineru-md.toml"
        toml_path.write_text(
            """
[models]
translate_backend = "antigravity"

[models.antigravity]
translate_model = "gemini-5-future-fast"
polish_model = "carbon"
context_window_tokens = 1000000
max_worker_chars = 80000
max_chunk_chars = 25000
max_parallel_workers = 6

[models.providers.futureapi]
display_name = "Future OpenAI-Compatible API"
base_url = "https://api.future.example/v1"
default_model = "future-v9-flash"
api_key_envs = ["FUTUREAPI_API_KEY"]
model_envs = ["FUTUREAPI_MODEL"]
input_cost_per_1m = 0.05
output_cost_per_1m = 0.15
default_workers = 12
""".strip()
            + "\n",
            encoding="utf-8",
        )

        try:
            cfg = AppConfig.load(
                config_file=toml_path,
                env={"FUTUREAPI_API_KEY": "sk-future-123"},
                load_dotenv_files=False,
            )
            t_toml = ModelRegistry.resolve_role("translate", cfg)
            assert t_toml.backend == "antigravity"
            assert t_toml.model_id == "gemini-5-future-fast"
            assert t_toml.context_window_tokens == 1_000_000
            assert t_toml.max_worker_chars == 80_000
            assert t_toml.max_chunk_chars == 25_000
            assert t_toml.max_parallel_workers == 6

            p_toml = ModelRegistry.resolve_role("polish", cfg)
            assert p_toml.model_id == "gemini-4-carbon-high"

            # Custom provider registered automatically with zero Python code edits!
            assert "futureapi" in PROVIDER_PRESETS
            assert any(p.name == "futureapi" for p in list_provider_presets())
            api_key, base_url, model = cfg.resolve_llm_endpoint("futureapi")
            assert api_key == "sk-future-123"
            assert base_url is None  # uses preset default when not overridden
            assert model is None

            api_spec = ModelRegistry.resolve_role("api:futureapi", cfg)
            assert api_spec.backend == "api"
            assert api_spec.model_id == "future-v9-flash"
            assert api_spec.max_parallel_workers == 12
            assert api_spec.zero_api_cost is False

            # Env var override beats TOML
            cfg_env = AppConfig.load(
                config_file=toml_path,
                env={
                    "MINERU_TRANSLATE_BACKEND": "api",
                    "LLM_PROVIDER": "futureapi",
                    "FUTUREAPI_MODEL": "future-v10-pro",
                    "MINERU_ANTIGRAVITY_TRANSLATE_MODEL": "hydrogen-high",
                    "MINERU_ANTIGRAVITY_MAX_WORKER_CHARS": "45000",
                },
                load_dotenv_files=False,
            )
            assert cfg_env.models.translate_backend == "api"
            assert cfg_env.models.antigravity_max_worker_chars == 45_000
            env_t = ModelRegistry.resolve_role("translate", cfg_env)
            assert env_t.backend == "api"
            assert env_t.model_id == "future-v10-pro"

            # Override back to antigravity verifies env model alias
            env_ag = ModelRegistry.resolve_role("translate", cfg_env, override_backend="antigravity")
            assert env_ag.model_id == "gemini-4-hydrogen-high"
            assert env_ag.max_worker_chars == 45_000

            # Catalog output is cleanly JSON-serializable
            catalog = list_available_models(cfg)
            serialized = json.dumps(catalog)
            assert "gemini-4-hydrogen-medium" in serialized
            assert "futureapi" in catalog["api_providers"]
            assert "futureapi" in catalog["custom_providers"]

            # Direct register_provider_preset works cleanly
            extra = ProviderPreset(
                name="direct-test-prov",
                display_name="Direct Test",
                default_model="direct-1",
                base_url="https://direct.example/v1",
                api_key_envs=("DIRECT_API_KEY",),
            )
            register_provider_preset(extra)
            assert get_preset("direct-test-prov").default_model == "direct-1"
        finally:
            PROVIDER_PRESETS.pop("futureapi", None)
            PROVIDER_PRESETS.pop("direct-test-prov", None)

    def test_agent_bridge_prepare_slices_resume_validate_and_merge_with_state(
        self, tmp_path: Path
    ) -> None:
        from mineru_md.translate import (
            merge_agent_translation,
            prepare_agent_translation,
            validate_agent_chunk,
        )

        fm = "---\ntitle: Chapter 3 Sequential Logic\ntags: [digital]\n---\n\n"
        sec1 = (
            "## 3.1 Latches and Flip-Flops\n\n"
            + ("A flip-flop samples its input on the rising edge of the clock signal. " * 12)
            + "\n\n![](images/fig3_1.png)\n\n$$\nt_{pd} = t_{pcq} + t_{setup}\n$$"
        )
        sec2 = (
            "## 3.2 Timing Analysis\n\n"
            + ("Setup time and hold time constraints prevent metastability in sequential circuits. " * 12)
        )
        sec3 = (
            "## 3.3 Finite State Machines\n\n"
            + ("An FSM transitions deterministically between states on each clock cycle. " * 12)
        )
        src_md = tmp_path / "ch03.md"
        src_md.write_text(fm + "\n\n".join([sec1, sec2, sec3]) + "\n", encoding="utf-8")

        plan_dir = tmp_path / "agent_plan"
        plan = prepare_agent_translation(
            src_md,
            plan_dir,
            domain="digital",
            max_chunk_chars=950,
            max_worker_chars=1800,
            model_id="hydrogen",
            context_window_tokens=512_000,
            resume=True,
        )

        assert plan.model_id == "gemini-4-hydrogen-medium"
        assert plan.prompt_version == PROMPT_VERSION
        assert plan.has_frontmatter is True
        assert plan.total_chunks == 3
        assert plan.done_chunks == 0
        assert plan.pending_chunks == 3
        assert (plan_dir / "system_prompt.md").is_file()
        assert (plan_dir / "manifest.json").is_file()
        assert "FORBIDDEN CALQUES:" in (plan_dir / "system_prompt.md").read_text(encoding="utf-8")

        # Worker slice packing strictly respects <= max_worker_chars
        assert len(plan.slices) >= 2
        for sl in plan.slices:
            assert sl.total_en_chars <= 1800
            assert sl.estimated_context_tokens > 0
            assert 0.0 < sl.context_utilization_pct < 50.0
            assert sl.exceeds_50pct_budget is False

        # Validate chunk catches missing heading, missing image, truncation, and strips outer fence
        en1 = plan_dir / "chunk_001.en.md"
        vi1 = plan_dir / "chunk_001.vi.md"
        vi1.write_text("Bản dịch bị mất tiêu đề và hình ảnh và cắt cụt trên", encoding="utf-8")
        ok_bad, issues_bad = validate_agent_chunk(en1, vi1)
        assert ok_bad is False
        joined_issues = "\n".join(issues_bad)
        assert "missing_images" in joined_issues
        assert "heading_count_mismatch" in joined_issues
        assert "low_char_ratio" in joined_issues

        # Write valid chunk_001 (wrapped in accidental outer ```markdown fence) + truncated chunk_002
        valid_vi1 = (
            "## 3.1 Latch và Flip-Flop\n\n"
            + ("Một flip-flop lấy mẫu đầu vào tại cạnh lên của xung nhịp một cách chính xác. " * 12)
            + "\n\n![](images/fig3_1.png)\n\n$$\nt_{pd} = t_{pcq} + t_{setup}\n$$"
        )
        vi1.write_text(f"```markdown\n{valid_vi1}\n```\n", encoding="utf-8")
        ok_good, issues_good = validate_agent_chunk(en1, vi1)
        assert ok_good is True
        assert issues_good == []

        vi2 = plan_dir / "chunk_002.vi.md"
        vi2.write_text("## 3.2 Phân tích\n\nNội dung quá ngắn trên", encoding="utf-8")

        # Resume re-plan MUST mark chunk 1 done and skip it from worker slices, keeping chunks 2 & 3 pending!
        resumed_plan = prepare_agent_translation(
            src_md,
            plan_dir,
            domain="digital",
            max_chunk_chars=950,
            max_worker_chars=1800,
            resume=True,
        )
        assert resumed_plan.done_chunks == 1
        assert resumed_plan.pending_chunks == 2
        assert resumed_plan.chunks[0].status == "done"
        assert resumed_plan.chunks[1].status == "pending"
        assert resumed_plan.chunks[1].issues
        all_slice_indices = [idx for sl in resumed_plan.slices for idx in sl.chunk_indices]
        assert all_slice_indices == [2, 3]

        # Strict merge fails when chunk 2 is invalid and chunk 3 is missing
        out_md = tmp_path / "ch03.vi.md"
        with pytest.raises(ValueError, match="chunk 002"):
            merge_agent_translation(plan_dir, out_md, strict=True)

        # Complete chunks 2 & 3 validly
        vi2.write_text(
            "## 3.2 Phân tích định thời\n\n"
            + ("Các ràng buộc setup time và hold time giúp ngăn ngừa metastability trong mạch tuần tự. " * 12),
            encoding="utf-8",
        )
        vi3 = plan_dir / "chunk_003.vi.md"
        vi3.write_text(
            "## 3.3 Máy trạng thái hữu hạn (FSM)\n\n"
            + ("Một FSM chuyển trạng thái xác định giữa các trạng thái trên mỗi chu kỳ xung nhịp. " * 12),
            encoding="utf-8",
        )

        # Pre-seed sibling .pipeline_state.json with convert stage to verify merge preserves it
        state_file = tmp_path / ".pipeline_state.json"
        state_file.write_text(
            json.dumps({"stages": {"convert": {"status": "done"}}, "artifacts": {"raw_md": str(src_md)}}),
            encoding="utf-8",
        )

        merge_res = merge_agent_translation(plan_dir, out_md, strict=True, update_state=True)
        assert merge_res.chunks_merged == 3
        assert merge_res.frontmatter_restored is True
        assert merge_res.state_updated is True
        assert merge_res.state_path == state_file

        merged_text = out_md.read_text(encoding="utf-8")
        assert merged_text.startswith(fm)
        assert "```markdown" not in merged_text
        p1 = merged_text.index("## 3.1 Latch và Flip-Flop")
        p2 = merged_text.index("## 3.2 Phân tích định thời")
        p3 = merged_text.index("## 3.3 Máy trạng thái hữu hạn (FSM)")
        assert p1 < p2 < p3

        state_data = json.loads(state_file.read_text(encoding="utf-8"))
        assert state_data["stages"]["convert"]["status"] == "done"
        t_state = state_data["stages"]["translate"]
        assert t_state["status"] == "done"
        assert t_state["provider"] == "antigravity"
        assert t_state["model"] == "gemini-4-hydrogen-medium"
        assert t_state["cost_usd"] == 0.0
        assert t_state["source_sha256"] == plan.source_sha256
        assert state_data["artifacts"]["translated_md"] == str(out_md.resolve())
        assert state_data["artifacts"]["active_md"] == str(out_md.resolve())

    def test_agent_bridge_warns_when_single_chunk_exceeds_50pct_context_budget(
        self, tmp_path: Path
    ) -> None:
        from mineru_md.translate import prepare_agent_translation

        giant_code = "```verilog\n" + ("assign a = b & c;\n" * 600) + "```\n"
        src_md = tmp_path / "giant.md"
        src_md.write_text(giant_code, encoding="utf-8")

        plan = prepare_agent_translation(
            src_md,
            tmp_path / "giant_plan",
            max_chunk_chars=20_000,
            max_worker_chars=5_000,
            context_window_tokens=30_000,
        )
        assert len(plan.slices) == 1
        assert plan.slices[0].exceeds_50pct_budget is True
        assert any("> 50% budget" in w for w in plan.warnings)

    def test_calibrated_vietnamese_dry_run_and_new_digital_banned_calques(self) -> None:
        doc = "## 1.1 Timing\n\n" + ("CMOS sequential logic setup time and hold time analysis. " * 40)

        est_ds_vi = estimate_translation(doc, TranslateOptions(provider="deepseek", target_lang="Vietnamese"))
        est_gem_vi = estimate_translation(doc, TranslateOptions(provider="gemini", target_lang="Vietnamese"))
        est_ds_fr = estimate_translation(doc, TranslateOptions(provider="deepseek", target_lang="French"))

        # DeepSeek Vietnamese output multiplier (3.8x) > Gemini Vietnamese (2.2x) > French (1.15x)
        assert est_ds_vi.estimated_output_tokens > est_gem_vi.estimated_output_tokens
        assert est_gem_vi.estimated_output_tokens > est_ds_fr.estimated_output_tokens
        ratio_ds_vs_fr = est_ds_vi.estimated_output_tokens / float(est_ds_fr.estimated_output_tokens)
        assert ratio_ds_vs_fr == pytest.approx(3.8 / 1.15, rel=0.05)
        ratio_gem_vs_fr = est_gem_vi.estimated_output_tokens / float(est_ds_fr.estimated_output_tokens)
        assert ratio_gem_vs_fr == pytest.approx(2.2 / 1.15, rel=0.05)

        # New digital domain banned calques
        g_dig = Glossary.builtin("digital")
        vi_block = g_dig.prompt_block("Vietnamese")
        assert "hold time != thời gian giữ" in vi_block
        assert "duty cycle != chu kỳ nhiệm vụ" in vi_block

