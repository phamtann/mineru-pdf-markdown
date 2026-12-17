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
    PROVIDER_PRESETS,
    ChatResponse,
    CheckpointStore,
    LLMAuthError,
    LLMClient,
    LLMRateLimitError,
    TokenBucketRateLimiter,
    build_salt,
    get_preset,
    resolve_provider_settings,
)
from mineru_md.translate import (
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
        for term in (
            "latch",
            "flip-flop",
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
        assert "mạch chốt (latch)" in block
        assert "thời gian thiết lập (setup time)" in block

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
        assert "mạch chốt" not in fr_block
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
