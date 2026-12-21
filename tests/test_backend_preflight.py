from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from mm_memory_bench.methods.backends import (
    ContextWindowExceeded,
    OpenAICompatibleQwenVL,
    estimate_multimodal_input_tokens,
)
from mm_memory_bench.methods.base import GenerationConfig


def image_url(width: int, height: int) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_local_multimodal_estimate_uses_patch_dimensions() -> None:
    messages = [{
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": image_url(720, 480)}}],
    }]
    # ceil(720/32) * ceil(480/32) = 345 patches; 1.25 safety multiplier.
    assert estimate_multimodal_input_tokens(messages) == 16 + 432


def test_text_overflow_has_no_resize_budget() -> None:
    client = OpenAICompatibleQwenVL(GenerationConfig(max_model_len=32), token_count_mode="local")
    with pytest.raises(ContextWindowExceeded) as error:
        client.complete([{"role": "user", "content": "x" * 120}])
    assert error.value.image_max_edge == 0


@pytest.mark.parametrize("cap", [2500, 512, 0])
def test_reader_overflow_resizes_frames_and_binds_error_rows(tmp_path, monkeypatch, cap) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_memix_answers_from_retrieval as reader

    ids = ["a", "b", "c"]
    retrieval = {"question_id": "q", "retrieved_memory_ids": ids}
    for name, data in {
        "manifest.json": {},
        "state.json": {"context_id": "c"},
        "retrieval.jsonl": retrieval,
        "questions.jsonl": {"question_id": "q", "context_id": "c", "prompt": []},
    }.items():
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "assets.jsonl").touch()
    (tmp_path / "memories.jsonl").touch()
    output = tmp_path / "predictions.jsonl"
    edges = []

    def hydrate(*, answer_model, **kwargs):
        def generate(question, evidence_ids, *, image_max_edge=0):
            edges.append(image_max_edge)
            width = min(image_max_edge or 1920, 1920)
            frame = {"type": "image_url", "image_url": {"url": image_url(width, width * 9 // 16)}}
            frames = [frame] * (8 * len(evidence_ids))
            return answer_model.complete([{"role": "user", "content": frames}])

        return SimpleNamespace(
            _record_by_id=dict.fromkeys(ids), _generate_answer=generate, end_context=lambda: None,
        )

    def post(self, route, payload):
        assert route == "/chat/completions"
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(reader, "core_hash", lambda root: "stub")
    monkeypatch.setattr(reader, "hydrate_reader", hydrate)
    monkeypatch.setattr(OpenAICompatibleQwenVL, "_post", post)
    monkeypatch.setattr(sys, "argv", [
        "reader", "--bundle", str(tmp_path), "--checkpoint-root", str(tmp_path),
        "--memix-repo", str(tmp_path), "--retrieval", str(tmp_path / "retrieval.jsonl"),
        "--output", str(output), "--allow-variable-retrieval", "--token-count-mode", "local",
        "--record-errors", "--retries", "1", "--overflow-image-max-edge", str(cap),
    ])
    assert reader.main() == (0 if cap else 1)
    metadata = json.loads(output.read_text(encoding="utf-8"))["metadata"]
    contract = metadata["reader_run_contract"]
    assert contract["retrieval_row_sha256"] == reader.retrieval_contract_sha256(retrieval)
    if cap:
        assert edges == [0, metadata["overflow_image_max_edge"]]
        assert 0 < edges[1] <= cap and edges[1] < 1920
        assert metadata["reader_preflight_tokens"] < 32768 <= metadata["original_input_tokens"]
    else:
        assert edges == [0]
        assert metadata["status"] == "error"


def test_hosted_auto_mode_skips_private_tokenize_route() -> None:
    routes: list[str] = []

    def transport(route, payload):
        routes.append(route)
        return {
            "choices": [{"message": {"content": "answer"}}],
            "usage": {"prompt_tokens": 123},
        }

    model = OpenAICompatibleQwenVL(
        GenerationConfig(model="gpt-5.6-sol", base_url="https://gateway.example/v1"),
        transport=transport,
        token_count_mode="auto",
    )
    assert model.complete([{"role": "user", "content": "question"}]) == "answer"
    assert routes == ["/chat/completions"]
    assert model.last_preflight_source == "hosted_gateway_local_estimate"
    assert model.last_preflight_tokens is not None
    assert model.last_input_tokens == 123


def test_empty_assistant_content_is_an_error() -> None:
    def transport(route, payload):
        return {"choices": [{"message": {"content": ""}}]}

    model = OpenAICompatibleQwenVL(
        GenerationConfig(model="gpt-5.6-sol", base_url="https://gateway.example/v1"),
        transport=transport,
        token_count_mode="local",
    )
    with pytest.raises(RuntimeError, match="empty assistant content"):
        model.complete([{"role": "user", "content": "question"}])


def test_deepseek_none_disables_thinking_and_records_completion_tokens() -> None:
    payloads = []

    def transport(route, payload):
        payloads.append(payload)
        return {
            "choices": [{"message": {"content": "answer"}}],
            "usage": {"prompt_tokens": 41, "completion_tokens": 7},
        }

    model = OpenAICompatibleQwenVL(
        GenerationConfig(
            model="deepseek-v4-flash",
            base_url="https://api.deepseek.com",
            reasoning_effort="none",
        ),
        transport=transport,
        token_count_mode="local",
    )
    assert model.complete([{"role": "user", "content": "question"}]) == "answer"
    assert payloads[0]["thinking"] == {"type": "disabled"}
    assert payloads[0]["temperature"] == 0
    assert model.last_input_tokens == 41
    assert model.last_completion_tokens == 7
