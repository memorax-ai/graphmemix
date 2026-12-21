"""Checkpoint and Reader regressions using deterministic frames, without models."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from mm_memory_bench.methods import concrete_memix as memix


def video(memory_id, *paths):
    return {
        "memory_id": memory_id, "kind": "media",
        "content": [{"type": "video", "path": str(p), "asset_id": p.name} for p in paths],
    }


def sample(path, count, *, max_edge=0):
    if not Path(path).is_file():
        raise RuntimeError("unavailable")
    return [
        "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes() + bytes([i])).decode()
        for i in range(count)
    ]


@pytest.fixture
def clips(tmp_path, monkeypatch):
    monkeypatch.setattr(memix, "_load_memix_core", Mock())
    monkeypatch.setattr(memix.ConcreteMemixMethod, "_core_hash", lambda self: "test")
    monkeypatch.setattr(memix, "uniformly_sample_video", sample)
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.write_bytes(b"first")
    b.write_bytes(b"second")
    return a, b


def test_frames_do_not_alias_across_video_parts_or_unicode_ids(tmp_path, clips):
    a, b = clips
    method = memix.ConcreteMemixMethod(
        embedder=Mock(), index=Mock(), checkpoint_dir=tmp_path, video_frames=2,
    )
    method.begin_context({"context_id": "c"})
    _, first = method._adapt_memory(video("视频甲", a))
    _, second = method._adapt_memory(video("视频乙", b))
    _, together = method._adapt_memory(video("multi", a, b))
    expected = [b"first\0", b"first\1", b"second\0", b"second\1"]
    for units in (first + second, together):
        assert [Path(unit["image"]).read_bytes() for unit in units] == expected


def test_fixed_reader_reuses_intact_frames_and_falls_back(tmp_path, clips, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_memix_answers_from_retrieval as reader

    monkeypatch.setattr(reader, "core_hash", lambda root: "test")
    a, _ = clips
    method = memix.ConcreteMemixMethod(
        embedder=Mock(dimension=2), index=Mock(), checkpoint_dir=tmp_path, video_frames=2,
    )
    method.begin_context({"context_id": "c"})
    record, units = method._adapt_memory(video("m", a))
    state = method._state_dir() / "state.json"
    state.write_text(json.dumps({
        "config": method._checkpoint_config(), "context_id": "c", "records": [record],
    }), encoding="utf-8")
    client = Mock()
    restored = reader.hydrate_reader(
        checkpoint_state=state, memix_repo=tmp_path, generation=method.generation,
        answer_model=client, source_top_k=10, public_source_ids={}, public_asset_paths={a.name: str(a)},
    )
    decode = Mock(wraps=sample)
    monkeypatch.setattr(memix, "uniformly_sample_video", decode)
    restored._generate_answer({}, ["m"])
    decode.assert_not_called()
    parts = client.complete.call_args.args[0][0]["content"]
    assert [p["image_url"]["url"] for p in parts if p["type"] == "image_url"] == sample(a, 2)

    part = restored._record_by_id["m"]["content"][0]
    restored._reader_video_frames(part, max_edge=512)
    decode.assert_called_once_with(str(a), 2, max_edge=512)
    restored.video_frames = 1
    assert restored._reader_video_frames(part, max_edge=0) == sample(a, 1)
    restored.video_frames = 2
    jpeg = Path(units[1]["image"])
    original = jpeg.read_bytes()
    jpeg.write_bytes(b"damaged")
    assert restored._reader_video_frames(part, max_edge=0) == sample(a, 2)
    jpeg.write_bytes(original)
    a.write_bytes(b"replacement")
    assert restored._reader_video_frames(part, max_edge=0) == sample(a, 2)
    del part["frame_cache"]  # legacy checkpoint
    assert restored._reader_video_frames(part, max_edge=0) == sample(a, 2)
    assert decode.call_count == 5


@pytest.mark.parametrize("partial", [False, True])
def test_resume_repairs_only_failed_media_and_preserves_faiss_ids(tmp_path, clips, partial):
    pytest.importorskip("faiss")
    a, b = clips
    missing = tmp_path / "late.mp4"
    target = video("target", a, missing) if partial else video("target", missing)
    other = video("other", b)

    def encode(units):
        return np.array([
            [1, 0] if u["memory_id"] == "other" else [0, 1]
            for u in units
        ], dtype=np.float32)

    def resume():
        encoder = Mock(dimension=2, encode_units=Mock(side_effect=encode))
        m = memix.ConcreteMemixMethod(embedder=encoder, checkpoint_dir=tmp_path, video_frames=2)
        m.begin_context({"context_id": "c"})
        m.ingest(target)
        m.ingest(other)
        m.end_context()
        return m

    first = resume()
    again = resume()
    assert len(again._media_failures) == 1
    again.embedder.encode_units.assert_not_called()
    missing.write_bytes(b"available")
    repaired = resume()
    assert not repaired._media_failures
    repaired.embedder.encode_units.assert_called_once()
    assert {u["memory_id"] for u in repaired.embedder.encode_units.call_args.args[0]} == {"target"}
    final = resume()
    final.embedder.encode_units.assert_not_called()
    assert not final._media_failures
    assert len(final._records) == 2
    assert len(final._embedding_units) == (6 if partial else 4)
    assert all("image" in u for u in final._embedding_units)
    state = json.loads((final._state_dir() / "state.json").read_text(encoding="utf-8"))
    final.index.load(final._state_dir() / state["index_file"])
    _, ids = final.index.search(np.array([[1, 0]], dtype=np.float32), 2)
    assert set(ids[0]) == {
        i for i, unit in enumerate(first._embedding_units) if unit["memory_id"] == "other"
    }
