"""tests/test_edit_responsiveness.py

И4: граница тяжёлой работы.

1. Синхронный build_prompt выполняется в рабочем потоке и не блокирует
   event loop (heartbeat продолжает тикать).
2. Два потока, одновременно вызывающие SemanticIndexService.ensure(),
   строят индекс (и загружают модель) ровно один раз.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from src.prompt_builder import BuildResult
from src.semantic_index import SemanticIndexService


def _max_gap(ts: list[float]) -> float:
    return max((ts[i + 1] - ts[i] for i in range(len(ts) - 1)), default=0.0)


@pytest.mark.asyncio
async def test_edit_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Пока build_prompt спит в потоке, heartbeat тикает с шагом ~10 мс."""
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setenv("PYTEST_RUNNING", "true")
    monkeypatch.delenv("API_SECRET_KEY", raising=False)

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    build_times: dict[str, float] = {}

    def slow_build(_request):
        build_times["started"] = time.monotonic()
        started.set()
        release.wait(timeout=1.0)
        build_times["finished"] = time.monotonic()
        finished.set()
        return BuildResult(prompt="stub", retrieval_meta={})

    with patch("src.main.PromptBuilder") as mock_pb_cls:
        pb = MagicMock()
        pb.startup_check = MagicMock()
        pb.load_full_kb = MagicMock()
        pb.build_prompt = slow_build
        mock_pb_cls.return_value = pb
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch("src.main._collect_semantic_entries", return_value=[]):
                    from src.main import app, lifespan

                    async with lifespan(app):
                        transport = ASGITransport(app=app)
                        async with AsyncClient(
                            transport=transport,
                            base_url="http://test",
                        ) as client:
                            t0 = time.monotonic()
                            heartbeats: list[float] = []
                            stop = [False]

                            async def heartbeat() -> None:
                                while not stop[0]:
                                    heartbeats.append(time.monotonic() - t0)
                                    await asyncio.sleep(0.01)

                            hb_task = asyncio.create_task(heartbeat())
                            post_task = asyncio.create_task(
                                client.post(
                                    "/api/edit",
                                    json={
                                        "text": "hello world",
                                        "domain": "blog",
                                        "dry_run": True,
                                        "provider": "openrouter",
                                    },
                                )
                            )
                            r = None
                            try:
                                deadline = time.monotonic() + 5.0
                                while not started.is_set():
                                    await asyncio.sleep(0.01)
                                    assert time.monotonic() < deadline, "build_prompt не начался"

                                await asyncio.sleep(0.2)

                                release.set()
                                r = await asyncio.wait_for(post_task, timeout=10.0)
                            finally:
                                release.set()
                                stop[0] = True
                                await hb_task
                                if not post_task.done():
                                    post_task.cancel()
                                    with contextlib.suppress(asyncio.CancelledError):
                                        await post_task

                            assert r is not None
                            assert r.status_code == 200, r.text

                            started_at = build_times["started"] - t0
                            finished_at = build_times["finished"] - t0
                            ticks_during_build = sum(
                                1 for ts in heartbeats if started_at <= ts <= finished_at
                            )
                            assert ticks_during_build >= 5, (
                                "event loop не продвигался во время build_prompt: "
                                f"ticks={ticks_during_build}, "
                                f"started={started_at:.3f}, "
                                f"finished={finished_at:.3f}"
                            )

                            gap = _max_gap(heartbeats)
                            assert gap < 0.2, (
                                "event loop blocked during build_prompt: "
                                f"max heartbeat gap {gap:.3f}s"
                            )


def test_concurrent_ensure_builds_once() -> None:
    """Два потока одновременно зовут ensure — encode вызывается ровно один раз."""
    service = SemanticIndexService()
    service.set_entries(
        [
            {"id": "a1", "name": "МаркерA1", "tags": ["grammar"]},
            {"id": "a2", "name": "МаркерA2", "tags": ["grammar"]},
        ]
    )

    class _CountingEncoder:
        def __init__(self) -> None:
            self.encode_calls = 0

        def encode(
            self,
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=None,
        ) -> np.ndarray:
            self.encode_calls += 1
            return np.asarray([[0.1, 0.2, 0.3, 0.4] for _ in texts], dtype=np.float32)

    encoder = _CountingEncoder()
    barrier = threading.Barrier(2)
    results: list = []

    def worker() -> None:
        barrier.wait()
        results.append(service.ensure("cointegrated/rubert-tiny2"))

    with patch("src.semantic_index.SemanticIndex._get_model", return_value=encoder):
        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert len(results) == 2
    assert results[0] is not None
    assert results[0] is results[1]
    assert encoder.encode_calls == 1
