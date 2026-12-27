"""tests/test_edit_cancellation.py

И4.4: поведение при отмене запроса в run_edit_scenario.
"""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.contracts import EditRequest
from src.llm_client import LLMResponse
from src.prompt_builder import BuildResult
from src.semantic_index import SemanticIndex, SemanticIndexService
from src.services.edit_service import run_edit_scenario


def _make_body(**overrides) -> EditRequest:
    data = {
        "text": "Тестовый текст.",
        "domain": "marketing",
        "provider": "openrouter",
        "temperature": 0.3,
    }
    data.update(overrides)
    return EditRequest(**data)


def _make_llm_response(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="m",
        provider="openrouter",
        tokens_used=7,
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_cancellation_during_build_does_not_call_llm() -> None:
    """Отмена во время сборки: LLM не вызывается; сборка дорабатывает в потоке."""
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    build_calls: list[int] = []

    def slow_build(_request):
        build_calls.append(1)
        started.set()
        release.wait(timeout=5.0)
        finished.set()
        return BuildResult(prompt="stub", retrieval_meta={})

    builder = MagicMock()
    builder.build_prompt = slow_build
    body = _make_body(dry_run=False)
    llm_mock = AsyncMock()

    with patch("src.services.edit_service._generate_clean_edit", llm_mock):
        task = asyncio.create_task(
            run_edit_scenario(
                body=body,
                prompt_builder=builder,
                semantic_index_service=None,
            )
        )
        deadline = time.monotonic() + 5.0
        while not started.is_set():
            await asyncio.sleep(0.01)
            assert time.monotonic() < deadline, "build_prompt не начался"

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        release.set()
        assert finished.wait(timeout=5.0), "Сборка в потоке не завершилась после release"

    assert llm_mock.call_count == 0, "LLM не должен вызываться после отмены"
    assert len(build_calls) == 1, "Сборка должна была начаться ровно один раз"


@pytest.mark.asyncio
async def test_next_request_after_cancellation_succeeds() -> None:
    """После отмены следующий обычный запрос возвращает корректный ответ."""
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_build(_request):
        started.set()
        release.wait(timeout=5.0)
        finished.set()
        return BuildResult(prompt="stub", retrieval_meta={})

    builder_cancel = MagicMock()
    builder_cancel.build_prompt = slow_build

    with patch("src.services.edit_service._generate_clean_edit", AsyncMock()):
        task = asyncio.create_task(
            run_edit_scenario(
                body=_make_body(dry_run=False),
                prompt_builder=builder_cancel,
                semantic_index_service=None,
            )
        )
        deadline = time.monotonic() + 5.0
        while not started.is_set():
            await asyncio.sleep(0.01)
            assert time.monotonic() < deadline

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        assert finished.wait(timeout=5.0)

    builder_next = MagicMock()
    builder_next.build_prompt = MagicMock(
        return_value=BuildResult(prompt="built prompt", retrieval_meta={"k": "v"})
    )
    fake_response = _make_llm_response("Чистый текст.")

    with patch(
        "src.services.edit_service.call_with_fallback",
        AsyncMock(return_value=fake_response),
    ):
        result = await asyncio.wait_for(
            run_edit_scenario(
                body=_make_body(dry_run=False, include_retrieval_meta=False),
                prompt_builder=builder_next,
                semantic_index_service=None,
            ),
            timeout=10.0,
        )

    assert result.edited_text == "Чистый текст."
    assert result.dry_run is False
    assert result.model == "m"
    assert result.provider == "openrouter"


def test_semantic_locks_are_free() -> None:
    """_lock у SemanticIndexService и _search_lock у SemanticIndex свободны."""
    service = SemanticIndexService()
    service.set_entries(
        [
            {"id": "a1", "name": "МаркерA1", "tags": ["grammar"]},
        ]
    )
    assert service._lock.acquire(blocking=False), "SemanticIndexService._lock занят"
    service._lock.release()

    index = SemanticIndex()
    assert index._search_lock.acquire(blocking=False), "SemanticIndex._search_lock занят"
    index._search_lock.release()
