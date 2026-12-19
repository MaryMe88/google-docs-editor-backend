"""tests/test_edit_service.py

И6: прямой сценарий редактирования без HTTP (run_edit_scenario).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.contracts import EditRequest
from src.llm_client import LLMResponse
from src.prompt_builder import BuildResult
from src.services.edit_service import run_edit_scenario
from src.services.errors import InvalidLLMOutputError


def _make_body(**overrides) -> EditRequest:
    data = {
        "text": "Тестовый текст.",
        "domain": "marketing",
        "provider": "openrouter",
        "temperature": 0.3,
    }
    data.update(overrides)
    return EditRequest(**data)


def _make_builder(retrieval_meta: dict | None = None) -> MagicMock:
    builder = MagicMock()
    builder.build_prompt = MagicMock(
        return_value=BuildResult(
            prompt="built prompt",
            retrieval_meta=retrieval_meta if retrieval_meta is not None else {"k": "v"},
        )
    )
    return builder


def _make_llm_response(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="m",
        provider="openrouter",
        tokens_used=7,
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_dry_run_direct_call_no_llm() -> None:
    """dry_run: LLM не вызывается, поля ответа и retrieval_meta — как раньше."""
    body = _make_body(dry_run=True, include_retrieval_meta=False)
    builder = _make_builder(retrieval_meta={"k": "v"})
    fake_service = MagicMock(name="semantic_service")

    with patch(
        "src.services.edit_service._generate_clean_edit",
        AsyncMock(side_effect=AssertionError("LLM called in dry_run")),
    ):
        result = await run_edit_scenario(
            body=body,
            prompt_builder=builder,
            semantic_index_service=fake_service,
        )

    assert result.edited_text == body.text
    assert result.report is None
    assert result.dry_run is True
    assert result.usage == {}
    assert result.raw_response == {}
    assert result.retrieval_meta == {"k": "v"}
    builder.build_prompt.assert_called_once()
    call_req = builder.build_prompt.call_args.args[0]
    assert call_req.options.semantic_index_service is fake_service


@pytest.mark.asyncio
async def test_success_text_only_direct_call() -> None:
    """text_only: edited_text, model/provider, usage, finish_reason, retrieval_meta=None."""
    body = _make_body(include_retrieval_meta=False)
    builder = _make_builder()
    fake_response = _make_llm_response("Чистый текст.")

    with patch(
        "src.services.edit_service.call_with_fallback",
        AsyncMock(return_value=fake_response),
    ):
        result = await run_edit_scenario(
            body=body,
            prompt_builder=builder,
            semantic_index_service=None,
        )

    assert result.edited_text == "Чистый текст."
    assert result.report is None
    assert result.model == "m"
    assert result.provider == "openrouter"
    assert result.dry_run is False
    assert result.usage == {"tokens_used": 7}
    assert result.raw_response == {"finish_reason": "stop"}
    assert result.retrieval_meta is None


@pytest.mark.asyncio
async def test_guard_failure_raises_invalid_llm_output_error() -> None:
    """Два невалидных ответа -> InvalidLLMOutputError с reasons (2 вызова LLM)."""
    body = _make_body()
    builder = _make_builder()
    bad = _make_llm_response("[PERSON_NAME] важно учесть.")
    mock_call = AsyncMock(return_value=bad)

    with patch("src.services.edit_service.call_with_fallback", mock_call):
        with pytest.raises(InvalidLLMOutputError) as excinfo:
            await run_edit_scenario(
                body=body,
                prompt_builder=builder,
                semantic_index_service=None,
            )

    assert mock_call.await_count == 2
    assert excinfo.value.reasons


@pytest.mark.asyncio
async def test_provider_order_first_is_requested() -> None:
    """Первый провайдер — запрошенный, остальные — отсортированы без дубля."""
    body = _make_body(provider="openai")
    builder = _make_builder()
    fake_response = _make_llm_response("ok")
    mock_call = AsyncMock(return_value=fake_response)

    with patch("src.services.edit_service.call_with_fallback", mock_call):
        await run_edit_scenario(
            body=body,
            prompt_builder=builder,
            semantic_index_service=None,
        )

    kwargs = mock_call.call_args.kwargs
    providers = kwargs["providers"]
    assert providers[0] == "openai"
    assert "openai" not in providers[1:]
    assert providers[1:] == sorted(providers[1:])
    assert kwargs["max_retries_per_provider"] == 2
