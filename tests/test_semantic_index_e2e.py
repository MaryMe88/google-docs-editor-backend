"""W1: полная цепочка HTTP -> _semantic_rerank с реальным PromptBuilder.

Проверяет, что app.state.semantic_index проходит через все слои
(edit.py -> BuildOptions -> KnowledgeBlockRequest -> ProcessContext ->
retrieval_fn -> _apply_semantic_rerank_if_needed -> _semantic_rerank ->
service.ensure) и не подменяется на _default_service где-то по пути.

История: изначально conftest.py содержал session-autouse
mock_semantic_rerank, патчивший src.knowledge_retrieval._semantic_rerank.
В CF.1 этот мок удалён; вместо него conftest.py изолирует файловый
кэш (_isolate_semantic_cache → _CACHE_PATH/_CACHE_META_PATH = tmp_path).
Локальный patch(..., _REAL_RERANK) сохранён как защита от будущих
изменений conftest.py.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.knowledge_retrieval import _semantic_rerank as _REAL_RERANK
from src.main import app
from src.prompt_builder import PromptBuilder


def _setup_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.delenv("API_SECRET_KEY", raising=False)
    monkeypatch.setenv("PYTEST_RUNNING", "true")


def _make_real_service() -> tuple[MagicMock, MagicMock]:
    """Возвращает (service, index) — MagicMock-сервис с явным ensure/search."""
    fake_index = MagicMock(name="fake_index")
    fake_index.is_ready.return_value = True
    fake_index.search.return_value = [({"name": "x"}, 0.9), ({"name": "y"}, 0.1)]

    fake_service = MagicMock(name="fake_service")
    fake_service.ensure.return_value = fake_index
    return fake_service, fake_index


def _post_dry_run(
    client: TestClient,
    *,
    deep_semantic_search: bool,
) -> None:
    response = client.post(
        "/api/edit",
        json={
            "text": "Это тестовый текст.",
            "domain": "blog",
            "provider": "openrouter",
            "dry_run": True,
            "deep_semantic_search": deep_semantic_search,
        },
    )
    assert response.status_code == 200, response.text


def test_full_chain_http_to_rerank_uses_app_state_service(
    builder: PromptBuilder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP /api/edit с deep_semantic_search=True доходит до _semantic_rerank
    и вызывает service.ensure с сервисом из app.state, а не с _default_service.

    ensure может вызываться несколько раз (по числу KB-блоков, каждый
    проходит _semantic_rerank). Инвариант: минимум один вызов, каждый —
    с правильным аргументом; _default_service.ensure не тронут.
    """
    _setup_env(monkeypatch)
    builder.load_full_kb()

    fake_service, fake_index = _make_real_service()

    import src.semantic_index as si

    with patch("src.main.PromptBuilder", return_value=MagicMock()):
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.main._collect_semantic_entries",
                    return_value=[{"id": "1", "name": "grammar"}],
                ):
                    with patch(
                        "src.knowledge_retrieval._semantic_rerank",
                        _REAL_RERANK,
                    ):
                        with patch.object(si._default_service, "ensure") as default_ensure:
                            with TestClient(app) as client:
                                app.state.prompt_builder = builder
                                app.state.semantic_index = fake_service

                                _post_dry_run(client, deep_semantic_search=True)

    assert (
        fake_service.ensure.call_count >= 1
    ), "цепочка не дошла до _semantic_rerank — service.ensure ни разу не вызван"
    for c in fake_service.ensure.call_args_list:
        assert c.args == ("cointegrated/rubert-tiny2",), c
    assert fake_service.ensure.call_count == fake_index.search.call_count, (
        "каждый вызов ensure должен сопровождаться search "
        f"(ensure={fake_service.ensure.call_count}, "
        f"search={fake_index.search.call_count})"
    )
    default_ensure.assert_not_called()


def test_deep_semantic_search_false_does_not_call_ensure(
    builder: PromptBuilder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """deep_semantic_search=False -> _semantic_rerank early-return по weight=0,
    service.ensure и index.search не вызываются."""
    _setup_env(monkeypatch)
    builder.load_full_kb()

    fake_service, fake_index = _make_real_service()

    with patch("src.main.PromptBuilder", return_value=MagicMock()):
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.main._collect_semantic_entries",
                    return_value=[{"id": "1", "name": "grammar"}],
                ):
                    with patch(
                        "src.knowledge_retrieval._semantic_rerank",
                        _REAL_RERANK,
                    ):
                        with TestClient(app) as client:
                            app.state.prompt_builder = builder
                            app.state.semantic_index = fake_service

                            _post_dry_run(client, deep_semantic_search=False)

    fake_service.ensure.assert_not_called()
    fake_index.search.assert_not_called()
