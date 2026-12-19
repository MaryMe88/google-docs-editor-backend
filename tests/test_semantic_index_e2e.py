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

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config_models.domain import KnowledgeBase
from src.knowledge_retrieval import _semantic_rerank as _REAL_RERANK
from src.main import app, lifespan
from src.prompt_builder import PromptBuilder
from src.rate_limit import limiter
from src.routers.edit import router as edit_router
from src.services.edit_service import _build_dry_run_response as _real_build_dry_run_response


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


class _HttpFakeEncoder:
    """Детерминированный encoder для HTTP e2e: маркеры A1/A2/B1/B2/QA/QB."""

    def __init__(self) -> None:
        self.encode_calls: list[list[str]] = []

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.encode_calls.append(list(texts))
        out: list[list[float]] = []
        for text in texts:
            if "QA" in text or "A2" in text:
                v = [1.0, 0.0, 0.0, 0.0]
            elif "A1" in text:
                v = [0.0, 1.0, 0.0, 0.0]
            elif "QB" in text or "B2" in text:
                v = [0.0, 0.0, 1.0, 0.0]
            elif "B1" in text:
                v = [0.0, 0.0, 0.0, 1.0]
            else:
                raise AssertionError(f"unknown text for encoder: {text!r}")
            out.append(v)
        return np.asarray(out, dtype=np.float32)


def _make_test_app() -> FastAPI:
    """Test-local приложение с production lifespan и production edit router."""
    test_app = FastAPI(lifespan=lifespan)
    test_app.state.limiter = limiter
    test_app.include_router(edit_router)
    return test_app


def test_http_semantic_effect_changes_order_and_isolates_apps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2: deep_semantic_search меняет порядок через HTTP, A/B/A изолированы.

    Синтетическая KB на границе load_knowledge_base; encoder
    детерминированный; LLM-граница запрещена fail-fast guard-ом.
    """
    _setup_env(monkeypatch)

    cards_a = [
        {"id": "a1", "name": "МаркерA1", "rule": "правило A1", "tags": ["grammar"]},
        {"id": "a2", "name": "МаркерA2", "rule": "правило A2", "tags": ["grammar"]},
    ]
    cards_b = [
        {"id": "b1", "name": "МаркерB1", "rule": "правило B1", "tags": ["grammar"]},
        {"id": "b2", "name": "МаркерB2", "rule": "правило B2", "tags": ["grammar"]},
    ]

    ctx = {"app": "A"}

    def fake_load_kb(kb_path, active_tags=None, intent=None, load_all=True):
        cards = cards_a if ctx["app"] == "A" else cards_b
        return KnowledgeBase(grammar_errors=[dict(c) for c in cards])

    encoder = _HttpFakeEncoder()
    app_a = _make_test_app()
    app_b = _make_test_app()
    prompts_seen: list[str] = []

    def spy_build(body, prompt, retrieval_meta):
        prompts_seen.append(prompt)
        return _real_build_dry_run_response(body, prompt, retrieval_meta)

    import src.semantic_index as si

    with patch("src.prompt_builder.builder.load_knowledge_base", side_effect=fake_load_kb):
        with patch("src.main.PromptBuilder.startup_check", lambda self: None):
            with patch("src.semantic_index.SemanticIndex._get_model", return_value=encoder):
                with patch(
                    "src.services.edit_service._build_dry_run_response", side_effect=spy_build
                ):
                    with patch(
                        "src.services.edit_service._generate_clean_edit",
                        side_effect=AssertionError("LLM called in dry_run"),
                    ):
                        with patch.object(si._default_service, "ensure") as default_ensure:
                            ctx["app"] = "A"
                            with TestClient(app_a) as client_a:
                                ctx["app"] = "B"
                                with TestClient(app_b) as client_b:

                                    def post(client, *, text: str, deep: bool):
                                        resp = client.post(
                                            "/api/edit",
                                            json={
                                                "text": text,
                                                "domain": "blog",
                                                "provider": "openrouter",
                                                "dry_run": True,
                                                "deep_semantic_search": deep,
                                                "include_few_shot": False,
                                            },
                                        )
                                        assert resp.status_code == 200, resp.text
                                        return resp

                                    # 1. A холодный, deep=False: keyword-порядок, индекс не построен
                                    ctx["app"] = "A"
                                    r1 = post(client_a, text="запрос QA", deep=False)
                                    assert r1.json()["retrieval_meta"]["grammar"]["entry_ids"] == [
                                        "a1",
                                        "a2",
                                    ]
                                    assert app_a.state.semantic_index.get() is None
                                    p1 = prompts_seen[-1]
                                    assert p1.index("правило A1") < p1.index("правило A2")

                                    # 2. A, deep=True: семантика переставляет A2 вперёд
                                    ctx["app"] = "A"
                                    r2 = post(client_a, text="запрос QA", deep=True)
                                    assert r2.json()["retrieval_meta"]["grammar"]["entry_ids"] == [
                                        "a2",
                                        "a1",
                                    ]
                                    index_a = app_a.state.semantic_index.get()
                                    assert index_a is not None
                                    p2 = prompts_seen[-1]
                                    assert p2.index("правило A2") < p2.index("правило A1")
                                    a_encodes = sum(
                                        1 for c in encoder.encode_calls if any("A1" in t for t in c)
                                    )
                                    assert a_encodes == 1

                                    # 3. B, deep=True: B2→B1, без карточек A
                                    ctx["app"] = "B"
                                    r3 = post(client_b, text="запрос QB", deep=True)
                                    assert r3.json()["retrieval_meta"]["grammar"]["entry_ids"] == [
                                        "b2",
                                        "b1",
                                    ]
                                    pb = prompts_seen[-1]
                                    assert "правило A1" not in pb
                                    assert "правило A2" not in pb
                                    assert app_b.state.semantic_index.get() is not None

                                    # 4. A, deep=True повторно: тот же индекс, порядок A2→A1
                                    ctx["app"] = "A"
                                    r4 = post(client_a, text="запрос QA", deep=True)
                                    assert r4.json()["retrieval_meta"]["grammar"]["entry_ids"] == [
                                        "a2",
                                        "a1",
                                    ]
                                    assert app_a.state.semantic_index.get() is index_a
                                    assert (
                                        sum(
                                            1
                                            for c in encoder.encode_calls
                                            if any("A1" in t for t in c)
                                        )
                                        == 1
                                    )

                                    # 5. A прогретый, deep=False: keyword-порядок, без новых encode
                                    ctx["app"] = "A"
                                    encodes_before = len(encoder.encode_calls)
                                    r5 = post(client_a, text="запрос QA", deep=False)
                                    assert r5.json()["retrieval_meta"]["grammar"]["entry_ids"] == [
                                        "a1",
                                        "a2",
                                    ]
                                    assert len(encoder.encode_calls) == encodes_before

                            default_ensure.assert_not_called()
