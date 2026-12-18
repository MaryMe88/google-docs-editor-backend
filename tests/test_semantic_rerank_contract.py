"""
tests/test_semantic_rerank_contract.py
=======================================
Итерация 5 дорожной карты: контрактные тесты для _semantic_rerank
и ленивой загрузки семантической модели.

Проверяют обязательные сценарии:
1. deep search выключен (semantic_weight=0) — entries возвращаются как есть;
2. пустой список кандидатов — модель не грузится;
3. ошибка загрузки модели — retrieval не падает, entries как есть;
4. обычный retrieval без подготовленного индекса — модель не грузится.

Все тесты используют мок SemanticIndex._get_model, без реальной модели
и без сети.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.knowledge_retrieval import _semantic_rerank
from src.semantic_index import reset_semantic_index


@pytest.fixture(autouse=True)
def _clean_semantic_state() -> None:
    """Сбрасываем глобальное состояние semantic index до и после каждого теста."""
    reset_semantic_index()
    yield
    reset_semantic_index()


def test_deep_search_disabled_returns_entries_unchanged() -> None:
    """deep_semantic_search=False (semantic_weight=0) — entries неизменны, модель не грузится."""
    entries = [{"id": "1"}, {"id": "2"}, {"id": "3"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        result = _semantic_rerank(entries, "some query", semantic_weight=0.0)

    assert result == entries
    mock_get_model.assert_not_called()


def test_semantic_rerank_returns_empty_on_empty_candidates() -> None:
    """Пустой список кандидатов — пустой результат, модель не грузится."""
    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        result = _semantic_rerank([], "some query", semantic_weight=0.35)

    assert result == []
    mock_get_model.assert_not_called()


def test_semantic_rerank_returns_entries_on_model_load_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ошибка загрузки модели (ImportError из _get_model через явный сервис) —
    retrieval не падает, entries возвращаются как есть.
    """
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    from src.semantic_index import SemanticIndexService

    entries = [{"id": "1"}, {"id": "2"}]
    real_service = SemanticIndexService()
    real_service.set_entries([{"id": "1", "name": "a"}])

    with patch(
        "src.semantic_index.SemanticIndex._get_model",
        side_effect=ImportError("sentence-transformers not installed"),
    ):
        result = _semantic_rerank(entries, "some query", semantic_weight=0.35, service=real_service)

    assert result == entries


def test_semantic_rerank_without_entries_does_not_load_model() -> None:
    """
    Обычный retrieval: явный сервис без записей — модель не грузится,
    entries возвращаются как есть.
    """
    from src.semantic_index import SemanticIndexService

    entries = [{"id": "1"}, {"id": "2"}]
    empty_service = SemanticIndexService()

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        result = _semantic_rerank(
            entries, "some query", semantic_weight=0.35, service=empty_service
        )

    assert result == entries
    mock_get_model.assert_not_called()


def test_semantic_rerank_no_fallback_when_service_none() -> None:
    """service=None означает отказ от rerank, а не поход в _default_service."""
    entries = [{"id": "1"}, {"id": "2"}]

    with patch("src.semantic_index.ensure_semantic_index") as mock_ensure:
        result = _semantic_rerank(entries, "some query", semantic_weight=0.35, service=None)

    mock_ensure.assert_not_called()
    assert result == entries


# ---------------------------------------------------------------------------
# N1: ImportError из index.search — узкий fallback (карта от 18.12.2026)
# ---------------------------------------------------------------------------


def test_semantic_rerank_returns_entries_on_search_import_error() -> None:
    """ImportError из search (готовый индекс) — entries возвращаются как есть."""
    entries = [{"id": "1"}, {"id": "2"}, {"id": "3"}]

    class FakeIndex:
        def is_ready(self) -> bool:
            return True

        def search(self, query: str, top_k: int = 10):
            raise ImportError("simulated: sentence-transformers not available during search")

    class FakeService:
        def ensure(self, model_name: str):
            return FakeIndex()

    service = FakeService()
    result = _semantic_rerank(entries, "some query", semantic_weight=0.35, service=service)
    assert result == entries


def test_semantic_rerank_search_import_error_via_cached_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Реальный путь: ensure загружает валидный кэш без модели, search -> _get_model -> ImportError."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    import json

    import numpy as np

    from src.semantic_index import (
        _CACHE_FORMAT_VERSION,
        _SEMANTIC_MODEL_REVISION,
        SemanticIndex,
        SemanticIndexService,
        _array_sha256,
        _cache_fingerprint,
    )

    model_name = "cointegrated/rubert-tiny2"
    kb_entries = [{"id": "1", "name": "a"}, {"id": "2", "name": "b"}]
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    texts = [SemanticIndex._entry_to_text(e) for e in kb_entries]
    meta = {
        "format_version": _CACHE_FORMAT_VERSION,
        "count": len(kb_entries),
        "model": model_name,
        "model_revision": _SEMANTIC_MODEL_REVISION,
        "fingerprint": _cache_fingerprint(texts, model_name),
        "array_sha256": _array_sha256(embeddings),
        "built_at": 0.0,
    }
    np.save(str(tmp_path / "e.npy"), embeddings)
    (tmp_path / "e.json").write_text(json.dumps(meta), encoding="utf-8")

    service = SemanticIndexService()
    service.set_entries(kb_entries)

    with patch(
        "src.semantic_index.SemanticIndex._get_model",
        side_effect=ImportError("sentence-transformers not installed"),
    ):
        result = _semantic_rerank(kb_entries, "query", semantic_weight=0.35, service=service)

    assert result == kb_entries


def test_semantic_rerank_search_runtime_error_not_suppressed() -> None:
    """RuntimeError из search — не ImportError, продолжает выходить (обработка осталась узкой)."""
    entries = [{"id": "1"}, {"id": "2"}]

    class FakeIndex:
        def is_ready(self) -> bool:
            return True

        def search(self, query: str, top_k: int = 10):
            raise RuntimeError("simulated: unexpected failure in search")

    class FakeService:
        def ensure(self, model_name: str):
            return FakeIndex()

    service = FakeService()
    with pytest.raises(RuntimeError, match="unexpected failure in search"):
        _semantic_rerank(entries, "some query", semantic_weight=0.35, service=service)


def test_semantic_rerank_search_import_error_preserves_metadata_via_public_path() -> None:
    """Через select_entries_with_meta: entries/порядок/stage/dropped_count сохраняются при ImportError из search."""
    from types import SimpleNamespace

    from src.knowledge_retrieval import (
        FallbackStage,
        RetrievalResult,
        select_entries_with_meta,
    )

    class FakeIndex:
        def is_ready(self) -> bool:
            return True

        def search(self, query: str, top_k: int = 10):
            raise ImportError("simulated: sentence-transformers not available during search")

    class FakeService:
        def ensure(self, model_name: str):
            return FakeIndex()

    kb = SimpleNamespace(
        grammar_errors=[
            {
                "wrong": "ихний",
                "correct": "их",
                "rule": "r",
                "name": "Тест 1",
                "tags": ["grammar"],
                "id": "e1",
            },
            {
                "wrong": "ложить",
                "correct": "класть",
                "rule": "r2",
                "name": "Тест 2",
                "tags": ["grammar"],
                "id": "e2",
            },
        ]
    )
    result = select_entries_with_meta(
        kb_or_entries=kb,
        text="ихний",
        tags=["grammar"],
        category="grammar",
        semantic_rerank=True,
        semantic_index_service=FakeService(),
    )
    assert isinstance(result, RetrievalResult)
    assert [e["id"] for e in result.entries] == ["e1", "e2"]
    assert result.stage == FallbackStage.STRONG
    assert result.dropped_count == 0


def test_semantic_rerank_matches_entries_by_stable_key_when_objects_differ() -> None:
    """Регрессия D2: id(entry) не совпадает между index.entries и retrieval.

    SemanticIndex.search возвращает записи из своего _loaded_kb; retrieval
    работает с другим объектом (get_knowledge_base). Раньше sem_score_map
    по id(entry) давал 0 для всех -> rerank не переставлял. Сейчас ключ
    стабильный (id-поле / контент), и порядок действительно меняется.
    """
    from unittest.mock import MagicMock

    entries = [
        {"id": "a1", "name": "МаркерA1", "rule": "правило A1", "tags": ["grammar"]},
        {"id": "a2", "name": "МаркерA2", "rule": "правило A2", "tags": ["grammar"]},
    ]

    fake_index = MagicMock()
    fake_index.is_ready.return_value = True
    fake_index.search.return_value = [
        (dict(entries[1]), 1.0),
        (dict(entries[0]), 0.0),
    ]

    fake_service = MagicMock()
    fake_service.ensure.return_value = fake_index

    result = _semantic_rerank(entries, "some query", semantic_weight=0.35, service=fake_service)
    assert [e["id"] for e in result] == ["a2", "a1"]
