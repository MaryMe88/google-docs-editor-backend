"""
Тесты для семантического индекса (semantic_index.py) и его интеграции с PromptBuilder.

Проверяют:
- Загрузку KB через PromptBuilder.load_full_kb().
- Использование _loaded_kb в _collect_semantic_entries.
- Вызов init_semantic_index с правильными записями.
- Поведение при пустой KB.
- Сброс индекса при reload_configs.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.prompt_builder import PromptBuilder
from src.semantic_index import SemanticIndex, SemanticIndexService

# ============================================================================
# Фикстуры
# ============================================================================


@pytest.fixture
def mock_semantic_index() -> MagicMock:
    """Создаёт мок для SemanticIndex."""
    mock = MagicMock(spec=SemanticIndex)
    mock.build = MagicMock()
    mock.search = MagicMock(return_value=[])
    mock.is_ready = MagicMock(return_value=True)
    return mock


# ============================================================================
# Тесты для PromptBuilder.load_full_kb()
# ============================================================================


def test_load_full_kb_loads_kb(builder: PromptBuilder) -> None:
    """Проверяет, что load_full_kb загружает KB и сохраняет в _loaded_kb."""
    assert builder._loaded_kb is None
    kb = builder.load_full_kb()
    assert kb is not None
    # Проверяем, что _loaded_kb установлен
    assert builder._loaded_kb is kb
    # Проверяем, что KB содержит ожидаемые блоки (хотя бы grammar_errors)
    assert hasattr(kb, "grammar_errors"), "KB должна содержать атрибут grammar_errors"
    # Повторный вызов возвращает тот же объект
    assert builder.load_full_kb() is kb


def test_reload_configs_clears_loaded_kb(builder: PromptBuilder) -> None:
    """Проверяет, что reload_configs сбрасывает _loaded_kb."""
    builder.load_full_kb()
    assert builder._loaded_kb is not None
    builder.reload_configs()
    assert builder._loaded_kb is None


# ============================================================================
# Тесты для _collect_semantic_entries (перенесены из test_main, чтобы не дублировать)
# ============================================================================


def test_collect_semantic_entries_uses_loaded_kb() -> None:
    """Проверяет, что _collect_semantic_entries использует _loaded_kb, а не устаревший 'kb'."""
    from src.main import _collect_semantic_entries

    mock_pb = MagicMock()
    mock_kb = MagicMock()
    mock_kb.grammar_errors = [{"wrong": "test", "id": "1"}]
    mock_kb.stylistic_issues = []
    mock_kb.logic_issues = []
    mock_pb._loaded_kb = mock_kb

    app = MagicMock()
    app.state = MagicMock()
    app.state.prompt_builder = mock_pb

    entries = _collect_semantic_entries(app)
    assert len(entries) == 1
    assert entries[0]["wrong"] == "test"


def test_collect_semantic_entries_returns_empty_if_no_loaded_kb() -> None:
    """Если _loaded_kb отсутствует, возвращается пустой список и логируется предупреждение."""
    from src.main import _collect_semantic_entries

    mock_pb = MagicMock(spec=PromptBuilder)
    mock_pb._loaded_kb = None

    app = MagicMock()
    app.state = MagicMock()
    app.state.prompt_builder = mock_pb

    with patch("src.main.logger.warning") as mock_warning:
        entries = _collect_semantic_entries(app)
        assert entries == []
        mock_warning.assert_called_once_with("SemanticIndex: KB не загружена в PromptBuilder")


# ============================================================================
# Тесты для самого SemanticIndex (лёгкие, без реальной модели)
# ============================================================================


def test_semantic_index_build_caches_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Проверяет, что SemanticIndex строит и кеширует эмбеддинги (без реальной модели)."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "embeddings.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "embeddings_meta.json")

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
        mock_get_model.return_value = mock_model

        index = SemanticIndex()
        entries = [
            {"name": "test1", "description": "desc1"},
            {"name": "test2", "description": "desc2"},
        ]
        index.build(entries)

        mock_model.encode.assert_called_once()
        assert index.embeddings is not None
        assert isinstance(index.embeddings, np.ndarray)
        assert index.embeddings.shape == (2, 2)
        assert index.embeddings.dtype == np.float32


def test_semantic_index_search_returns_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Поиск возвращает запись с наибольшим similarity score."""
    monkeypatch.setattr(
        "src.semantic_index._CACHE_PATH",
        tmp_path / "embeddings.npy",
    )
    monkeypatch.setattr(
        "src.semantic_index._CACHE_META_PATH",
        tmp_path / "embeddings_meta.json",
    )

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()

        record_embeddings = np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        query_embedding = np.asarray(
            [
                [1.0, 0.0],
            ],
            dtype=np.float32,
        )

        mock_model.encode = MagicMock(
            side_effect=[
                record_embeddings,
                query_embedding,
            ]
        )
        mock_get_model.return_value = mock_model

        index = SemanticIndex()
        entries = [
            {"id": "1", "name": "one"},
            {"id": "2", "name": "two"},
        ]

        index.build(entries, force_rebuild=True)
        results = index.search("test query", top_k=1)

    assert len(results) == 1
    entry, score = results[0]

    assert entry["id"] == "1"
    assert score == pytest.approx(1.0)


def test_semantic_index_is_ready() -> None:
    """Проверяет is_ready."""
    index = SemanticIndex()
    assert index.is_ready() is False
    index._is_built = True
    index.embeddings = np.array([[1.0]])
    assert index.is_ready() is True


# ============================================================================
# Тесты для глобального индекса (get_semantic_index, init_semantic_index)
# ============================================================================


def test_get_semantic_index_returns_none_if_not_initialized() -> None:
    """Проверяет, что get_semantic_index возвращает None, если индекс не инициализирован."""
    from src.semantic_index import get_semantic_index, reset_semantic_index

    reset_semantic_index()
    assert get_semantic_index() is None


def test_init_semantic_index_sets_global_index() -> None:
    """Проверяет, что init_semantic_index создаёт и сохраняет глобальный индекс."""
    from src.semantic_index import get_semantic_index, init_semantic_index

    with patch("src.semantic_index.SemanticIndex.build") as mock_build:
        with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
            mock_get_model.return_value = MagicMock()

            entries = [{"id": "1"}]
            index = init_semantic_index(entries, force_rebuild=True)
            assert index is not None
            assert get_semantic_index() is index
            mock_build.assert_called_once_with(entries, force_rebuild=True)


# ============================================================================
# Тесты для set_semantic_entries (новая функция)
# ============================================================================


def test_set_semantic_entries_stores_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """set_semantic_entries stores entries for lazy initialization."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    from src.semantic_index import (
        ensure_semantic_index,
        reset_semantic_index,
        set_semantic_entries,
    )

    reset_semantic_index()
    test_entries = [{"id": "test", "name": "test"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        set_semantic_entries(test_entries)
        index = ensure_semantic_index()

    assert index is not None
    assert index.entries == test_entries


def test_ensure_semantic_index_returns_none_without_entries() -> None:
    """ensure_semantic_index returns None if no entries were stored."""
    from src.semantic_index import ensure_semantic_index, reset_semantic_index

    reset_semantic_index()
    assert ensure_semantic_index() is None


def test_ensure_semantic_index_returns_same_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated calls to ensure_semantic_index return the same cached index."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    from src.semantic_index import (
        ensure_semantic_index,
        reset_semantic_index,
        set_semantic_entries,
    )

    reset_semantic_index()
    set_semantic_entries([{"id": "1", "name": "a"}])

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        index1 = ensure_semantic_index()
        index2 = ensure_semantic_index()

    assert index1 is not None
    assert index1 is index2
    assert mock_model.encode.call_count == 1


# ============================================================================
# K1: файловый кэш должен отвергать чужие embeddings при совпадении count+model
# ============================================================================


def test_cache_rejected_when_entries_differ_but_count_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Кэш от набора X не должен приниматься для Y, если count и model совпадают."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    entries_x = [{"name": "a", "description": "text X"}]
    entries_y = [{"name": "b", "description": "text Y"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        idx_x = SemanticIndex()
        idx_x.build(entries_x)
        encode_calls_after_x = mock_model.encode.call_count

        idx_y = SemanticIndex()
        idx_y.build(entries_y)
        encode_calls_after_y = mock_model.encode.call_count

    assert encode_calls_after_x == 1, "X должен вызвать encode ровно один раз"
    assert encode_calls_after_y == 2, (
        "Y должен пересчитать embeddings, а не принять кэш X; "
        f"encode.call_count={encode_calls_after_y} (cache hit = баг K1)"
    )


# ============================================================================
# K1: перестановка записей
# ============================================================================


def test_cache_rejected_when_entry_order_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Перестановка записей той же длины должна приводить к пересчёту."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    entries_ab = [
        {"name": "a", "description": "text A"},
        {"name": "b", "description": "text B"},
    ]
    entries_ba = [
        {"name": "b", "description": "text B"},
        {"name": "a", "description": "text A"},
    ]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
        mock_get_model.return_value = mock_model

        idx_ab = SemanticIndex()
        idx_ab.build(entries_ab)
        calls_after_ab = mock_model.encode.call_count

        idx_ba = SemanticIndex()
        idx_ba.build(entries_ba)
        calls_after_ba = mock_model.encode.call_count

    assert calls_after_ab == 1, "первый build должен вызвать encode ровно один раз"
    assert calls_after_ba == 2, (
        "перестановка записей должна приводить к пересчёту; " f"encode.call_count={calls_after_ba}"
    )


# ============================================================================
# K1: полный cache hit при совпадении записей и модели
# ============================================================================


def test_cache_hit_when_entries_and_model_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Повторный build с теми же входами использует кэш, encode не вызывается."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    entries = [{"name": "a", "description": "text A"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        idx1 = SemanticIndex()
        idx1.build(entries)
        calls_after_first = mock_model.encode.call_count

        idx2 = SemanticIndex()
        idx2.build(entries)
        calls_after_second = mock_model.encode.call_count

    assert calls_after_first == 1
    assert calls_after_second == 1, (
        "повторный build с теми же входами должен использовать кэш; "
        f"encode.call_count={calls_after_second}"
    )
    assert idx2.embeddings is not None
    assert idx2.embeddings.shape == (1, 2)


# ============================================================================
# K1: смена имени модели
# ============================================================================


def test_cache_rejected_when_model_name_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Другое имя модели должно приводить к пересчёту, а не к кэш-хиту."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    entries = [{"name": "a", "description": "text A"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        idx_a = SemanticIndex(model_name="model-a")
        idx_a.build(entries)
        calls_after_a = mock_model.encode.call_count

        idx_b = SemanticIndex(model_name="model-b")
        idx_b.build(entries)
        calls_after_b = mock_model.encode.call_count

    assert calls_after_a == 1
    assert calls_after_b == 2, (
        "другое имя модели должно приводить к пересчёту; " f"encode.call_count={calls_after_b}"
    )


# ============================================================================
# K1: смена revision модели
# ============================================================================


def test_cache_rejected_when_model_revision_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Другая revision модели должна приводить к пересчёту."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    entries = [{"name": "a", "description": "text A"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        monkeypatch.setattr("src.semantic_index._SEMANTIC_MODEL_REVISION", "rev-1")
        idx1 = SemanticIndex()
        idx1.build(entries)
        calls_after_first = mock_model.encode.call_count

        monkeypatch.setattr("src.semantic_index._SEMANTIC_MODEL_REVISION", "rev-2")
        idx2 = SemanticIndex()
        idx2.build(entries)
        calls_after_second = mock_model.encode.call_count

    assert calls_after_first == 1
    assert calls_after_second == 2, (
        "другая revision модели должна приводить к пересчёту; "
        f"encode.call_count={calls_after_second}"
    )


# ============================================================================
# K1: старая meta без новых полей
# ============================================================================


def test_cache_rejected_when_meta_is_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Старая meta без format_version/fingerprint/array_sha256 должна отвергаться."""
    npy_path = tmp_path / "e.npy"
    meta_path = tmp_path / "e.json"
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", npy_path)
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", meta_path)

    entries = [{"name": "a", "description": "text A"}]

    import json

    import numpy as np

    np.save(str(npy_path), np.asarray([[9.9, 9.9]], dtype=np.float32), allow_pickle=False)
    meta_path.write_text(
        json.dumps(
            {
                "count": 1,
                "model": "cointegrated/rubert-tiny2",
                "built_at": 0.0,
            }
        ),
        encoding="utf-8",
    )

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        idx = SemanticIndex()
        idx.build(entries)
        calls = mock_model.encode.call_count

    assert calls == 1, (
        "старая meta без новых полей должна приводить к пересчёту; " f"encode.call_count={calls}"
    )


# ============================================================================
# K1: array_sha256 не совпадает с meta
# ============================================================================


def test_cache_rejected_when_array_sha256_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Если .npy изменён при сохранённой meta, кэш должен быть отвергнут."""
    npy_path = tmp_path / "e.npy"
    meta_path = tmp_path / "e.json"
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", npy_path)
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", meta_path)

    entries = [{"name": "a", "description": "text A"}]

    import numpy as np

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        idx1 = SemanticIndex()
        idx1.build(entries)
        calls_after_first = mock_model.encode.call_count

        # Порти́м .npy, не трогая meta
        arr = np.load(str(npy_path), allow_pickle=False)
        np.save(str(npy_path), arr + 0.5, allow_pickle=False)

        idx2 = SemanticIndex()
        idx2.build(entries)
        calls_after_second = mock_model.encode.call_count

    assert calls_after_first == 1
    assert calls_after_second == 2, (
        "array_sha256 mismatch должен приводить к пересчёту; "
        f"encode.call_count={calls_after_second}"
    )


# ============================================================================
# K1: force_rebuild игнорирует валидный кэш
# ============================================================================


def test_cache_force_rebuild_ignores_valid_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """force_rebuild=True должен пересчитать embeddings даже при валидном кэше."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    entries = [{"name": "a", "description": "text A"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        idx1 = SemanticIndex()
        idx1.build(entries)
        calls_after_first = mock_model.encode.call_count

        idx2 = SemanticIndex()
        idx2.build(entries, force_rebuild=True)
        calls_after_second = mock_model.encode.call_count

    assert calls_after_first == 1
    assert calls_after_second == 2, (
        "force_rebuild=True должен вызвать encode повторно; "
        f"encode.call_count={calls_after_second}"
    )


# ============================================================================
# K1: ошибка записи кэша не ломает готовый индекс
# ============================================================================


def test_cache_save_failure_keeps_index_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Если запись кэша падает, build() завершается и индекс остаётся готовым."""
    npy_path = tmp_path / "e.npy"
    meta_path = tmp_path / "e.json"
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", npy_path)
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", meta_path)

    entries = [{"name": "a", "description": "text A"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        with patch("src.semantic_index.os.replace", side_effect=OSError("disk full (test)")):
            idx = SemanticIndex()
            idx.build(entries)

    assert idx.is_ready() is True, "индекс должен остаться готовым в памяти"
    assert idx.embeddings is not None
    assert idx.embeddings.shape == (1, 2)

    leftover_tmp = list(tmp_path.glob("*.tmp-*"))
    assert leftover_tmp == [], f"временные файлы не удалены: {leftover_tmp}"


# ============================================================================
# K1: повреждённый .npy отвергается
# ============================================================================


def test_cache_rejected_when_npy_is_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Мусор в .npy при валидной meta должен приводить к пересчёту."""
    npy_path = tmp_path / "e.npy"
    meta_path = tmp_path / "e.json"
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", npy_path)
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", meta_path)

    entries = [{"name": "a", "description": "text A"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        idx1 = SemanticIndex()
        idx1.build(entries)
        calls_after_first = mock_model.encode.call_count

        # Портим .npy: пишем мусорные байты. Meta остаётся валидной.
        npy_path.write_bytes(b"not-a-valid-npy-file" * 4)

        idx2 = SemanticIndex()
        idx2.build(entries)
        calls_after_second = mock_model.encode.call_count

    assert calls_after_first == 1
    assert calls_after_second == 2, (
        "повреждённый .npy должен приводить к пересчёту; " f"encode.call_count={calls_after_second}"
    )


# ============================================================================
# A1: set_entries() инвалидирует готовый индекс
# ============================================================================


def test_set_entries_invalidates_built_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """После set_entries([]) ранее готовый индекс не должен быть доступен."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    entries = [{"name": "a", "description": "text A"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        service = SemanticIndexService()
        service.set_entries(entries)
        idx1 = service.ensure("cointegrated/rubert-tiny2")
        assert idx1 is not None, "ensure должен построить индекс при наличии записей"
        assert service.get() is idx1

        service.set_entries([])

        assert service.get() is None, (
            "старый индекс должен быть сброшен при set_entries(); "
            "сейчас service.get() возвращает прежний объект"
        )
        idx2 = service.ensure("cointegrated/rubert-tiny2")
        assert idx2 is None, "ensure без записей должен вернуть None"


# ============================================================================
# A1: ensure(model_name) перестраивает индекс при смене модели
# ============================================================================


def test_ensure_rebuilds_when_model_name_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ensure() должен вернуть индекс с той моделью, которую запросили."""
    monkeypatch.setattr("src.semantic_index._CACHE_PATH", tmp_path / "e.npy")
    monkeypatch.setattr("src.semantic_index._CACHE_META_PATH", tmp_path / "e.json")

    entries = [{"name": "a", "description": "text A"}]

    with patch("src.semantic_index.SemanticIndex._get_model") as mock_get_model:
        mock_model = MagicMock()
        mock_model.encode = MagicMock(return_value=[[0.1, 0.2]])
        mock_get_model.return_value = mock_model

        service = SemanticIndexService()
        service.set_entries(entries)

        idx_a = service.ensure("test-model-a")
        assert idx_a is not None, "ensure должен построить индекс при наличии записей"
        assert idx_a.model_name == "test-model-a"

        idx_b = service.ensure("test-model-b")
        assert idx_b is not None
        assert idx_b is not idx_a, "при смене модели должен быть новый индекс"
        assert idx_b.model_name == "test-model-b", (
            "ensure() должен перестроить индекс под запрошенную модель; "
            f"сейчас model_name={idx_b.model_name}"
        )


def test_search_loads_model_once_concurrently(monkeypatch) -> None:
    """Два одновременных поиска по индексу с кэшем embeddings создают модель один раз."""
    import threading
    import time

    import sentence_transformers

    calls: list[int] = []
    calls_lock = threading.Lock()
    first_started = threading.Event()
    release = threading.Event()

    class CountingSentenceTransformer:
        def __init__(self, *args, **kwargs) -> None:
            with calls_lock:
                calls.append(1)
            first_started.set()
            release.wait(timeout=5.0)

        def encode(self, texts, **kwargs):
            if isinstance(texts, str):
                texts = [texts]
            return np.zeros((len(texts), 384), dtype=np.float32)

    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        CountingSentenceTransformer,
    )

    index = SemanticIndex()
    index.entries = ["entry_a", "entry_b"]
    index.embeddings = np.zeros((2, 384), dtype=np.float32)
    index._is_built = True
    assert index._model is None

    barrier = threading.Barrier(2)
    results: list[list[tuple[object, float]]] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            results.append(index.search("query", top_k=2))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()

    try:
        assert first_started.wait(timeout=5.0), "Конструктор модели не был вызван"
        time.sleep(0.2)
    finally:
        release.set()

    for thread in threads:
        thread.join(timeout=5.0)
        assert not thread.is_alive(), "Поток поиска не завершился"

    assert not errors, f"Ошибки в потоках: {errors!r}"
    assert len(calls) == 1, f"Модель создана {len(calls)} раз(а), ожидался 1"
    assert len(results) == 2
    assert results[0] == results[1]
    assert len(results[0]) == 2
