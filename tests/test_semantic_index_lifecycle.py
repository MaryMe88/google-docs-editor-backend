"""Lifecycle-тесты для привязки SemanticIndexService к app.state.

Итерация 16.3.2 карты №3. Проверяют, что lifespan создаёт per-app
SemanticIndexService в app.state.semantic_index (не глобальный
default-сервис) и сохраняет ленивое построение индекса.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi import FastAPI

from src.main import lifespan
from src.prompt_builder import PromptBuilder
from src.semantic_index import SemanticIndexService, get_default_semantic_index_service


def _setup_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Минимальный env для development-старта без реальных секретов."""
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.delenv("API_SECRET_KEY", raising=False)
    monkeypatch.delenv("PYTEST_RUNNING", raising=False)


@pytest.mark.asyncio
async def test_lifespan_exposes_semantic_index_on_app_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """app.state.semantic_index — per-app сервис, не глобальный default."""
    _setup_env(monkeypatch)
    app_test = FastAPI()
    fake_entries = [{"id": "1", "name": "grammar"}]

    with patch("src.main.PromptBuilder") as mock_builder_cls:
        mock_builder = MagicMock()
        mock_builder.load_full_kb = MagicMock()
        mock_builder_cls.return_value = mock_builder
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.main._collect_semantic_entries",
                    return_value=fake_entries,
                ):
                    async with lifespan(app_test):
                        # A1: per-app сервис, не глобальный singleton.
                        service = app_test.state.semantic_index
                        assert isinstance(service, SemanticIndexService)
                        assert service is not get_default_semantic_index_service()


@pytest.mark.asyncio
async def test_lifespan_does_not_build_index_at_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Старт не строит индекс: service.get() is None и модель не загружена."""
    _setup_env(monkeypatch)
    app_test = FastAPI()
    fake_entries = [{"id": "1", "name": "grammar"}]

    with patch("src.main.PromptBuilder") as mock_builder_cls:
        mock_builder = MagicMock()
        mock_builder.load_full_kb = MagicMock()
        mock_builder_cls.return_value = mock_builder
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.main._collect_semantic_entries",
                    return_value=fake_entries,
                ):
                    with patch(
                        "src.semantic_index.SemanticIndex._get_model",
                    ) as mock_get_model:
                        async with lifespan(app_test):
                            service = app_test.state.semantic_index
                            assert service.get() is None
                            assert mock_get_model.call_count == 0


@pytest.mark.asyncio
async def test_lifespan_stores_entries_for_lazy_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Записи сохранены, но индекс не построен — ждёт первого ensure()."""
    _setup_env(monkeypatch)
    app_test = FastAPI()
    fake_entries = [{"id": "1", "name": "grammar"}]

    with patch("src.main.PromptBuilder") as mock_builder_cls:
        mock_builder = MagicMock()
        mock_builder.load_full_kb = MagicMock()
        mock_builder_cls.return_value = mock_builder
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.main._collect_semantic_entries",
                    return_value=fake_entries,
                ):
                    async with lifespan(app_test):
                        service = app_test.state.semantic_index
                        assert service.has_entries() is True
                        assert service.get() is None


@pytest.mark.asyncio
async def test_two_apps_have_separate_semantic_services(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Два активных приложения не должны делить один SemanticIndexService."""
    _setup_env(monkeypatch)
    app_a = FastAPI()
    app_b = FastAPI()
    fake_entries = [{"id": "1", "name": "grammar"}]

    with patch("src.main.PromptBuilder") as mock_builder_cls:
        mock_builder = MagicMock()
        mock_builder.load_full_kb = MagicMock()
        mock_builder_cls.return_value = mock_builder
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.main._collect_semantic_entries",
                    return_value=fake_entries,
                ):
                    async with lifespan(app_a):
                        async with lifespan(app_b):
                            service_a = app_a.state.semantic_index
                            service_b = app_b.state.semantic_index

                            assert service_a is not service_b, (
                                "два активных приложения делят один сервис — " "изоляция нарушена"
                            )


class _FakeEncoder:
    """Детерминированный encoder для SemanticIndex без реальной модели."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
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
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [float(b) / 255.0 for b in digest[: self._dim]]
            out.append(vec)
        arr = np.asarray(out, dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.where(norms == 0, 1.0, norms)
        return arr


@pytest.mark.asyncio
async def test_two_apps_isolate_entries_and_indexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A/B/A: индекс/поиск A не меняются после построения, смены и сброса B."""
    _setup_env(monkeypatch)
    app_a = FastAPI()
    app_b = FastAPI()

    entries_x = [
        {"id": "a1", "name": "A1"},
        {"id": "a2", "name": "A2"},
    ]
    entries_y = [
        {"id": "b1", "name": "B1"},
        {"id": "b2", "name": "B2"},
    ]
    entries_y2 = [
        {"id": "b3", "name": "B3"},
        {"id": "b4", "name": "B4"},
    ]

    def collect_side_effect(app: FastAPI) -> list[dict]:
        if app is app_a:
            return [dict(e) for e in entries_x]
        if app is app_b:
            return [dict(e) for e in entries_y]
        raise AssertionError(f"unexpected app: {app!r}")

    encoder = _FakeEncoder()

    with patch("src.main.PromptBuilder") as mock_builder_cls:
        mock_builder = MagicMock()
        mock_builder.load_full_kb = MagicMock()
        mock_builder_cls.return_value = mock_builder
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.main._collect_semantic_entries",
                    side_effect=collect_side_effect,
                ):
                    with patch(
                        "src.semantic_index.SemanticIndex._get_model",
                        return_value=encoder,
                    ):
                        async with lifespan(app_a):
                            async with lifespan(app_b):
                                service_a = app_a.state.semantic_index
                                service_b = app_b.state.semantic_index
                                assert service_a.get() is None
                                assert service_b.get() is None

                                index_a = service_a.ensure("cointegrated/rubert-tiny2")
                                assert index_a is not None
                                assert index_a.is_ready()
                                assert index_a.entries == entries_x
                                res_a = index_a.search("query", top_k=2)
                                assert len(res_a) == 2
                                assert all(e["id"] in {"a1", "a2"} for e, _ in res_a)
                                index_b = service_b.ensure("cointegrated/rubert-tiny2")
                                assert index_b is not None
                                assert index_b is not index_a
                                assert index_b.entries == entries_y
                                encode_count_after_b = len(encoder.encode_calls)

                                again_a = service_a.ensure("cointegrated/rubert-tiny2")
                                assert again_a is index_a
                                assert index_a.entries == entries_x
                                assert len(encoder.encode_calls) == encode_count_after_b
                                assert (
                                    sum(1 for c in encoder.encode_calls if c == ["A1", "A2"]) == 1
                                )

                                service_b.set_entries(entries_y2)
                                index_b2 = service_b.ensure("cointegrated/rubert-tiny2")
                                assert index_b2 is not None
                                assert index_b2 is not index_b
                                assert index_b2.entries == entries_y2
                                assert service_a.ensure("cointegrated/rubert-tiny2") is index_a

                                service_b.reset()
                                assert service_b.get() is None
                                assert service_a.ensure("cointegrated/rubert-tiny2") is index_a
                                assert index_a.entries == entries_x


@pytest.mark.asyncio
async def test_lifespan_restart_does_not_inherit_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Новый lifespan того же app не наследует старый сервис/индекс."""
    _setup_env(monkeypatch)
    app_test = FastAPI()

    entries_x = [
        {"id": "x1", "name": "X1"},
        {"id": "x2", "name": "X2"},
    ]
    entries_z = [
        {"id": "z1", "name": "Z1"},
        {"id": "z2", "name": "Z2"},
    ]

    counter = {"n": 0}

    def collect_side_effect(app: FastAPI) -> list[dict]:
        counter["n"] += 1
        source = entries_x if counter["n"] == 1 else entries_z
        return [dict(e) for e in source]

    encoder = _FakeEncoder()

    with patch("src.main.PromptBuilder") as mock_builder_cls:
        mock_builder = MagicMock()
        mock_builder.load_full_kb = MagicMock()
        mock_builder_cls.return_value = mock_builder
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.main._collect_semantic_entries",
                    side_effect=collect_side_effect,
                ):
                    with patch(
                        "src.semantic_index.SemanticIndex._get_model",
                        return_value=encoder,
                    ):
                        async with lifespan(app_test):
                            service_1 = app_test.state.semantic_index
                            assert service_1.get() is None
                            index_1 = service_1.ensure("cointegrated/rubert-tiny2")
                            assert index_1 is not None
                            assert index_1.entries == entries_x

                        async with lifespan(app_test):
                            service_2 = app_test.state.semantic_index
                            assert service_2 is not service_1
                            assert service_2.get() is None
                            index_2 = service_2.ensure("cointegrated/rubert-tiny2")
                            assert index_2 is not None
                            assert index_2 is not index_1
                            assert index_2.entries == entries_z


def _write_synthetic_kb(kb_dir: Path, entries: list[dict[str, Any]]) -> None:
    """Создаёт минимальную синтетическую KB с manifest и grammar_errors."""
    kb_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "files": [
            {
                "file": "grammar_errors.json",
                "stage": "grammar_safety",
                "load_mode": "always",
                "tags": [],
                "intents": [],
                "budget_weight": "medium",
                "status": "active",
                "priority": 1,
                "block_name": "grammar_errors",
                "block_type": "list",
            }
        ]
    }
    (kb_dir / "kb_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    (kb_dir / "grammar_errors.json").write_text(
        json.dumps(entries, ensure_ascii=False), encoding="utf-8"
    )


@pytest.mark.asyncio
async def test_real_loader_restart_switches_knowledge_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P1 видит v1, новый lifespan P2 — v2; старый индекс P1 не меняется."""
    _setup_env(monkeypatch)
    kb_v1 = tmp_path / "kb_v1"
    kb_v2 = tmp_path / "kb_v2"
    entries_v1 = [
        {"id": "a1", "name": "МаркерA1", "rule": "правило A1", "tags": ["grammar"]},
        {"id": "a2", "name": "МаркерA2", "rule": "правило A2", "tags": ["grammar"]},
    ]
    entries_v2 = [
        {"id": "a1", "name": "МаркерA1 новый", "rule": "правило A1 новое", "tags": ["grammar"]},
        {"id": "a2", "name": "МаркерA2 новый", "rule": "правило A2 новое", "tags": ["grammar"]},
    ]
    _write_synthetic_kb(kb_v1, entries_v1)
    _write_synthetic_kb(kb_v2, entries_v2)

    holder = {"kb": kb_v1}
    encoder = _FakeEncoder()

    def fake_builder_factory(*args: Any, **kwargs: Any) -> PromptBuilder:
        return PromptBuilder(config_path=Path("config"), kb_path=holder["kb"])

    app1 = FastAPI()
    app2 = FastAPI()

    with patch("src.main.PromptBuilder", side_effect=fake_builder_factory):
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.semantic_index.SemanticIndex._get_model",
                    return_value=encoder,
                ):
                    async with lifespan(app1):
                        service1 = app1.state.semantic_index
                        index1 = service1.ensure("cointegrated/rubert-tiny2")
                        assert index1 is not None
                        assert [e["id"] for e in index1.entries] == ["a1", "a2"]
                        assert app1.state.prompt_builder._loaded_kb.grammar_errors == entries_v1

                    holder["kb"] = kb_v2

                    async with lifespan(app2):
                        service2 = app2.state.semantic_index
                        index2 = service2.ensure("cointegrated/rubert-tiny2")
                        assert index2 is not None
                        assert index2 is not index1
                        assert [e["id"] for e in index2.entries] == ["a1", "a2"]
                        assert index2.entries[0]["name"] == "МаркерA1 новый"
                        assert app2.state.prompt_builder._loaded_kb.grammar_errors == entries_v2
                        assert service1.ensure("cointegrated/rubert-tiny2") is index1
                        assert index1.entries[0]["name"] == "МаркерA1"
                        assert any(
                            "МаркерA1 новый" in text
                            for call in encoder.encode_calls
                            for text in call
                        )


@pytest.mark.asyncio
async def test_real_loader_same_count_reordered_entries_changes_index_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Перестановка записей при том же count меняет fingerprint и порядок индекса."""
    _setup_env(monkeypatch)
    kb_v1 = tmp_path / "kb_v1"
    kb_v2 = tmp_path / "kb_v2"
    entries_v1 = [
        {"id": "a1", "name": "МаркерA1", "rule": "правило A1", "tags": ["grammar"]},
        {"id": "a2", "name": "МаркерA2", "rule": "правило A2", "tags": ["grammar"]},
    ]
    entries_v2 = [entries_v1[1], entries_v1[0]]
    _write_synthetic_kb(kb_v1, entries_v1)
    _write_synthetic_kb(kb_v2, entries_v2)

    holder = {"kb": kb_v1}
    encoder = _FakeEncoder()

    def fake_builder_factory(*args: Any, **kwargs: Any) -> PromptBuilder:
        return PromptBuilder(config_path=Path("config"), kb_path=holder["kb"])

    app1 = FastAPI()
    app2 = FastAPI()

    with patch("src.main.PromptBuilder", side_effect=fake_builder_factory):
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.semantic_index.SemanticIndex._get_model",
                    return_value=encoder,
                ):
                    async with lifespan(app1):
                        service1 = app1.state.semantic_index
                        index1 = service1.ensure("cointegrated/rubert-tiny2")
                        assert index1 is not None
                        assert [e["id"] for e in index1.entries] == ["a1", "a2"]

                    holder["kb"] = kb_v2

                    async with lifespan(app2):
                        service2 = app2.state.semantic_index
                        index2 = service2.ensure("cointegrated/rubert-tiny2")
                        assert index2 is not None
                        assert index2 is not index1
                        assert [e["id"] for e in index2.entries] == ["a2", "a1"]


@pytest.mark.asyncio
async def test_real_loader_ordinary_slice_matches_semantic_entries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Обычный срез KB и семантические entries нового lifespan — одна версия."""
    _setup_env(monkeypatch)
    kb = tmp_path / "kb"
    entries = [
        {"id": "a1", "name": "МаркерA1", "rule": "правило A1", "tags": ["grammar"]},
        {"id": "a2", "name": "МаркерA2", "rule": "правило A2", "tags": ["grammar"]},
    ]
    _write_synthetic_kb(kb, entries)
    holder = {"kb": kb}

    def fake_builder_factory(*args: Any, **kwargs: Any) -> PromptBuilder:
        return PromptBuilder(config_path=Path("config"), kb_path=holder["kb"])

    app = FastAPI()
    with patch("src.main.PromptBuilder", side_effect=fake_builder_factory):
        with patch("src.main.run_startup_checks"):
            with patch("src.main.load_scoring_weights"):
                with patch(
                    "src.semantic_index.SemanticIndex._get_model",
                    return_value=_FakeEncoder(),
                ):
                    async with lifespan(app):
                        from src.main import _collect_semantic_entries

                        pb = app.state.prompt_builder
                        kb_slice = pb.get_knowledge_base({"grammar"}, None)
                        semantic_entries = _collect_semantic_entries(app)
                        assert [e["id"] for e in kb_slice.grammar_errors] == ["a1", "a2"]
                        assert [e["id"] for e in semantic_entries] == ["a1", "a2"]
