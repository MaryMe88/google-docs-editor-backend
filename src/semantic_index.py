"""
semantic_index.py

Семантический индекс для поиска правил базы знаний по смыслу.
Использует sentence-transformers (rubert-tiny2) и numpy для косинусного поиска.
Embeddings кешируются в файл kb_embeddings.npy и пересчитываются,
если JSON-файлы базы знаний изменились.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, cast

import numpy as np

logger = logging.getLogger(__name__)

# Путь к кешу embeddings рядом с папкой knowledge_base
_CACHE_PATH = Path(__file__).parent.parent / "knowledge_base" / "kb_embeddings.npy"
_CACHE_META_PATH = Path(__file__).parent.parent / "knowledge_base" / "kb_embeddings_meta.json"

# Версия формата метаданных кеша.
# Увеличивается при несовместимых изменениях структуры или семантики.
_CACHE_FORMAT_VERSION = 1

# Ревизия модели закреплена конкретным commit SHA в Hugging Face
# (main на 2025-12-30, e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae).
# Это защищает от supply-chain атаки: если содержимое тега main
# изменится, мы продолжим загружать проверенные веса и код.
_SEMANTIC_MODEL_REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"

# Type aliases
SemanticEntry = dict[str, Any]
SearchResult = tuple[SemanticEntry, float]


def _array_sha256(arr: np.ndarray) -> str:
    """Возвращает sha256-хеш байтового представления массива."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _cache_fingerprint(texts: list[str], model_name: str) -> str:
    """Возвращает sha256-хеш от канонического JSON входов построения кеша."""
    payload = {
        "format_version": _CACHE_FORMAT_VERSION,
        "model": model_name,
        "model_revision": _SEMANTIC_MODEL_REVISION,
        "texts": texts,
    }
    canon = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


class SemanticIndex:
    """
    Индекс для семантического поиска записей базы знаний.

    Пример использования:
        index = SemanticIndex()
        index.build(all_entries)          # один раз при старте
        results = index.search(query, top_k=10)
    """

    def __init__(self, model_name: str = "cointegrated/rubert-tiny2") -> None:
        """Инициализирует индекс с заданной моделью (загрузка ленивая).

        Args:
            model_name: Имя sentence-transformers модели.
        """
        self.model_name = model_name
        self._model = None  # ленивая загрузка
        self.entries: list[SemanticEntry] = []
        self.embeddings: np.ndarray | None = None
        self._is_built = False
        self._search_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Публичный API
    # ------------------------------------------------------------------

    def build(
        self,
        all_entries: list[SemanticEntry],
        *,
        force_rebuild: bool = False,
    ) -> None:
        """Строит индекс из записей KB или загружает валидный кэш."""
        self.entries = list(all_entries)
        self.embeddings = None
        self._is_built = False

        if not self.entries:
            logger.warning("SemanticIndex: нет записей для индексации, индекс не строится")
            return

        if not force_rebuild and self._load_cache(len(self.entries)):
            self._validate_embeddings()
            logger.info(
                "SemanticIndex: загружен кеш embeddings (%d записей)",
                len(self.entries),
            )
            self._is_built = True
            return

        logger.info(
            "SemanticIndex: строю embeddings для %d записей (модель: %s)…",
            len(self.entries),
            self.model_name,
        )

        started_at = time.monotonic()
        texts = [self._entry_to_text(entry) for entry in self.entries]
        model = self._get_model()

        raw_embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )
        embeddings = np.asarray(raw_embeddings, dtype=np.float32)

        if embeddings.ndim == 1:
            if len(self.entries) != 1:
                raise ValueError(
                    "SemanticIndex received a 1D embedding array for multiple "
                    "knowledge-base entries."
                )
            embeddings = embeddings.reshape(1, -1)

        self.embeddings = embeddings
        self._validate_embeddings()

        elapsed = time.monotonic() - started_at
        logger.info("SemanticIndex: embeddings готовы за %.1f сек", elapsed)

        self._save_cache(len(self.entries))
        self._is_built = True

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[SearchResult]:
        """Возвращает наиболее семантически близкие записи KB."""
        if top_k <= 0 or not query or not query.strip():
            return []

        if not self._is_built or self.embeddings is None:
            logger.warning("SemanticIndex.search вызван до build() — возвращаю пустой список")
            return []

        self._validate_embeddings()

        with self._search_lock:
            model = self._get_model()
            raw_query_embedding = model.encode(
                [query.strip()],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        query_embedding = np.asarray(
            raw_query_embedding,
            dtype=np.float32,
        )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
            raise ValueError(
                "SemanticIndex query embedding must have shape " "(1, embedding_dimension)."
            )

        if query_embedding.shape[1] != self.embeddings.shape[1]:
            raise ValueError(
                "SemanticIndex query embedding dimension does not match " "indexed embeddings."
            )

        scores = (self.embeddings @ query_embedding.T).ravel()
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [(self.entries[index], float(scores[index])) for index in top_indices]

    def is_ready(self) -> bool:
        """Возвращает True, если индекс построен и готов к поиску."""
        return self._is_built and self.embeddings is not None

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------

    def _validate_embeddings(self) -> None:
        """Проверяет согласованность embeddings и индексируемых записей."""
        if not isinstance(self.embeddings, np.ndarray):
            raise ValueError("SemanticIndex embeddings must be a numpy.ndarray.")

        if self.embeddings.dtype != np.float32:
            self.embeddings = self.embeddings.astype(np.float32, copy=False)

        if self.embeddings.ndim != 2:
            raise ValueError(
                "SemanticIndex embeddings must have shape " "(entry_count, embedding_dimension)."
            )

        if self.embeddings.shape[0] != len(self.entries):
            raise ValueError(
                "SemanticIndex embeddings count does not match entries count: "
                f"{self.embeddings.shape[0]} != {len(self.entries)}."
            )

        if self.embeddings.shape[1] == 0:
            raise ValueError("SemanticIndex embedding dimension must be greater than zero.")

    def _get_model(self):
        """Ленивая загрузка модели — загружается один раз при первом обращении."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    "SemanticIndex: загружаю модель %s (revision=%s)…",
                    self.model_name,
                    _SEMANTIC_MODEL_REVISION,
                )
                self._model = SentenceTransformer(
                    self.model_name,
                    revision=_SEMANTIC_MODEL_REVISION,
                )
                logger.info("SemanticIndex: модель загружена")
            except ImportError:
                raise ImportError(
                    "Библиотека sentence-transformers не установлена. "
                    "Добавь её в requirements.txt: sentence-transformers>=3.0.0"
                )
        return self._model

    @staticmethod
    def _entry_to_text(entry: SemanticEntry) -> str:
        """
        Превращает запись базы знаний в одну строку для индексации.
        Берёт самые информативные поля.
        """
        fields = ("name", "description", "rule", "wrong", "when_to_use")
        parts = []
        for field in fields:
            value = entry.get(field)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
            elif isinstance(value, list):
                parts.extend(v for v in value if isinstance(v, str) and v.strip())
        return " ".join(parts)

    def _cache_meta_matches(self, meta: dict[str, Any], expected_count: int) -> bool:
        """Проверяет метаданные кеша: формат, fingerprint, count, модель."""
        if meta.get("format_version") != _CACHE_FORMAT_VERSION:
            logger.debug(
                "SemanticIndex: кеш с несовместимой версией формата (%s != %s)",
                meta.get("format_version"),
                _CACHE_FORMAT_VERSION,
            )
            return False

        expected_fp = _cache_fingerprint(
            [self._entry_to_text(e) for e in self.entries],
            self.model_name,
        )
        if meta.get("fingerprint") != expected_fp:
            logger.debug("SemanticIndex: кеш не соответствует входным записям")
            return False

        if meta.get("count") != expected_count:
            logger.debug(
                "SemanticIndex: кеш устарел (count %s != %s)",
                meta.get("count"),
                expected_count,
            )
            return False

        if meta.get("model") != self.model_name:
            logger.debug("SemanticIndex: кеш от другой модели, пересчитываю")
            return False

        return True

    def _validate_loaded_embeddings(self, meta: dict[str, Any], expected_count: int) -> bool:
        """Проверяет размерность и array_sha256 у self.embeddings после np.load."""
        # self.embeddings уже установлен в _load_cache до вызова.
        embeddings = self.embeddings
        if embeddings is None:
            return False
        if embeddings.ndim != 2:
            logger.warning(
                "SemanticIndex: кеш embeddings имеет неверную размерность: %d",
                embeddings.ndim,
            )
            return False
        if embeddings.shape[0] != expected_count:
            logger.warning(
                "SemanticIndex: кеш embeddings содержит %d строк, ожидалось %d",
                embeddings.shape[0],
                expected_count,
            )
            return False
        actual_array_sha = _array_sha256(embeddings)
        if meta.get("array_sha256") != actual_array_sha:
            logger.warning("SemanticIndex: array_sha256 не совпадает с метаданными")
            return False
        return True

    def _load_cache(self, expected_count: int) -> bool:
        """Загружает кеш embeddings, если он актуален. Возвращает True при успехе."""
        try:
            if not _CACHE_PATH.exists() or not _CACHE_META_PATH.exists():
                return False

            with _CACHE_META_PATH.open(encoding="utf-8") as f:
                meta = json.load(f)

            if not self._cache_meta_matches(meta, expected_count):
                return False

            # SEC: явный allow_pickle=False — защита от исполнения
            # произвольного кода при загрузке .npy из недоверенного источника.
            loaded_embeddings = np.load(
                str(_CACHE_PATH),
                allow_pickle=False,
            )

            if not isinstance(loaded_embeddings, np.ndarray):
                return False

            self.embeddings = np.asarray(
                loaded_embeddings,
                dtype=np.float32,
            )

            if not self._validate_loaded_embeddings(meta, expected_count):
                self.embeddings = None
                return False

            return True

        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            # Файл кеша повреждён, недоступен или имеет неверный формат —
            # не критично, embeddings будут пересчитаны заново.
            logger.warning("SemanticIndex: не удалось загрузить кеш: %s", exc)
            return False

    def _save_cache(self, count: int) -> None:
        """Сохраняет embeddings и метаданные на диск."""
        npy_path = _CACHE_PATH
        meta_path = _CACHE_META_PATH
        npy_tmp = npy_path.with_name(f"{npy_path.name}.tmp-{uuid.uuid4().hex}")
        meta_tmp = meta_path.with_name(f"{meta_path.name}.tmp-{uuid.uuid4().hex}")
        try:
            embeddings = cast(np.ndarray, self.embeddings)
            fingerprint = _cache_fingerprint(
                [self._entry_to_text(e) for e in self.entries],
                self.model_name,
            )
            array_sha = _array_sha256(embeddings)

            with open(npy_tmp, "wb") as f:
                np.save(f, embeddings, allow_pickle=False)

            meta = {
                "format_version": _CACHE_FORMAT_VERSION,
                "count": count,
                "model": self.model_name,
                "model_revision": _SEMANTIC_MODEL_REVISION,
                "fingerprint": fingerprint,
                "array_sha256": array_sha,
                "built_at": time.time(),
            }
            with meta_tmp.open("w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            os.replace(npy_tmp, npy_path)
            os.replace(meta_tmp, meta_path)
            logger.info("SemanticIndex: кеш сохранён (%s)", npy_path)
        except (OSError, ValueError, TypeError) as exc:
            # Не удалось записать кеш (диск, права доступа, формат) —
            # не критично, индекс остаётся в памяти.
            logger.warning("SemanticIndex: не удалось сохранить кеш: %s", exc)
        finally:
            for _tmp in (npy_tmp, meta_tmp):
                try:
                    _tmp.unlink(missing_ok=True)
                except OSError as cleanup_err:
                    logger.debug(
                        "SemanticIndex: не удалось удалить временный файл %s: %s",
                        _tmp,
                        cleanup_err,
                    )


# ------------------------------------------------------------------
# Сервис-владелец состояния (singleton) — инициализируется в main.py
# ------------------------------------------------------------------
class SemanticIndexService:
    """Владелец состояния SemanticIndex: записи, индекс, ленивое построение.

    Заменяет прежние модульные глобалы _global_index и _entries_for_index.
    Поведение и контракт совпадают: индекс строится лениво при первом
    обращении ensure(), модель загружается только в момент build().
    """

    def __init__(self) -> None:
        """Инициализирует сервис с пустым состоянием."""
        self._index: SemanticIndex | None = None
        self._entries: list[dict[str, Any]] | None = None
        self._lock = threading.Lock()

    def get(self) -> SemanticIndex | None:
        """Возвращает текущий индекс (без построения)."""
        return self._index

    def set_entries(self, entries: list[dict[str, Any]]) -> None:
        """Сохраняет записи и инвалидирует ранее построенный индекс."""
        with self._lock:
            self._index = None
            self._entries = entries
        logger.info(
            "SemanticIndex: сохранено %d записей для ленивой инициализации",
            len(entries),
        )

    def ensure(self, model_name: str) -> SemanticIndex | None:
        """Возвращает индекс, строя его лениво при первом обращении.

        Если готовый индекс построен на другой модели, он перестраивается
        под запрошенную model_name, чтобы не возвращать несовместимый индекс.
        """
        with self._lock:
            index = self._index
            if index is not None and index.is_ready() and index.model_name == model_name:
                return index

            entries = self._entries
            if not entries:
                logger.warning(
                    "SemanticIndex is not initialized: no entries were stored for indexing"
                )
                return None

            logger.info("SemanticIndex: lazy initialization on first request")
            index = SemanticIndex(model_name=model_name)
            index.build(entries)
            if not index.is_ready():
                return None
            self._index = index
            return index

    def reset(self) -> None:
        """Сбрасывает состояние сервиса (для тестов)."""
        with self._lock:
            self._index = None
            self._entries = None

    def has_entries(self) -> bool:
        """Возвращает True, если записи для ленивого построения сохранены."""
        return bool(self._entries)

    def init(
        self,
        all_entries: list[dict[str, Any]],
        model_name: str,
        *,
        force_rebuild: bool = False,
    ) -> SemanticIndex:
        """Создаёт и строит индекс немедленно (eager)."""
        with self._lock:
            index = SemanticIndex(model_name=model_name)
            index.build(all_entries, force_rebuild=force_rebuild)
            self._index = index
        logger.info(
            "SemanticIndex: глобальный индекс готов (%d записей)",
            len(all_entries),
        )
        return index


# Legacy-сервис для тестов и обратной совместимости.
# Production-код использует per-app экземпляр из app.state.semantic_index.
_default_service = SemanticIndexService()


def get_default_semantic_index_service() -> SemanticIndexService:
    """Возвращает legacy default-сервис (not for new code).

    Production использует per-app экземпляр из app.state.semantic_index.
    Эта функция и модульные обёртки сохранены для тестов и обратной
    совместимости.
    """
    return _default_service


def get_semantic_index() -> SemanticIndex | None:
    """Legacy: глобальный индекс (not for new code). См. get_default_semantic_index_service."""
    return _default_service.get()


def set_semantic_entries(entries: list[dict[str, Any]]) -> None:
    """Legacy: сохраняет записи в default-сервис (not for new code).

    Production использует app.state.semantic_index.set_entries().
    """
    _default_service.set_entries(entries)


def ensure_semantic_index(
    model_name: str = "cointegrated/rubert-tiny2",
) -> SemanticIndex | None:
    """Legacy: глобальный индекс с ленивым построением (not for new code).

    Production использует app.state.semantic_index.ensure().
    """
    return _default_service.ensure(model_name)


def reset_semantic_index() -> None:
    """Legacy: сбрасывает default-сервис (not for new code, только для тестов)."""
    _default_service.reset()


def init_semantic_index(
    all_entries: list[dict[str, Any]],
    model_name: str = "cointegrated/rubert-tiny2",
    *,
    force_rebuild: bool = False,
) -> SemanticIndex:
    """Legacy: eager построение индекса в default-сервисе (not for new code)."""
    return _default_service.init(
        all_entries,
        model_name,
        force_rebuild=force_rebuild,
    )
