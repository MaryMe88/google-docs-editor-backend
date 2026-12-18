"""
knowledge_retrieval.py

Логика нормализации текста, скоринга и ранжирования записей базы знаний.
Отдельный модуль, чтобы разгрузить prompt_builder.py.
Поддерживает hybrid search: keyword-результаты дополняются
семантическим re-rankingом через SemanticIndex.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    overload,
)

from src.scoring_weights import get_scoring_weight
from src.tag_registry import normalize_tag

if TYPE_CHECKING:
    from src.semantic_index import SemanticIndexService

logger = logging.getLogger(__name__)


class FallbackStage(str, Enum):
    """Стадия fallback, на которой сформирован результат retrieval (для метаданных)."""

    STRONG = "strong"
    TEXT_ONLY = "text_only"
    TAG_ONLY = "tag_only"
    NEUTRAL = "neutral"
    EMPTY = "empty"


class RetrievalResult(NamedTuple):
    """
    Result of the retrieval selection with fallback stage info.

    Behaves like a plain 3-tuple (entries, stage, dropped_count),
    but exposes named fields for clarity and static typing.
    """

    entries: list[dict[str, Any]]
    stage: FallbackStage
    dropped_count: int


@dataclass(frozen=True)
class FallbackPolicy:
    """Правила fallback при скоринге: пороги, разрешённые стадии, neutral-теги."""

    min_strong_score: int = 1
    allow_text_only: bool = True
    allow_tag_only: bool = True
    allow_neutral_fallback: bool = False
    neutral_tags: tuple[str, ...] = ("neutral", "editing", "clarity")
    primary_only_for_tag_fallback: bool = True
    min_info_score_for_neutral: int = 1


RULE_FALLBACK_POLICY = FallbackPolicy(
    min_strong_score=1,
    allow_text_only=True,
    allow_tag_only=True,
    allow_neutral_fallback=False,
    primary_only_for_tag_fallback=True,
    min_info_score_for_neutral=2,
)

STRUCTURAL_FALLBACK_POLICY = FallbackPolicy(
    min_strong_score=1,
    allow_text_only=True,
    allow_tag_only=True,
    allow_neutral_fallback=True,
    neutral_tags=("neutral", "editing", "clarity"),
    primary_only_for_tag_fallback=True,
    min_info_score_for_neutral=2,
)


@dataclass(frozen=True)
class SelectionParams:
    """Параметры отбора записей из базы знаний.

    При передаче ``params`` в ``select_entries`` /
    ``select_entries_with_meta`` поля ``candidate_limit``, ``min_score``,
    ``char_budget``, ``semantic_rerank`` берутся из объекта; одноимённые
    внешние аргументы игнорируются. Отдельный ``limit`` остаётся внешним
    (число записей в результате). Поле ``return_meta`` не определяет
    форму ответа: её задаёт публичный вызов (``select_entries`` с
    ``return_meta=...`` или ``select_entries_with_meta``); внутри
    ``params`` заменяется через ``dataclasses.replace``.

    При ``params=None`` параметры собираются по ``category``.
    """

    require_text_match: bool = False
    scorer: Any = None
    candidate_limit: int | None = None
    debug_context: str = ""
    expanded_tags: set[str] | None = None
    min_score: int | None = None
    char_budget: int | None = None
    fallback_policy: FallbackPolicy | None = None
    return_meta: bool = False
    semantic_rerank: bool = False


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def normalize_text_for_match(text: str) -> str:
    """Нормализует текст для keyword-сравнения: ё→е, пунктуация→пробел, схлопывание пробелов, нижний регистр."""
    text = text.replace("ё", "е").replace("Ё", "Е")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def _contains_pattern(normalized_text: str, pattern: str) -> bool:
    if not pattern:
        return False
    norm_pattern = normalize_text_for_match(pattern)
    if not norm_pattern or len(norm_pattern) < 2:
        return False
    if " " not in norm_pattern:
        return re.search(rf"\b{re.escape(norm_pattern)}\b", normalized_text) is not None
    return norm_pattern in normalized_text


def _get_entry_match_patterns(entry: dict[str, Any]) -> list[str]:
    patterns: list[str] = []
    seen: set[str] = set()
    for field in ("wrong", "name", "rule", "description"):
        value = entry.get(field)
        if isinstance(value, str):
            stripped = value.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                patterns.append(stripped)
    return patterns


def _entry_info_score(entry: dict[str, Any]) -> int:
    score = 0
    for field in ("name", "description", "rule", "wrong", "when_to_use"):
        value = entry.get(field)
        if (isinstance(value, str) and value.strip()) or (isinstance(value, list) and value):
            score += 1
    for container_key in ("steps", "sections"):
        container = entry.get(container_key)
        if isinstance(container, list) and container:
            score += 1
    return score


def _sum_string_field_lengths(mapping: dict[str, Any], fields: tuple[str, ...]) -> int:
    """Суммирует len(value) по строковым значениям перечисленных полей."""
    total = 0
    for field in fields:
        value = mapping.get(field)
        if isinstance(value, str):
            total += len(value)
    return total


def _sum_container_field_lengths(entry: dict[str, Any]) -> int:
    """Суммирует len(name/description) по элементам steps/sections."""
    total = 0
    for container_key in ("steps", "sections"):
        container = entry.get(container_key)
        if not isinstance(container, list):
            continue
        for step in container:
            if isinstance(step, dict):
                total += _sum_string_field_lengths(step, ("name", "description"))
    return total


def _estimate_entry_chars(entry: dict[str, Any]) -> int:
    return _sum_string_field_lengths(
        entry,
        (
            "wrong",
            "correct",
            "rule",
            "description",
            "name",
            "example_wrong",
            "example_correct",
            "example_explanation",
        ),
    ) + _sum_container_field_lengths(entry)


def score_rule_entry(
    entry: dict[str, Any],
    normalized_text: str,
    wanted_tags: set[str],
    idx: int,
    expanded_tags: set[str] | None = None,
) -> tuple[int, int]:
    """Считает скор записи по правилам: совпадения wrong/name/rule/description и тегов.

    Returns:
        Кортеж (score, -idx) — вторая компонента для стабильной сортировки.
    """
    score = 0
    wrong_val = entry.get("wrong", "")
    if isinstance(wrong_val, str):
        wrong_stripped = wrong_val.strip()
        if wrong_stripped and _contains_pattern(normalized_text, wrong_stripped):
            score += get_scoring_weight("wrong_exact_match")
    if score == 0:
        for field in ("name", "rule", "description"):
            value = entry.get(field)
            if not isinstance(value, str):
                continue
            stripped = value.strip()
            if stripped and _contains_pattern(normalized_text, stripped):
                score += get_scoring_weight("partial_text_match")
                break
    entry_tags = entry.get("tags", [])
    if not isinstance(entry_tags, list | tuple):
        entry_tags = []
    tag_set = {normalize_tag(tag) for tag in entry_tags if isinstance(tag, str)}
    overlap = len(tag_set & wanted_tags)
    score += overlap * get_scoring_weight("tag_primary")
    if overlap > 0:
        score += get_scoring_weight("tag_primary_bonus")
    if expanded_tags:
        score += len(tag_set & expanded_tags) * get_scoring_weight("tag_expanded")
    return score, -idx


def _str_pattern(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _patterns_from_str_or_list(value: Any) -> list[str]:
    single = _str_pattern(value)
    if single is not None:
        return [single]
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        pattern = _str_pattern(item)
        if pattern is not None:
            result.append(pattern)
    return result


def _patterns_from_containers(entry: dict[str, Any]) -> list[str]:
    result: list[str] = []
    for container_key in ("steps", "sections"):
        container = entry.get(container_key)
        if not isinstance(container, list):
            continue
        for step in container:
            if not isinstance(step, dict):
                continue
            for field in ("name", "description"):
                pattern = _str_pattern(step.get(field))
                if pattern is not None:
                    result.append(pattern)
    return result


def _collect_structural_patterns(entry: dict[str, Any]) -> list[str]:
    raw: list[str] = []
    for field in ("name", "description", "rule"):
        pattern = _str_pattern(entry.get(field))
        if pattern is not None:
            raw.append(pattern)
    raw.extend(_patterns_from_str_or_list(entry.get("when_to_use")))
    raw.extend(_patterns_from_containers(entry))

    unique: list[str] = []
    seen: set[str] = set()
    for pattern in raw:
        if pattern not in seen:
            seen.add(pattern)
            unique.append(pattern)
    return unique


def _text_match_score(
    patterns: list[str],
    name_stripped: str,
    normalized_text: str,
) -> int:
    for pattern in patterns:
        if not _contains_pattern(normalized_text, pattern):
            continue
        if name_stripped and pattern == name_stripped:
            return get_scoring_weight("name_exact_match")
        return get_scoring_weight("partial_text_match")
    return 0


def score_structural_entry(
    entry: dict[str, Any],
    normalized_text: str,
    wanted_tags: set[str],
    idx: int,
    expanded_tags: set[str] | None = None,
) -> tuple[int, int]:
    """Считает скор структурной записи с учётом полей name/description/rule и тегов.

    Returns:
        Кортеж (score, -idx) — вторая компонента для стабильной сортировки.
    """
    patterns = _collect_structural_patterns(entry)
    name_stripped = _str_pattern(entry.get("name")) or ""
    score = _text_match_score(patterns, name_stripped, normalized_text)

    entry_tags = entry.get("tags", [])
    if not isinstance(entry_tags, list | tuple):
        entry_tags = []
    tag_set = {normalize_tag(tag) for tag in entry_tags if isinstance(tag, str)}
    overlap = len(tag_set & wanted_tags)
    score += overlap * get_scoring_weight("tag_primary")
    if overlap > 0:
        score += get_scoring_weight("tag_primary_bonus")
    if expanded_tags:
        score += len(tag_set & expanded_tags) * get_scoring_weight("tag_expanded")
    return score, -idx


def _make_dedupe_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    if "id" in entry:
        return ("id", entry["id"])

    def _container_signature(key: str) -> tuple[Any, ...]:
        container = entry.get(key)
        if not isinstance(container, list):
            return ()
        parts: list[str] = []
        for item in container:
            if isinstance(item, dict):
                parts.append(str(item.get("name", "")) + "|" + str(item.get("description", "")))
        return tuple(parts)

    return (
        entry.get("wrong", ""),
        entry.get("rule", ""),
        entry.get("description", ""),
        entry.get("name", ""),
        _container_signature("steps"),
        _container_signature("sections"),
    )


def _normalize_tag_set(tags: Iterable[str]) -> set[str]:
    return {normalize_tag(tag) for tag in tags if isinstance(tag, str)}


def _get_entry_tag_set(entry: dict[str, Any]) -> set[str]:
    raw_tags = entry.get("tags", [])
    if not isinstance(raw_tags, list | tuple):
        return set()
    return {normalize_tag(tag) for tag in raw_tags if isinstance(tag, str)}


def _get_text_match_strength(entry: dict[str, Any], normalized_text: str) -> int:
    if not normalized_text:
        return 0
    patterns = _get_entry_match_patterns(entry)
    if not patterns:
        return 0
    first = patterns[0]
    if _contains_pattern(normalized_text, first):
        return get_scoring_weight("wrong_exact_match")
    for pattern in patterns[1:]:
        if _contains_pattern(normalized_text, pattern):
            return get_scoring_weight("partial_text_match")
    return 0


def _has_text_match(entry: dict[str, Any], normalized_text: str) -> bool:
    return _get_text_match_strength(entry, normalized_text) > 0


def _get_primary_overlap(entry: dict[str, Any], wanted_tags: set[str]) -> int:
    if not wanted_tags:
        return 0
    return len(_get_entry_tag_set(entry) & wanted_tags)


def _get_any_overlap(
    entry: dict[str, Any],
    wanted_tags: set[str],
    expanded_tags: set[str] | None,
) -> int:
    tag_set = _get_entry_tag_set(entry)
    overlap = len(tag_set & wanted_tags)
    if expanded_tags:
        overlap += len(tag_set & expanded_tags)
    return overlap


def _is_neutral_candidate(entry: dict[str, Any], policy: FallbackPolicy) -> bool:
    tag_set = _get_entry_tag_set(entry)
    if not tag_set:
        return False
    if not (tag_set & set(policy.neutral_tags)):
        return False
    return _entry_info_score(entry) >= policy.min_info_score_for_neutral


def _collect_with_budget(
    ranked_entries: list[dict[str, Any]],
    limit: int,
    char_budget: int | None,
) -> tuple[list[dict[str, Any]], int]:
    result: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    chars_used = 0
    dropped = 0
    for _idx, entry in enumerate(ranked_entries):
        key = _make_dedupe_key(entry)
        if key in seen_keys:
            continue
        entry_chars = _estimate_entry_chars(entry)
        if char_budget is not None and chars_used + entry_chars > char_budget:
            dropped += 1
            continue
        seen_keys.add(key)
        result.append(entry)
        chars_used += entry_chars
        if len(result) >= limit:
            break
    return result, dropped


def _log_stage_debug(
    debug_context: str,
    stage: FallbackStage,
    candidates: list[dict[str, Any]],
    selected: list[dict[str, Any]],
) -> None:
    if not logger.isEnabledFor(logging.DEBUG):
        return
    preview = [entry.get("name", entry.get("wrong", "?"))[:40] for entry in selected[:5]]
    logger.debug(
        "[%s] stage=%s candidates=%s selected=%s preview=%s",
        debug_context,
        stage.value,
        len(candidates),
        len(selected),
        preview,
    )


def _sort_ranked(scored: list[tuple[int, int, dict[str, Any]]]) -> list[dict[str, Any]]:
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [entry for _, _, entry in scored]


def _ensure_return_type(
    result: list[dict[str, Any]] | tuple[list[dict[str, Any]], FallbackStage, int],
    *,
    return_meta: bool,
) -> list[dict[str, Any]] | RetrievalResult:
    if return_meta:
        if isinstance(result, RetrievalResult):
            return result
        if isinstance(result, tuple) and len(result) == 3:
            return RetrievalResult(result[0], result[1], result[2])
        raise TypeError(
            "_select_ranked_entries с return_meta=True должен возвращать "
            "tuple из 3 элементов (entries, stage, dropped), "
            f"но получил {type(result).__name__}: {result!r}"
        )
    else:
        if not isinstance(result, list):
            raise TypeError(
                "_select_ranked_entries с return_meta=False должен возвращать "
                f"list, но получил {type(result).__name__}: {result!r}"
            )
    return result


def _entry_semantic_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    """Стабильный ключ для сопоставления результатов semantic search с entries.

    SemanticIndex.search возвращает записи из своего _loaded_kb, а retrieval —
    из get_knowledge_base (срез по тегам). Это разные dict-объекты, поэтому
    идентичность объекта в памяти не совпадает. Ключ: id-поле, если есть;
    иначе — композитный ключ из текстовых полей.
    """
    entry_id = entry.get("id")
    if entry_id is not None:
        return ("id", entry_id)
    return (
        "content",
        entry.get("wrong", ""),
        entry.get("correct", ""),
        entry.get("rule", ""),
        entry.get("name", ""),
        entry.get("description", ""),
    )


def _semantic_rerank(
    entries: list[dict[str, Any]],
    query: str,
    semantic_weight: float = 0.35,
    top_k_factor: int = 3,
    *,
    service: SemanticIndexService | None = None,
) -> list[dict[str, Any]]:
    if not entries or not query or not query.strip() or semantic_weight <= 0:
        return entries
    if service is None:
        # Явный сервис не передан — rerank не выполняется.
        # Fallback на _default_service убран: иначе запрос одного
        # приложения мог бы использовать индекс другого.
        return entries
    try:
        index = service.ensure("cointegrated/rubert-tiny2")
        if index is None or not index.is_ready():
            return entries
    except ImportError:
        return entries

    n = len(entries)
    top_k = min(n * top_k_factor, 200)
    try:
        semantic_results = index.search(query.strip(), top_k=top_k)
    except ImportError:
        return entries
    sem_score_map: dict[tuple[Any, ...], float] = {
        _entry_semantic_key(entry): score for entry, score in semantic_results
    }

    def keyword_rank_score(pos: int) -> float:
        return 1.0 - (pos / n) if n > 1 else 1.0

    combined: list[tuple[float, int, dict[str, Any]]] = []
    for pos, entry in enumerate(entries):
        kw_score = keyword_rank_score(pos)
        sem_score = sem_score_map.get(_entry_semantic_key(entry), 0.0)
        total = kw_score * (1.0 - semantic_weight) + sem_score * semantic_weight
        combined.append((total, pos, entry))
    combined.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    reranked = [entry for _, _, entry in combined]

    if logger.isEnabledFor(logging.DEBUG):
        before = [e.get("name", e.get("wrong", "?"))[:30] for e in entries[:3]]
        after = [e.get("name", e.get("wrong", "?"))[:30] for e in reranked[:3]]
        if before != after:
            logger.debug(
                "Семантический re-ranking изменил порядок. До: %s. После: %s",
                before,
                after,
            )
    return reranked


# ============================================================================
# Стадии _select_ranked_entries
# ============================================================================


def _try_strong_stage(
    candidates: list[dict[str, Any]],
    normalized_text: str,
    wanted_set: set[str],
    params: SelectionParams,
    limit: int,
    policy: FallbackPolicy,
) -> tuple[list[dict[str, Any]], int] | None:
    """Пытается выбрать записи strong-стадии."""
    effective_min_score = (
        policy.min_strong_score
        if params.min_score is None
        else max(params.min_score, policy.min_strong_score)
    )
    scorer = params.scorer or score_rule_entry

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, entry in enumerate(candidates):
        score, tie = scorer(
            entry,
            normalized_text,
            wanted_set,
            idx,
            expanded_tags=params.expanded_tags,
        )
        if params.require_text_match and not _has_text_match(entry, normalized_text):
            continue
        if score >= effective_min_score:
            scored.append((score, tie, entry))

    if not scored:
        return None

    ranked = _sort_ranked(scored)
    result, dropped = _collect_with_budget(ranked, limit, params.char_budget)
    _log_stage_debug(params.debug_context, FallbackStage.STRONG, candidates, result)
    if dropped:
        logger.info(
            "[%s] char_budget truncated %d records (stage=%s)",
            params.debug_context,
            dropped,
            FallbackStage.STRONG.value,
        )
    return result, dropped


def _try_text_only_stage(
    candidates: list[dict[str, Any]],
    normalized_text: str,
    wanted_set: set[str],  # часть единой сигнатуры стадий; здесь не используется
    params: SelectionParams,
    limit: int,
    policy: FallbackPolicy,
) -> tuple[list[dict[str, Any]], int] | None:
    """Пытается выбрать записи text_only-стадии."""
    if not policy.allow_text_only:
        return None

    text_only_scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, entry in enumerate(candidates):
        text_strength = _get_text_match_strength(entry, normalized_text)
        if text_strength <= 0:
            continue
        info = _entry_info_score(entry)
        text_only_scored.append((text_strength, info - idx, entry))

    if not text_only_scored:
        return None

    text_only_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    ranked = [entry for _, _, entry in text_only_scored]
    result, dropped = _collect_with_budget(ranked, limit, params.char_budget)
    _log_stage_debug(params.debug_context, FallbackStage.TEXT_ONLY, candidates, result)
    if dropped:
        logger.info(
            "[%s] char_budget truncated %d records (stage=%s)",
            params.debug_context,
            dropped,
            FallbackStage.TEXT_ONLY.value,
        )
    return result, dropped


def _try_tag_only_stage(
    candidates: list[dict[str, Any]],
    normalized_text: str,  # часть единой сигнатуры стадий; здесь не используется
    wanted_set: set[str],
    params: SelectionParams,
    limit: int,
    policy: FallbackPolicy,
) -> tuple[list[dict[str, Any]], int] | None:
    """Пытается выбрать записи tag_only-стадии."""
    if not policy.allow_tag_only:
        return None

    tag_only_scored: list[tuple[int, int, int, dict[str, Any]]] = []
    for idx, entry in enumerate(candidates):
        if policy.primary_only_for_tag_fallback:
            overlap = _get_primary_overlap(entry, wanted_set)
        else:
            overlap = _get_any_overlap(entry, wanted_set, params.expanded_tags)
        if overlap <= 0:
            continue
        info = _entry_info_score(entry)
        tag_only_scored.append((overlap, info, -idx, entry))

    if not tag_only_scored:
        return None

    tag_only_scored.sort(
        key=lambda item: (item[0], item[1], item[2]),
        reverse=True,
    )
    ranked = [entry for _, _, _, entry in tag_only_scored]
    result, dropped = _collect_with_budget(ranked, limit, params.char_budget)
    _log_stage_debug(params.debug_context, FallbackStage.TAG_ONLY, candidates, result)
    if dropped:
        logger.info(
            "[%s] char_budget truncated %d records (stage=%s)",
            params.debug_context,
            dropped,
            FallbackStage.TAG_ONLY.value,
        )
    return result, dropped


def _try_neutral_stage(
    candidates: list[dict[str, Any]],
    normalized_text: str,  # часть единой сигнатуры стадий; здесь не используется
    wanted_set: set[str],  # часть единой сигнатуры стадий; здесь не используется
    params: SelectionParams,
    limit: int,
    policy: FallbackPolicy,
) -> tuple[list[dict[str, Any]], int] | None:
    """Пытается выбрать записи neutral-стадии."""
    if not policy.allow_neutral_fallback:
        return None

    neutral_scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, entry in enumerate(candidates):
        if not _is_neutral_candidate(entry, policy):
            continue
        info = _entry_info_score(entry)
        neutral_scored.append((info, -idx, entry))

    if not neutral_scored:
        return None

    neutral_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    ranked = [entry for _, _, entry in neutral_scored]
    result, dropped = _collect_with_budget(ranked, limit, params.char_budget)
    _log_stage_debug(params.debug_context, FallbackStage.NEUTRAL, candidates, result)
    if dropped:
        logger.info(
            "[%s] char_budget truncated %d records (stage=%s)",
            params.debug_context,
            dropped,
            FallbackStage.NEUTRAL.value,
        )
    return result, dropped


# ============================================================================
# Основная функция — координатор стадий
# ============================================================================


def _select_ranked_entries(
    entries: list[dict[str, Any]],
    normalized_text: str,
    wanted_tags: Iterable[str],
    limit: int,
    params: SelectionParams,
) -> list[dict[str, Any]] | RetrievalResult:
    """
    Общая функция ранжирования записей с quality-gated fallback.
    Стадии: strong -> text_only -> tag_only -> neutral -> empty.
    Если params.return_meta=True, возвращает (entries, stage, dropped).
    """
    if not entries or limit <= 0:
        result: list[dict[str, Any]] | RetrievalResult
        if params.return_meta:
            result = RetrievalResult([], FallbackStage.EMPTY, 0)
        else:
            result = []
        return _ensure_return_type(result, return_meta=params.return_meta)

    policy = params.fallback_policy or RULE_FALLBACK_POLICY
    candidates = entries if params.candidate_limit is None else entries[: params.candidate_limit]
    wanted_set = _normalize_tag_set(wanted_tags)

    # Пробуем стадии по порядку
    for stage_func, stage_name in [
        (_try_strong_stage, FallbackStage.STRONG),
        (_try_text_only_stage, FallbackStage.TEXT_ONLY),
        (_try_tag_only_stage, FallbackStage.TAG_ONLY),
        (_try_neutral_stage, FallbackStage.NEUTRAL),
    ]:
        result_entries_dropped = stage_func(
            candidates=candidates,
            normalized_text=normalized_text,
            wanted_set=wanted_set,
            params=params,
            limit=limit,
            policy=policy,
        )
        if result_entries_dropped is not None:
            result_entries, dropped = result_entries_dropped
            res: list[dict[str, Any]] | RetrievalResult
            if params.return_meta:
                res = RetrievalResult(result_entries, stage_name, dropped)
            else:
                res = result_entries
            return _ensure_return_type(res, return_meta=params.return_meta)

    # Если ни одна стадия не сработала
    _log_stage_debug(params.debug_context, FallbackStage.EMPTY, candidates, [])
    empty_res: list[dict[str, Any]] | RetrievalResult
    if params.return_meta:
        empty_res = RetrievalResult([], FallbackStage.EMPTY, 0)
    else:
        empty_res = []
    return _ensure_return_type(empty_res, return_meta=params.return_meta)


# ---------------------------------------------------------------------------
# Публичные функции
# ---------------------------------------------------------------------------

_CATEGORY_CONFIG: dict[str, dict[str, Any]] = {
    "grammar": {
        "attr": "grammar_errors",
        "default_tags": ["grammar"],
        "fallback_policy": RULE_FALLBACK_POLICY,
        "default_limit": 10,
    },
    "style": {
        "attr": "stylistic_issues",
        "default_tags": ["style"],
        "fallback_policy": RULE_FALLBACK_POLICY,
        "default_limit": 10,
    },
    "logic": {
        "attr": "logic_issues",
        "default_tags": ["logic"],
        "fallback_policy": RULE_FALLBACK_POLICY,
        "default_limit": 8,
    },
    "structural": {
        "attr": None,
        "default_tags": [],
        "fallback_policy": STRUCTURAL_FALLBACK_POLICY,
        "default_limit": 10,
    },
}


@overload
def select_entries(
    kb_or_entries: Any,
    text: str,
    tags: Iterable[str],
    category: Literal["grammar", "style", "logic", "structural"],
    params: SelectionParams | None = None,
    limit: int = 10,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    return_meta: Literal[True],
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> RetrievalResult: ...


@overload
def select_entries(
    kb_or_entries: Any,
    text: str,
    tags: Iterable[str],
    category: Literal["grammar", "style", "logic", "structural"],
    params: SelectionParams | None = None,
    limit: int = 10,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    return_meta: Literal[False] = False,
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> list[dict[str, Any]]: ...


@overload
def select_entries(
    kb_or_entries: Any,
    text: str,
    tags: Iterable[str],
    category: Literal["grammar", "style", "logic", "structural"],
    params: SelectionParams | None = None,
    limit: int = 10,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    return_meta: bool,
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> list[dict[str, Any]] | RetrievalResult: ...


def select_entries(
    kb_or_entries: Any,
    text: str,
    tags: Iterable[str],
    category: Literal["grammar", "style", "logic", "structural"],
    params: SelectionParams | None = None,
    limit: int = 10,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    return_meta: bool = False,
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> list[dict[str, Any]] | RetrievalResult:
    """Отбирает записи из KB по категории, тексту и тегам с учётом fallback.

    Единый внутренний путь через _select_entries_full; форма ответа задаётся
    return_meta.

    Args:
        kb_or_entries: KB-объект или список записей (для category="structural").
        text: Исходный текст для keyword-сравнения.
        tags: Теги для скоринга.
        category: Категория отбора.
        params: Параметры отбора; при None собираются по category.
        limit: Максимум записей в результате.
        candidate_limit: Ограничение числа кандидатов до скоринга.
        min_score: Минимальный скор для включения.
        char_budget: Бюджет символов на результат.
        return_meta: Вернуть RetrievalResult с метаданными.
        semantic_rerank: Применить семантический re-rank после keyword-отбора.

    Returns:
        Список записей или RetrievalResult при return_meta=True.

    Raises:
        TypeError: Для category="structural", если kb_or_entries не list.
    """
    full = _select_entries_full(
        kb_or_entries=kb_or_entries,
        text=text,
        tags=tags,
        category=category,
        params=params,
        limit=limit,
        candidate_limit=candidate_limit,
        min_score=min_score,
        char_budget=char_budget,
        semantic_rerank=semantic_rerank,
        semantic_index_service=semantic_index_service,
    )
    if return_meta:
        return full
    return full.entries


_SelectionInputs = tuple[
    SelectionParams, list[dict[str, Any]] | None, str, list[str], tuple[int, int] | None
]


def _resolve_selection_inputs(
    kb_or_entries: Any,
    text: str,
    tags: Iterable[str],
    category: Literal["grammar", "style", "logic", "structural"],
    params: SelectionParams | None,
    limit: int,
    candidate_limit: int | None,
    min_score: int,
    char_budget: int | None,
    *,
    semantic_rerank: bool,
    return_meta: bool,
) -> _SelectionInputs:
    """Готовит params, источник записей и нормализованные входы для select_*.

    Если ``params`` передан — его поля ``candidate_limit``, ``min_score``,
    ``char_budget``, ``semantic_rerank`` используются как есть; внешние
    одноимённые аргументы игнорируются. ``return_meta`` в ``params``
    заменяется на переданный в вызов через ``dataclasses.replace`` —
    форма ответа определяется публичным вызовом, а не полем объекта.
    Отдельный ``limit`` остаётся внешним.

    Если ``params=None`` — ``SelectionParams`` собирается по ``category``
    (scorer, fallback_policy, min_score, char_budget, semantic_rerank,
    candidate_limit, return_meta из аргументов вызова).

    Возвращает кортеж (params, entries_source, normalized_text, effective_tags,
    early_return). Если early_return не None — это (score, -idx) для
    раннего возврата (пустой блок), и вызывающий должен вернуть пустой
    результат соответствующей формы.
    """
    if params is None:
        scorer = score_rule_entry if category != "structural" else score_structural_entry
        fb_policy = STRUCTURAL_FALLBACK_POLICY if category == "structural" else RULE_FALLBACK_POLICY
        params = SelectionParams(
            require_text_match=False,
            scorer=scorer,
            candidate_limit=candidate_limit,
            debug_context=category,
            expanded_tags=None,
            min_score=min_score,
            char_budget=char_budget,
            fallback_policy=fb_policy,
            return_meta=return_meta,
            semantic_rerank=semantic_rerank,
        )
    else:
        params = replace(params, return_meta=return_meta)

    entries_source: list[dict[str, Any]] | None
    if category == "structural":
        if not isinstance(kb_or_entries, list):
            raise TypeError("For category 'structural', kb_or_entries must be a list of entries.")
        entries_source = kb_or_entries
        normalized_text = ""
        effective_tags = list(tags) or []
    else:
        config = _CATEGORY_CONFIG[category]
        attr = config["attr"]
        entries_source = getattr(kb_or_entries, attr, [])
        if not entries_source:
            logger.warning("select_entries: %s пустой. Блок %s не будет добавлен.", attr, category)
            return params, None, "", [], (0, 0)  # early return
        normalized_text = normalize_text_for_match(text)
        effective_tags = list(tags) or config.get("default_tags", [category])

    return params, entries_source, normalized_text, effective_tags, None


def _apply_semantic_rerank_if_needed(
    raw: list[dict[str, Any]] | RetrievalResult,
    category: str,
    text: str,
    *,
    semantic_rerank: bool,
    return_meta: bool,
    semantic_index_service: SemanticIndexService | None = None,
) -> list[dict[str, Any]] | RetrievalResult:
    if category == "structural":
        return raw
    weight = 0.35 if semantic_rerank else 0.0
    if return_meta:
        if not isinstance(raw, RetrievalResult):
            raise RuntimeError(
                "_apply_semantic_rerank_if_needed: expected RetrievalResult "
                f"when return_meta=True, got {type(raw).__name__}"
            )
        reranked = _semantic_rerank(
            raw.entries,
            text,
            semantic_weight=weight,
            service=semantic_index_service,
        )
        return RetrievalResult(reranked, raw.stage, raw.dropped_count)
    if not isinstance(raw, list):
        raise RuntimeError(
            "_apply_semantic_rerank_if_needed: expected list "
            f"when return_meta=False, got {type(raw).__name__}"
        )
    return _semantic_rerank(raw, text, semantic_weight=weight, service=semantic_index_service)


def _select_entries_full(
    kb_or_entries: Any,
    text: str,
    tags: Iterable[str],
    category: Literal["grammar", "style", "logic", "structural"],
    params: SelectionParams | None = None,
    limit: int = 10,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> RetrievalResult:
    """Единый внутренний путь отбора: всегда возвращает RetrievalResult.

    Обе публичные формы (select_entries с return_meta и select_entries_with_meta)
    делегируют сюда; различие только в извлечении списка на внешней границе.
    """
    p, entries_source, normalized_text, effective_tags, early = _resolve_selection_inputs(
        kb_or_entries=kb_or_entries,
        text=text,
        tags=tags,
        category=category,
        params=params,
        limit=limit,
        candidate_limit=candidate_limit,
        min_score=min_score,
        char_budget=char_budget,
        semantic_rerank=semantic_rerank,
        return_meta=True,
    )
    if early is not None:
        return RetrievalResult([], FallbackStage.EMPTY, 0)
    if entries_source is None:
        return RetrievalResult([], FallbackStage.EMPTY, 0)

    raw = _select_ranked_entries(
        entries=entries_source,
        normalized_text=normalized_text,
        wanted_tags=effective_tags,
        limit=limit,
        params=p,
    )
    reranked = _apply_semantic_rerank_if_needed(
        raw,
        category,
        text,
        semantic_rerank=p.semantic_rerank,
        return_meta=True,
        semantic_index_service=semantic_index_service,
    )
    if not isinstance(reranked, RetrievalResult):
        raise RuntimeError(
            "_select_entries_full: expected RetrievalResult "
            f"after rerank, got {type(reranked).__name__}"
        )
    return reranked


def select_entries_with_meta(
    kb_or_entries: Any,
    text: str,
    tags: Iterable[str],
    category: Literal["grammar", "style", "logic", "structural"],
    params: SelectionParams | None = None,
    limit: int = 10,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> RetrievalResult:
    """Стабильный контракт: всегда возвращает RetrievalResult.

    Тонкая обёртка над _select_entries_full. Если передан params с
    return_meta=False, он будет заменён на return_meta=True через
    dataclasses.replace: новый метод по определению возвращает metadata.

    Args:
        kb_or_entries: KB-объект или список записей (для category="structural").
        text: Исходный текст для keyword-сравнения.
        tags: Теги для скоринга.
        category: Категория отбора.
        params: Параметры отбора; при None собираются по category.
        limit: Максимум записей в результате.
        candidate_limit: Ограничение числа кандидатов до скоринга.
        min_score: Минимальный скор для включения.
        char_budget: Бюджет символов на результат.
        semantic_rerank: Применить семантический re-rank после keyword-отбора.

    Returns:
        RetrievalResult(entries, stage, dropped_count).

    Raises:
        TypeError: Для category="structural", если kb_or_entries не list.
    """
    return _select_entries_full(
        kb_or_entries=kb_or_entries,
        text=text,
        tags=tags,
        category=category,
        params=params,
        limit=limit,
        candidate_limit=candidate_limit,
        min_score=min_score,
        char_budget=char_budget,
        semantic_rerank=semantic_rerank,
        semantic_index_service=semantic_index_service,
    )


# ---------------------------------------------------------------------------
# Обёртки для обратной совместимости
# ---------------------------------------------------------------------------


def select_grammar_rules(
    kb: Any,
    text: str,
    tags: Iterable[str],
    limit: int = 10,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    return_meta: bool = False,
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> list[dict[str, Any]] | RetrievalResult:
    """Обёртка для обратной совместимости: select_entries для категории "grammar"."""
    params = SelectionParams(
        scorer=score_rule_entry,
        candidate_limit=candidate_limit,
        debug_context="grammar",
        min_score=min_score,
        char_budget=char_budget,
        fallback_policy=RULE_FALLBACK_POLICY,
        return_meta=return_meta,
        semantic_rerank=semantic_rerank,
    )
    return select_entries(
        kb,
        text,
        tags,
        "grammar",
        params=params,
        limit=limit,
        return_meta=return_meta,
        semantic_rerank=semantic_rerank,
        semantic_index_service=semantic_index_service,
    )


def select_style_issues(
    kb: Any,
    text: str,
    tags: Iterable[str],
    limit: int = 10,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    return_meta: bool = False,
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> list[dict[str, Any]] | RetrievalResult:
    """Обёртка для обратной совместимости: select_entries для категории "style"."""
    params = SelectionParams(
        scorer=score_rule_entry,
        candidate_limit=candidate_limit,
        debug_context="style",
        min_score=min_score,
        char_budget=char_budget,
        fallback_policy=RULE_FALLBACK_POLICY,
        return_meta=return_meta,
        semantic_rerank=semantic_rerank,
    )
    return select_entries(
        kb,
        text,
        tags,
        "style",
        params=params,
        limit=limit,
        return_meta=return_meta,
        semantic_rerank=semantic_rerank,
        semantic_index_service=semantic_index_service,
    )


def select_logic_issues(
    kb: Any,
    text: str,
    tags: Iterable[str],
    limit: int = 8,
    candidate_limit: int | None = None,
    min_score: int = 1,
    char_budget: int | None = None,
    *,
    return_meta: bool = False,
    semantic_rerank: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> list[dict[str, Any]] | RetrievalResult:
    """Обёртка для обратной совместимости: select_entries для категории "logic" (limit по умолчанию 8)."""
    params = SelectionParams(
        scorer=score_rule_entry,
        candidate_limit=candidate_limit,
        debug_context="logic",
        min_score=min_score,
        char_budget=char_budget,
        fallback_policy=RULE_FALLBACK_POLICY,
        return_meta=return_meta,
        semantic_rerank=semantic_rerank,
    )
    return select_entries(
        kb,
        text,
        tags,
        "logic",
        params=params,
        limit=limit,
        return_meta=return_meta,
        semantic_rerank=semantic_rerank,
        semantic_index_service=semantic_index_service,
    )


def select_structural_by_tags_or_all(
    entries: list[dict[str, Any]],
    tags: Iterable[str],
    limit: int,
    expanded_tags: set[str] | None = None,
    min_score: int | None = None,
    char_budget: int | None = None,
    *,
    return_meta: bool = False,
) -> list[dict[str, Any]] | RetrievalResult:
    """Обёртка для обратной совместимости: select_entries для структурных записей по тегам с fallback."""
    params = SelectionParams(
        scorer=score_structural_entry,
        candidate_limit=None,
        debug_context="tags_or_all",
        expanded_tags=expanded_tags,
        min_score=min_score,
        char_budget=char_budget,
        fallback_policy=STRUCTURAL_FALLBACK_POLICY,
        return_meta=return_meta,
        semantic_rerank=False,
    )
    return select_entries(
        entries,
        "",
        tags,
        "structural",
        params=params,
        limit=limit,
        return_meta=return_meta,
    )
