# src/prompt_builder/kb_assembly.py
"""
Сборка блока знаний: функции уровня модуля, перенесённые из PromptBuilder.

Итерация S1 карты «Разбиение builder.py». Тела функций перенесены дословно;
отличие только в способе доступа к `self._limits` и `self.get_knowledge_base` —
теперь это явные аргументы `default_limits` и `get_kb`. Промпт, порядок блоков
и диагностика не меняются.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, cast

from src.config_types import (
    AssemblyBlockDiagnostics,
    AssemblyTrace,
    DomainConfig,
    KnowledgeBase,
    LimitsConfig,
)
from src.reason_codes import ReasonCode

from .contracts import KnowledgeBlockRequest
from .kb_rendering import (
    KB_BLOCK_REGISTRY,
    ProcessContext,
    _append_evaluation_techniques,
    _append_glossary,
    _append_nkrj,
    _process_kb_block,
)

logger = logging.getLogger(__name__)


def merge_domain_limits(default_limits: LimitsConfig, domain_config: DomainConfig) -> LimitsConfig:
    """Возвращает LimitsConfig с override-полями из domain_config.kb_limits."""
    overrides = domain_config.kb_limits or {}
    base = default_limits
    return LimitsConfig(
        grammar=overrides.get("grammar", base.grammar),
        style=overrides.get("style", base.style),
        logic=overrides.get("logic", base.logic),
        composition=overrides.get("composition", base.composition),
        cohesion=overrides.get("cohesion", overrides.get("local_cohesion", base.cohesion)),
        composition_errors=overrides.get("composition_errors", base.composition_errors),
        storytelling=overrides.get("storytelling", base.storytelling),
        marketing=overrides.get("marketing", base.marketing),
        rhetoric=overrides.get("rhetoric", base.rhetoric),
        editorial=overrides.get("editorial", base.editorial),
        glossary=overrides.get("glossary", base.glossary),
        stop_words_category=overrides.get("stop_words", base.stop_words_category),
        stop_words_items=overrides.get("stop_words_items", base.stop_words_items),
        nkrj=overrides.get("nkrj", base.nkrj),
        casestudy=overrides.get("casestudy", base.casestudy),
        grammar_candidates=overrides.get("grammar_candidates", base.grammar_candidates),
        style_candidates=overrides.get("style_candidates", base.style_candidates),
        logic_candidates=overrides.get("logic_candidates", base.logic_candidates),
        storytelling_candidates=overrides.get(
            "storytelling_candidates", base.storytelling_candidates
        ),
        marketing_candidates=overrides.get("marketing_candidates", base.marketing_candidates),
        rhetoric_candidates=overrides.get("rhetoric_candidates", base.rhetoric_candidates),
        evaluation_techniques=overrides.get("evaluation_techniques", base.evaluation_techniques),
    )


def add_trace_diagnostic(
    trace: AssemblyTrace | None,
    name: str,
    *,
    eligible: bool,
    included: bool,
    reason_codes: list[str],
    empty: bool = False,
    char_count: int = 0,
    entries_count: int = 0,
) -> None:
    """Добавляет диагностику в trace (если trace не None)."""
    if trace is not None:
        trace.add_block(
            AssemblyBlockDiagnostics(
                name=name,
                eligible=eligible,
                included=included,
                reason_codes=reason_codes,
                empty=empty,
                char_count=char_count,
                entries_count=entries_count,
            )
        )


def process_stop_words_block(
    kb: KnowledgeBase,
    req: KnowledgeBlockRequest,
    lines: list[str],
    trace: AssemblyTrace | None,
    effective_limits: LimitsConfig,
) -> None:
    """Обрабатывает блок stop_words."""
    stop_words_budget = req.budget.get("stop_words")
    if not (stop_words_budget and stop_words_budget.enabled):
        return

    stop_words = kb.get("stop_words", {})
    if not stop_words:
        add_trace_diagnostic(
            trace,
            "stop_words",
            eligible=True,
            included=False,
            reason_codes=[ReasonCode.BLOCK_EMPTY_AFTER_BUILD],
            empty=True,
        )
        return

    start = len(lines)
    lines.append("Стоп-слова и нежелательные формулировки:")
    category_limit = stop_words_budget.entry_limit or effective_limits.stop_words_category
    for category, words in list(stop_words.items())[:category_limit]:
        if isinstance(words, list) and words:
            joined = ", ".join(str(w) for w in words[: effective_limits.stop_words_items])
            lines.append(f"- {category}: {joined}")

    add_trace_diagnostic(
        trace,
        "stop_words",
        eligible=True,
        included=True,
        reason_codes=[ReasonCode.BLOCK_INCLUDED],
        empty=False,
        char_count=sum(len(line) for line in lines[start:]),
        entries_count=len(lines) - start - 1,
    )


def process_evaluation_block(
    kb: KnowledgeBase,
    req: KnowledgeBlockRequest,
    lines: list[str],
    trace: AssemblyTrace | None,
) -> None:
    """Обрабатывает блок evaluation_techniques."""
    block_cfg = next(
        (cfg for cfg in KB_BLOCK_REGISTRY if cfg.name == "evaluation_techniques"),
        None,
    )
    if not block_cfg or not block_cfg.kb_attr:
        return

    eval_data = kb.get(block_cfg.kb_attr)
    if not eval_data:
        add_trace_diagnostic(
            trace,
            "evaluation_techniques",
            eligible=False,
            included=False,
            reason_codes=[ReasonCode.BLOCK_INELIGIBLE_KB_UNAVAILABLE],
        )
        return

    if not isinstance(eval_data, dict):
        logger.warning(
            "evaluation_techniques block is not a dict, got %s",
            type(eval_data).__name__,
        )
        add_trace_diagnostic(
            trace,
            "evaluation_techniques",
            eligible=False,
            included=False,
            reason_codes=[ReasonCode.BLOCK_EMPTY_AFTER_BUILD],
            empty=True,
        )
        return

    before_len = len("".join(lines))
    _append_evaluation_techniques(lines, "Техники работы с оценками:", eval_data)
    after_len = len("".join(lines))
    included = after_len > before_len

    reason_code = ReasonCode.BLOCK_INCLUDED if included else ReasonCode.BLOCK_EMPTY_AFTER_BUILD
    add_trace_diagnostic(
        trace,
        "evaluation_techniques",
        eligible=True,
        included=included,
        reason_codes=[reason_code],
        empty=not included,
        char_count=after_len - before_len,
        entries_count=1,
    )


def process_glossary_block(
    kb: KnowledgeBase,
    req: KnowledgeBlockRequest,
    lines: list[str],
    trace: AssemblyTrace | None,
) -> None:
    """Обрабатывает блок glossary."""
    glossary_budget = req.budget.get("glossary")
    if not (glossary_budget and glossary_budget.enabled):
        return

    glossary = kb.get("domain_glossary", {})
    if not glossary:
        add_trace_diagnostic(
            trace,
            "glossary",
            eligible=True,
            included=False,
            reason_codes=[ReasonCode.BLOCK_EMPTY_AFTER_BUILD],
            empty=True,
        )
        return

    before_len = len("".join(lines))
    _append_glossary(lines, glossary, glossary_budget.entry_limit)
    after_len = len("".join(lines))

    add_trace_diagnostic(
        trace,
        "glossary",
        eligible=True,
        included=True,
        reason_codes=[ReasonCode.BLOCK_INCLUDED],
        empty=False,
        char_count=after_len - before_len,
        entries_count=len(glossary),
    )


def process_nkrj_block(
    kb: KnowledgeBase,
    req: KnowledgeBlockRequest,
    lines: list[str],
    trace: AssemblyTrace | None,
) -> None:
    """Обрабатывает блок nkrj."""
    nkrj_budget = req.budget.get("nkrj")
    if not (nkrj_budget and nkrj_budget.enabled and req.nkrj_enabled):
        add_trace_diagnostic(
            trace,
            "nkrj",
            eligible=False,
            included=False,
            reason_codes=[ReasonCode.BLOCK_INELIGIBLE_FEATURE_DISABLED],
        )
        return

    nkrj = kb.get("nkrj_structure_patterns", {})
    if not nkrj:
        add_trace_diagnostic(
            trace,
            "nkrj",
            eligible=True,
            included=False,
            reason_codes=[ReasonCode.BLOCK_EMPTY_AFTER_BUILD],
            empty=True,
        )
        return

    before_len = len("".join(lines))
    _append_nkrj(lines, nkrj)
    after_len = len("".join(lines))

    add_trace_diagnostic(
        trace,
        "nkrj",
        eligible=True,
        included=True,
        reason_codes=[ReasonCode.BLOCK_INCLUDED],
        empty=False,
        char_count=after_len - before_len,
        entries_count=len(nkrj),
    )


def process_registry_block(
    block_cfg,
    kb: KnowledgeBase,
    req: KnowledgeBlockRequest,
    lines: list[str],
    meta: dict[str, Any],
    current_total: int,
    trace: AssemblyTrace | None,
    effective_limits: LimitsConfig,
) -> int:
    """Обрабатывает один блок из KB_BLOCK_REGISTRY. Возвращает обновлённый current_total."""
    block_budget = req.budget.get(block_cfg.budget_key)
    if not (block_budget and block_budget.enabled):
        add_trace_diagnostic(
            trace,
            block_cfg.name,
            eligible=False,
            included=False,
            reason_codes=[ReasonCode.BLOCK_INELIGIBLE_BUDGET_DISABLED],
        )
        return current_total

    # Feature-gating: блоки включаются, только если соответствующая фича активна
    feature_gated = False
    if (
        (block_cfg.name == "storytelling" and not req.storytelling_enabled)
        or (block_cfg.name == "marketing" and not req.marketing_enabled)
        or (block_cfg.name == "rhetoric" and not req.rhetoric_enabled)
        or (block_cfg.name == "editorial" and not req.editorial_enabled)
    ):
        feature_gated = True
        reason = ReasonCode.BLOCK_INELIGIBLE_FEATURE_DISABLED

    if feature_gated:
        add_trace_diagnostic(
            trace,
            block_cfg.name,
            eligible=False,
            included=False,
            reason_codes=[reason],
        )
        return current_total

    # evaluation_techniques обрабатывается отдельным методом
    if block_cfg.name == "evaluation_techniques":
        process_evaluation_block(kb, req, lines, trace)
        return current_total

    # Проверка доступности KB-данных для структурных блоков
    if block_cfg.uses_structural_call and block_cfg.kb_attr:
        if not kb.get(block_cfg.kb_attr):
            add_trace_diagnostic(
                trace,
                block_cfg.name,
                eligible=False,
                included=False,
                reason_codes=[ReasonCode.BLOCK_INELIGIBLE_KB_UNAVAILABLE],
            )
            return current_total

    ctx = ProcessContext(
        lines=lines,
        meta=meta,
        kb=kb,
        text=req.text,
        primary_tags=req.primary_tags,
        expanded_tags=req.expanded_tags,
        budget=block_budget,
        domain=req.domain,
        intent=req.intent,
        overlays=req.overlays,
        include_few_shot=req.include_few_shot,
        total_few_shot_used=current_total,
        limits=effective_limits,
        few_shot_seed=req.few_shot_seed,
        semantic_rerank=req.semantic_rerank,
        semantic_index_service=req.semantic_index_service,
    )

    before_len = len("".join(lines))
    before_entries = current_total
    current_total = _process_kb_block(config=block_cfg, ctx=ctx)
    after_len = len("".join(lines))

    included = (after_len > before_len) and (block_cfg.title in "\n".join(lines))
    empty = after_len == before_len
    char_count = after_len - before_len
    entries_added = current_total - before_entries

    reason_code = ReasonCode.BLOCK_INCLUDED if included else ReasonCode.BLOCK_SKIPPED
    add_trace_diagnostic(
        trace,
        block_cfg.name,
        eligible=True,
        included=included,
        reason_codes=[reason_code],
        empty=empty,
        char_count=char_count,
        entries_count=entries_added,
    )

    return current_total


def build_knowledge_block(
    req: KnowledgeBlockRequest,
    *,
    get_kb: Callable[[set[str], str | None], KnowledgeBase],
    default_limits: LimitsConfig,
) -> tuple[str, dict[str, Any], int] | tuple[str, dict[str, Any], int, AssemblyTrace]:
    """Сборка блока знаний. Принимает один датакласс KnowledgeBlockRequest.

    Args:
        req: параметры сборки.
        get_kb: callable(primary_tags, intent) -> KnowledgeBase.
        default_limits: базовые LimitsConfig (используются, если req.limits is None).
    """
    primary_tags = req.primary_tags
    if not primary_tags:
        primary_tags = {"grammar", "style", "editing", "clarity"}

    effective_limits = req.limits if req.limits is not None else default_limits
    kb = get_kb(primary_tags, req.intent)
    lines: list[str] = []
    meta: dict[str, Any] = {}
    current_total = req.total_few_shot_used
    trace = AssemblyTrace() if req.return_trace else None

    process_stop_words_block(kb, req, lines, trace, effective_limits)

    for block_cfg in KB_BLOCK_REGISTRY:
        current_total = process_registry_block(
            block_cfg, kb, req, lines, meta, current_total, trace, effective_limits
        )

    process_glossary_block(kb, req, lines, trace)
    process_nkrj_block(kb, req, lines, trace)

    if req.return_trace:
        return "\n".join(lines), meta, current_total, cast(AssemblyTrace, trace)
    return "\n".join(lines), meta, current_total
