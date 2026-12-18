"""
tests/test_knowledge_retrieval.py
================================
Тесты внутренней логики knowledge_retrieval.py.

Важно:
- это НЕ контрактные тесты API;
- они проверяют поведение отбора знаний;
- файл добавляется отдельно и не меняет рабочий код.

Запуск:
    pytest tests/test_knowledge_retrieval.py -v
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.knowledge_retrieval import (
    RULE_FALLBACK_POLICY,
    STRUCTURAL_FALLBACK_POLICY,
    FallbackPolicy,
    FallbackStage,
    RetrievalResult,
    SelectionParams,
    _collect_with_budget,
    _select_ranked_entries,
    score_rule_entry,
    score_structural_entry,
    select_entries,
    select_entries_with_meta,
    select_grammar_rules,
    select_structural_by_tags_or_all,
)
from src.scoring_weights import get_scoring_weight
from tests.conftest import KB_PATH


def make_rule_entry(
    wrong: str = "",
    correct: str = "",
    rule: str = "",
    description: str = "",
    tags: list[str] | None = None,
    entry_id: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "wrong": wrong,
        "correct": correct,
        "rule": rule,
        "description": description,
        "tags": tags or [],
    }
    if entry_id is not None:
        entry["id"] = entry_id
    return entry


def make_structural_entry(
    name: str = "",
    description: str = "",
    when_to_use: list[str] | None = None,
    tags: list[str] | None = None,
    entry_id: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "description": description,
        "when_to_use": when_to_use or [],
        "tags": tags or [],
    }
    if entry_id is not None:
        entry["id"] = entry_id
    return entry


class TestRuleFallbackOrder:
    """Проверяем порядок fallback для grammar/style/logic."""

    def test_strong_match_wins_over_weaker_candidates(self) -> None:
        kb = SimpleNamespace(
            grammar_errors=[
                make_rule_entry(
                    wrong="ихний",
                    correct="их",
                    rule="просторечие",
                    tags=["grammar"],
                    entry_id="strong",
                ),
                make_rule_entry(
                    wrong="",
                    correct="",
                    rule="общая грамматическая рекомендация",
                    description="полезно проверять согласование",
                    tags=["grammar"],
                    entry_id="weak_tag_only",
                ),
            ]
        )

        result = select_grammar_rules(
            kb=kb,
            text="В тексте встречается ихний вариант.",
            tags=["grammar"],
            limit=1,
        )

        assert len(result) == 1
        assert result[0]["id"] == "strong"

    def test_text_only_fallback_works_when_no_tag_match(self) -> None:
        entries = [
            make_rule_entry(
                wrong="канцелярит",
                correct="",
                rule="избегайте канцелярита",
                tags=["bureaucratic"],
                entry_id="text_only",
            ),
            make_rule_entry(
                wrong="",
                correct="",
                rule="нейтральное правило",
                tags=["other_tag"],
                entry_id="other",
            ),
        ]

        params = SelectionParams(
            scorer=score_rule_entry,
            fallback_policy=RULE_FALLBACK_POLICY,
        )
        result = _select_ranked_entries(
            entries=entries,
            normalized_text="в тексте есть канцелярит",
            wanted_tags=["missing_tag"],
            limit=1,
            params=params,
        )

        assert len(result) == 1
        assert result[0]["id"] == "text_only"

    def test_tag_only_fallback_works_when_no_text_match(self) -> None:
        entries = [
            make_rule_entry(
                wrong="",
                correct="",
                rule="проверьте согласование",
                tags=["grammar"],
                entry_id="tag_only",
            ),
            make_rule_entry(
                wrong="",
                correct="",
                rule="другое правило",
                tags=["other"],
                entry_id="other",
            ),
        ]

        params = SelectionParams(
            scorer=score_rule_entry,
            min_score=100,
            fallback_policy=RULE_FALLBACK_POLICY,
        )
        result = _select_ranked_entries(
            entries=entries,
            normalized_text="совсем другой текст без совпадений",
            wanted_tags=["grammar"],
            limit=1,
            params=params,
        )

        assert len(result) == 1
        assert result[0]["id"] == "tag_only"

    def test_rule_policy_does_not_use_neutral_fallback(self) -> None:
        entries = [
            make_rule_entry(
                wrong="",
                correct="",
                rule="нейтральная рекомендация",
                description="полезная общая подсказка",
                tags=["neutral", "editing"],
                entry_id="neutral_candidate",
            )
        ]

        params = SelectionParams(
            scorer=score_rule_entry,
            min_score=100,
            fallback_policy=RULE_FALLBACK_POLICY,
        )
        result = _select_ranked_entries(
            entries=entries,
            normalized_text="текст без совпадений",
            wanted_tags=["missing_tag"],
            limit=1,
            params=params,
        )

        assert result == []
        assert RULE_FALLBACK_POLICY.allow_neutral_fallback is False


class TestStructuralFallbackOrder:
    """Проверяем fallback для структурных записей."""

    def test_neutral_does_not_beat_tag_match_when_tag_match_exists(self) -> None:
        entries = [
            make_structural_entry(
                name="Композиция для блога",
                description="Подходит для блоговых текстов",
                when_to_use=["когда нужен понятный блоговый текст"],
                tags=["blog"],
                entry_id="tag_match",
            ),
            make_structural_entry(
                name="Нейтральный шаблон",
                description="Общий шаблон без привязки к домену",
                when_to_use=["когда нужен универсальный вариант"],
                tags=["neutral", "editing"],
                entry_id="neutral",
            ),
        ]

        result = select_structural_by_tags_or_all(
            entries=entries,
            tags=["blog"],
            limit=1,
            expanded_tags={"article"},
            min_score=100,
        )

        assert len(result) == 1
        assert result[0]["id"] == "tag_match"

    def test_tag_only_fallback_uses_primary_tags_only(self) -> None:
        entries = [
            make_structural_entry(
                name="Основной вариант",
                description="Совпадает по primary-тегу",
                when_to_use=["для blog"],
                tags=["blog"],
                entry_id="primary",
            ),
            make_structural_entry(
                name="Расширенный вариант",
                description="Совпадает только по expanded-тегу",
                when_to_use=["для article"],
                tags=["article"],
                entry_id="expanded",
            ),
        ]

        result = select_structural_by_tags_or_all(
            entries=entries,
            tags=["blog"],
            limit=2,
            expanded_tags={"article"},
            min_score=100,
        )

        assert len(result) == 1
        assert result[0]["id"] == "primary"

    def test_neutral_fallback_works_for_structural_entries(self) -> None:
        entries = [
            make_structural_entry(
                name="Нейтральный каркас",
                description="Универсальная структура",
                when_to_use=["когда нет точного совпадения"],
                tags=["neutral", "editing"],
                entry_id="neutral",
            )
        ]

        params = SelectionParams(
            scorer=score_structural_entry,
            min_score=100,
            fallback_policy=STRUCTURAL_FALLBACK_POLICY,
        )
        result = _select_ranked_entries(
            entries=entries,
            normalized_text="совсем другой текст",
            wanted_tags=["missing_tag"],
            limit=1,
            params=params,
        )

        assert len(result) == 1
        assert result[0]["id"] == "neutral"


class TestBudgetAndDeduplication:
    """Проверяем ограничение по размеру и удаление дублей."""

    def test_collect_with_budget_deduplicates_same_entries(self) -> None:
        first = make_rule_entry(
            wrong="ихний",
            correct="их",
            rule="просторечие",
            tags=["grammar"],
        )
        duplicate = make_rule_entry(
            wrong="ихний",
            correct="их",
            rule="просторечие",
            tags=["grammar"],
        )
        unique = make_rule_entry(
            wrong="ложить",
            correct="класть",
            rule="нелитературная форма",
            tags=["grammar"],
        )

        result, _ = _collect_with_budget(
            ranked_entries=[first, duplicate, unique],
            limit=10,
            char_budget=None,
        )

        assert len(result) == 2
        assert result[0]["wrong"] == "ихний"
        assert result[1]["wrong"] == "ложить"

    def test_collect_with_budget_respects_char_budget_after_first_entry(self) -> None:
        first = make_rule_entry(
            wrong="ихний",
            correct="их",
            rule="просторечие",
            description="короткая запись",
            tags=["grammar"],
            entry_id="first",
        )
        second = make_rule_entry(
            wrong="это очень длинная и явно лишняя запись для теста бюджета",
            correct="",
            rule="длинное правило",
            description="эта запись должна не поместиться, если бюджет уже почти исчерпан",
            tags=["grammar"],
            entry_id="second",
        )

        result, _ = _collect_with_budget(
            ranked_entries=[first, second],
            limit=10,
            char_budget=80,
        )

        assert len(result) == 1
        assert result[0]["id"] == "first"


class TestFallbackPolicySmoke:
    """Короткие проверки настроек policy, чтобы их не сломали случайно."""

    def test_rule_policy_flags(self) -> None:
        assert isinstance(RULE_FALLBACK_POLICY, FallbackPolicy)
        assert RULE_FALLBACK_POLICY.allow_text_only is True
        assert RULE_FALLBACK_POLICY.allow_tag_only is True
        assert RULE_FALLBACK_POLICY.allow_neutral_fallback is False
        assert RULE_FALLBACK_POLICY.primary_only_for_tag_fallback is True

    def test_structural_policy_flags(self) -> None:
        assert isinstance(STRUCTURAL_FALLBACK_POLICY, FallbackPolicy)
        assert STRUCTURAL_FALLBACK_POLICY.allow_text_only is True
        assert STRUCTURAL_FALLBACK_POLICY.allow_tag_only is True
        assert STRUCTURAL_FALLBACK_POLICY.allow_neutral_fallback is True
        assert STRUCTURAL_FALLBACK_POLICY.primary_only_for_tag_fallback is True


class TestReturnTypesAndEdgeCases:
    """Проверяем корректность возвращаемых типов после Шага 5 (runtime‑защита)."""

    def test_select_ranked_returns_list_when_return_meta_false(self) -> None:
        entries = [
            make_rule_entry(
                wrong="ихний",
                correct="их",
                rule="просторечие",
                tags=["grammar"],
            )
        ]
        params = SelectionParams(
            scorer=score_rule_entry,
            return_meta=False,
        )
        result = _select_ranked_entries(
            entries=entries,
            normalized_text="ихний",
            wanted_tags=["grammar"],
            limit=1,
            params=params,
        )
        assert isinstance(result, list)
        assert len(result) == 1

    def test_select_ranked_returns_tuple_when_return_meta_true(self) -> None:
        entries = [
            make_rule_entry(
                wrong="ихний",
                correct="их",
                rule="просторечие",
                tags=["grammar"],
            )
        ]
        params = SelectionParams(
            scorer=score_rule_entry,
            return_meta=True,
        )
        result = _select_ranked_entries(
            entries=entries,
            normalized_text="ихний",
            wanted_tags=["grammar"],
            limit=1,
            params=params,
        )
        assert isinstance(result, tuple)
        assert len(result) == 3
        entries_list, stage, dropped = result
        assert isinstance(entries_list, list)
        assert isinstance(stage, FallbackStage)
        assert isinstance(dropped, int)

    def test_select_ranked_empty_entries_with_return_meta(self) -> None:
        params = SelectionParams(
            scorer=score_rule_entry,
            return_meta=True,
        )
        result = _select_ranked_entries(
            entries=[],
            normalized_text="",
            wanted_tags=["grammar"],
            limit=1,
            params=params,
        )
        assert isinstance(result, tuple)
        assert len(result) == 3
        entries_list, stage, dropped = result
        assert entries_list == []
        assert stage == FallbackStage.EMPTY
        assert dropped == 0

    def test_select_ranked_empty_entries_without_meta(self) -> None:
        params = SelectionParams(
            scorer=score_rule_entry,
            return_meta=False,
        )
        result = _select_ranked_entries(
            entries=[],
            normalized_text="",
            wanted_tags=["grammar"],
            limit=1,
            params=params,
        )
        assert isinstance(result, list)
        assert result == []

    def test_select_grammar_rules_returns_list_by_default(self) -> None:
        kb = SimpleNamespace(
            grammar_errors=[
                make_rule_entry(
                    wrong="ихний",
                    correct="их",
                    rule="просторечие",
                    tags=["grammar"],
                )
            ]
        )
        result = select_grammar_rules(
            kb=kb,
            text="ихний",
            tags=["grammar"],
            limit=1,
            return_meta=False,
        )
        assert isinstance(result, list)

    def test_select_grammar_rules_returns_tuple_when_meta_requested(self) -> None:
        kb = SimpleNamespace(
            grammar_errors=[
                make_rule_entry(
                    wrong="ихний",
                    correct="их",
                    rule="просторечие",
                    tags=["grammar"],
                )
            ]
        )
        result = select_grammar_rules(
            kb=kb,
            text="ихний",
            tags=["grammar"],
            limit=1,
            return_meta=True,
        )
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_ensure_return_type_raises_on_mismatch(self) -> None:
        """Проверяем, что внутренняя защита срабатывает при неверном типе."""
        from src.knowledge_retrieval import _ensure_return_type

        with pytest.raises(TypeError, match="должен возвращать tuple"):
            _ensure_return_type([], return_meta=True)  # type: ignore

        with pytest.raises(TypeError, match="должен возвращать list"):
            _ensure_return_type(([], FallbackStage.EMPTY, 0), return_meta=False)  # type: ignore


# ============================================================================
# NEW: Тесты для пилотного реорганизации (case_study)
# ============================================================================


def test_retrieval_with_case_study_overlay():
    """Проверяет, что при теге casestudy извлекаются записи из нового файла."""
    from src.prompt_builder import load_knowledge_base

    kb = load_knowledge_base(KB_PATH, active_tags={"casestudy"}, load_all=False)
    block = kb.get("case_study_templates")
    assert block is not None, "Блок case_study_templates не загружен при теге casestudy"
    # Проверяем наличие записи о структуре
    comp = next((r for r in block if r.get("id") == "case_study_composition"), None)
    assert comp is not None, "Запись 'case_study_composition' не найдена"
    # Проверяем наличие записи с тегом results
    results = next((r for r in block if "results" in r.get("tags", [])), None)
    assert results is not None, "Нет записи с тегом 'results'"


def test_retrieval_without_case_study_does_not_load():
    """Без тега casestudy новый файл не должен загружаться."""
    from src.prompt_builder import load_knowledge_base

    kb = load_knowledge_base(KB_PATH, active_tags={"marketing"}, load_all=False)
    assert not kb.get(
        "case_study_templates"
    ), "Блок case_study_templates не должен загружаться без тега casestudy"
    # Жанровые записи кейса не должны протекать и в чужие блоки
    for foreign_block in ("storytelling_frameworks", "marketing_templates"):
        block = kb.get(foreign_block)
        if not block:
            continue
        ids = [rec.get("id") for rec in block if isinstance(rec, dict)]
        assert (
            "case_study_composition" not in ids
        ), f"Запись case_study_composition не должна попадать в {foreign_block}"
    # Если блок отсутствует или пуст, тест также проходит


# ============================================================================
# NEW: Тесты для опционального семантического re-ranking (deep_semantic_search)
# ============================================================================


class TestSemanticRerankOption:
    """Проверяем, что параметр semantic_rerank управляет весом в _semantic_rerank."""

    def test_semantic_rerank_false_passes_weight_zero(self, monkeypatch):
        """При semantic_rerank=False вес должен быть 0.0."""
        kb = SimpleNamespace(
            grammar_errors=[
                make_rule_entry(
                    wrong="ихний",
                    correct="их",
                    rule="просторечие",
                    tags=["grammar"],
                    entry_id="test1",
                )
            ]
        )
        mock_rerank = MagicMock(return_value=[{"id": "test1", "wrong": "ихний"}])
        monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", mock_rerank)

        select_grammar_rules(
            kb=kb,
            text="ихний",
            tags=["grammar"],
            limit=1,
            semantic_rerank=False,
        )

        mock_rerank.assert_called_once()
        args, kwargs = mock_rerank.call_args
        assert (
            kwargs.get("semantic_weight") == 0.0
        ), "semantic_weight должен быть 0.0 при semantic_rerank=False"

    def test_semantic_rerank_true_passes_weight_default(self, monkeypatch):
        """При semantic_rerank=True вес должен быть 0.35."""
        kb = SimpleNamespace(
            grammar_errors=[
                make_rule_entry(
                    wrong="ихний",
                    correct="их",
                    rule="просторечие",
                    tags=["grammar"],
                    entry_id="test2",
                )
            ]
        )
        mock_rerank = MagicMock(return_value=[{"id": "test2", "wrong": "ихний"}])
        monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", mock_rerank)

        select_grammar_rules(
            kb=kb,
            text="ихний",
            tags=["grammar"],
            limit=1,
            semantic_rerank=True,
        )

        mock_rerank.assert_called_once()
        args, kwargs = mock_rerank.call_args
        assert (
            kwargs.get("semantic_weight") == 0.35
        ), "semantic_weight должен быть 0.35 при semantic_rerank=True"

    def test_semantic_rerank_false_with_return_meta(self, monkeypatch):
        """То же самое, но с return_meta=True."""
        kb = SimpleNamespace(
            grammar_errors=[
                make_rule_entry(
                    wrong="ихний",
                    correct="их",
                    rule="просторечие",
                    tags=["grammar"],
                    entry_id="test3",
                )
            ]
        )
        mock_rerank = MagicMock(return_value=[{"id": "test3", "wrong": "ихний"}])
        monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", mock_rerank)

        select_grammar_rules(
            kb=kb,
            text="ихний",
            tags=["grammar"],
            limit=1,
            return_meta=True,
            semantic_rerank=False,
        )

        mock_rerank.assert_called_once()
        args, kwargs = mock_rerank.call_args
        assert kwargs.get("semantic_weight") == 0.0

    def test_semantic_rerank_true_with_return_meta(self, monkeypatch):
        kb = SimpleNamespace(
            grammar_errors=[
                make_rule_entry(
                    wrong="ихний",
                    correct="их",
                    rule="просторечие",
                    tags=["grammar"],
                    entry_id="test4",
                )
            ]
        )
        mock_rerank = MagicMock(return_value=[{"id": "test4", "wrong": "ихний"}])
        monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", mock_rerank)

        select_grammar_rules(
            kb=kb,
            text="ихний",
            tags=["grammar"],
            limit=1,
            return_meta=True,
            semantic_rerank=True,
        )

        mock_rerank.assert_called_once()
        args, kwargs = mock_rerank.call_args
        assert kwargs.get("semantic_weight") == 0.35

    def test_semantic_rerank_works_with_style_issues(self, monkeypatch):
        """Проверяем, что параметр работает и для select_style_issues."""
        from src.knowledge_retrieval import select_style_issues

        kb = SimpleNamespace(
            stylistic_issues=[
                make_rule_entry(
                    wrong="очень очень",
                    correct="весьма",
                    rule="избегайте повторов",
                    tags=["style"],
                    entry_id="style_test",
                )
            ]
        )
        mock_rerank = MagicMock(return_value=[{"id": "style_test"}])
        monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", mock_rerank)

        select_style_issues(
            kb=kb,
            text="очень очень интересно",
            tags=["style"],
            limit=1,
            semantic_rerank=False,
        )

        mock_rerank.assert_called_once()
        args, kwargs = mock_rerank.call_args
        assert kwargs.get("semantic_weight") == 0.0

    def test_semantic_rerank_works_with_logic_issues(self, monkeypatch):
        """Проверяем, что параметр работает и для select_logic_issues."""
        from src.knowledge_retrieval import select_logic_issues

        kb = SimpleNamespace(
            logic_issues=[
                make_rule_entry(
                    wrong="это утверждение неверно",
                    correct="это утверждение может быть ошибочным",
                    rule="избегайте категоричности",
                    tags=["logic"],
                    entry_id="logic_test",
                )
            ]
        )
        mock_rerank = MagicMock(return_value=[{"id": "logic_test"}])
        monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", mock_rerank)

        select_logic_issues(
            kb=kb,
            text="это утверждение неверно",
            tags=["logic"],
            limit=1,
            semantic_rerank=True,
        )

        mock_rerank.assert_called_once()
        args, kwargs = mock_rerank.call_args
        assert kwargs.get("semantic_weight") == 0.35

    def test_semantic_rerank_not_passed_to_structural(self):
        """Структурные вызовы не принимают semantic_rerank, поэтому проверяем, что ошибки нет."""
        entries = [
            make_structural_entry(
                name="Тестовая структура",
                description="Описание",
                tags=["test"],
                entry_id="struct",
            )
        ]
        result = select_structural_by_tags_or_all(
            entries=entries,
            tags=["test"],
            limit=1,
        )
        assert len(result) == 1


class TestRetrievalResultContract:
    """Contract tests for RetrievalResult (iteration 6, roadmap).

    The class must stay a tuple subclass with named fields so that
    both positional unpacking and attribute access work.
    """

    def test_is_tuple_subclass(self) -> None:
        r = RetrievalResult([], FallbackStage.EMPTY, 0)
        assert isinstance(r, tuple)
        assert isinstance(r, RetrievalResult)

    def test_named_fields_match_positional(self) -> None:
        entries = [{"id": "x"}]
        r = RetrievalResult(entries, FallbackStage.STRONG, 2)
        assert r.entries == entries
        assert r.stage is FallbackStage.STRONG
        assert r.dropped_count == 2
        assert r[0] == entries
        assert r[1] is FallbackStage.STRONG
        assert r[2] == 2

    def test_equality_with_plain_tuple(self) -> None:
        r = RetrievalResult([], FallbackStage.EMPTY, 0)
        assert r == ([], FallbackStage.EMPTY, 0)

    def test_select_grammar_rules_returns_retrieval_result_when_meta(self) -> None:
        kb = SimpleNamespace(
            grammar_errors=[
                make_rule_entry(
                    wrong="alpha",
                    correct="beta",
                    rule="gamma",
                    tags=["grammar"],
                )
            ]
        )
        result = select_grammar_rules(
            kb=kb,
            text="alpha",
            tags=["grammar"],
            limit=1,
            return_meta=True,
        )
        assert isinstance(result, RetrievalResult)
        assert isinstance(result.entries, list)
        assert isinstance(result.stage, FallbackStage)
        assert isinstance(result.dropped_count, int)

    def test_select_ranked_returns_retrieval_result_when_meta(self) -> None:
        entries = [
            make_rule_entry(
                wrong="alpha",
                correct="beta",
                rule="gamma",
                tags=["grammar"],
            )
        ]
        params = SelectionParams(
            scorer=score_rule_entry,
            return_meta=True,
        )
        result = _select_ranked_entries(
            entries=entries,
            normalized_text="alpha",
            wanted_tags=["grammar"],
            limit=1,
            params=params,
        )
        assert isinstance(result, RetrievalResult)


# ---------------------------------------------------------------------------
# Характеристические тесты для score_structural_entry (итерация 13)
# ---------------------------------------------------------------------------


def test_score_structural_entry_name_exact_match() -> None:
    """Точное совпадение текста с name даёт name_exact_match + теги."""
    entry: dict = {
        "name": "Использование активного залога",
        "description": "Другое описание",
        "rule": "Другое правило",
        "tags": ["style"],
    }
    score, neg_idx = score_structural_entry(
        entry,
        "использование активного залога",
        {"style"},
        3,
    )
    expected = (
        get_scoring_weight("name_exact_match")
        + get_scoring_weight("tag_primary")
        + get_scoring_weight("tag_primary_bonus")
    )
    assert score == expected
    assert neg_idx == -3


def test_score_structural_entry_partial_match_via_rule() -> None:
    """Совпадение с rule (не с name) даёт partial_text_match + теги."""
    entry: dict = {
        "name": "Другое имя",
        "description": "Другое описание",
        "rule": "Избегайте пассивного залога",
        "tags": ["style"],
    }
    score, neg_idx = score_structural_entry(
        entry,
        "избегайте пассивного залога",
        {"style"},
        5,
    )
    expected = (
        get_scoring_weight("partial_text_match")
        + get_scoring_weight("tag_primary")
        + get_scoring_weight("tag_primary_bonus")
    )
    assert score == expected
    assert neg_idx == -5


def test_score_structural_entry_name_as_list_is_ignored() -> None:
    """name списком не считается паттерном — score остаётся нулевым."""
    entry: dict = {
        "name": ["УникальноеИмя1", "УникальноеИмя2"],
        "description": "УникальноеОписаниеXYZ",
        "rule": "УникальноеПравилоABC",
        "tags": [],
    }
    score, neg_idx = score_structural_entry(
        entry,
        "уникальноеимя1",
        set(),
        7,
    )
    assert score == 0
    assert neg_idx == -7


@pytest.mark.parametrize(
    "when_to_use, text_to_match, should_match",
    [
        ("Для новостных текстов", "для новостных текстов", True),
        (["Для блогов", "Для статей"], "для статей", True),
        (["Для блогов", "Для статей"], "для новостей", False),
        (["Для блогов", 42, None], "для блогов", True),
    ],
    ids=["str-match", "list-one-match", "list-none-match", "list-mixed"],
)
def test_score_structural_entry_when_to_use(
    when_to_use: object, text_to_match: str, should_match: bool
) -> None:
    """when_to_use как str или list — все варианты обрабатываются."""
    entry: dict = {
        "name": "Не совпадает",
        "description": "Тоже не совпадает",
        "rule": "И это не совпадает",
        "when_to_use": when_to_use,
        "tags": [],
    }
    score, _ = score_structural_entry(entry, text_to_match, set(), 0)
    if should_match:
        assert score == get_scoring_weight("partial_text_match")
    else:
        assert score == 0


@pytest.mark.parametrize(
    "container_key, container_value, text, expected_positive",
    [
        ("steps", [{"name": "Шаг номер один"}], "шаг номер один", True),
        ("sections", [{"description": "Описание секции"}], "описание секции", True),
        (
            "steps",
            ["string", 42, None, {"name": "Рабочий шаг"}],
            "рабочий шаг",
            True,
        ),
        ("steps", [{"other": "поле"}], "поле", False),
    ],
    ids=[
        "steps-name",
        "sections-description",
        "steps-non-dict-skipped",
        "steps-no-name",
    ],
)
def test_score_structural_entry_containers(
    container_key: str, container_value: object, text: str, expected_positive: bool
) -> None:
    """steps и sections: dict-шаги обрабатываются, не-dict пропускаются."""
    entry: dict = {
        "name": "Не совпадает",
        "description": "Тоже нет",
        "rule": "И это нет",
        "tags": [],
    }
    entry[container_key] = container_value
    score, _ = score_structural_entry(entry, text, set(), 0)
    if expected_positive:
        assert score == get_scoring_weight("partial_text_match")
    else:
        assert score == 0


def test_score_structural_entry_empty_entry_returns_zero() -> None:
    """Пустая запись: нет паттернов, нет тегов — score 0."""
    score, neg_idx = score_structural_entry({}, "любой текст", set(), 2)
    assert score == 0
    assert neg_idx == -2


# ---------------------------------------------------------------------------
# Характеристические тесты для select_entries_with_meta (итерация 14)
# ---------------------------------------------------------------------------


def test_select_entries_with_meta_always_returns_retrieval_result() -> None:
    """С params=None новый API возвращает RetrievalResult, не list."""
    kb = SimpleNamespace(
        grammar_errors=[
            {"wrong": "тест", "name": "Тест", "tags": ["grammar"]},
        ],
    )
    result = select_entries_with_meta(
        kb_or_entries=kb,
        text="тест",
        tags={"grammar"},
        category="grammar",
        params=None,
    )
    assert isinstance(result, RetrievalResult)
    assert isinstance(result.entries, list)
    assert isinstance(result.stage, FallbackStage)
    assert isinstance(result.dropped_count, int)


def test_select_entries_with_meta_forces_return_meta_true() -> None:
    """Даже при params.return_meta=False новый API возвращает RetrievalResult."""
    kb = SimpleNamespace(
        grammar_errors=[
            {"wrong": "тест", "name": "Тест", "tags": ["grammar"]},
        ],
    )
    params = SelectionParams(
        scorer=score_rule_entry,
        return_meta=False,
    )
    result = select_entries_with_meta(
        kb_or_entries=kb,
        text="тест",
        tags={"grammar"},
        category="grammar",
        params=params,
    )
    assert isinstance(result, RetrievalResult)


def test_select_entries_with_meta_equals_select_entries_return_meta_true() -> None:
    """Новый API даёт тот же результат, что старый с return_meta=True."""
    kb = SimpleNamespace(
        grammar_errors=[
            {"wrong": "тест", "name": "Тест", "tags": ["grammar"]},
            {"wrong": "проверка", "name": "Проверка", "tags": ["grammar"]},
        ],
    )
    old_result = select_entries(
        kb_or_entries=kb,
        text="тест проверка",
        tags={"grammar"},
        category="grammar",
        return_meta=True,
    )
    new_result = select_entries_with_meta(
        kb_or_entries=kb,
        text="тест проверка",
        tags={"grammar"},
        category="grammar",
    )
    assert isinstance(old_result, RetrievalResult)
    assert isinstance(new_result, RetrievalResult)
    assert old_result.entries == new_result.entries
    assert old_result.stage == new_result.stage
    assert old_result.dropped_count == new_result.dropped_count


# ---------------------------------------------------------------------------
# T1-T5: регрессионные тесты для карты «границы knowledge_retrieval» (И1)
# ---------------------------------------------------------------------------


def test_structural_selection_ignores_literal_text_and_never_calls_semantic(monkeypatch):
    a = make_structural_entry(
        name="Композиция A", description="d", when_to_use=["x"], tags=["blog"], entry_id="a"
    )
    b = make_structural_entry(
        name="Композиция B", description="d", when_to_use=["x"], tags=["blog"], entry_id="b"
    )
    entries = [a, b]
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return args[0]

    monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", fake)

    r1 = select_entries_with_meta(
        kb_or_entries=entries,
        text="Композиция B",
        tags=["blog"],
        category="structural",
        limit=2,
        semantic_rerank=True,
    )
    r2 = select_entries_with_meta(
        kb_or_entries=entries,
        text="совсем другой текст",
        tags=["blog"],
        category="structural",
        limit=2,
        semantic_rerank=True,
    )
    assert calls == []
    assert [e["id"] for e in r1.entries] == ["a", "b"]
    assert [e["id"] for e in r2.entries] == ["a", "b"]
    assert r1.stage == FallbackStage.STRONG
    assert r2.stage == FallbackStage.STRONG


def test_budget_skips_too_long_first_entry_and_takes_short_next_same_stage():
    big = make_rule_entry(wrong="a", correct="b", rule="ж" * 200, tags=["grammar"], entry_id="big")
    small = make_rule_entry(wrong="в", correct="г", rule="", tags=["grammar"], entry_id="small")
    kb = SimpleNamespace(grammar_errors=[big, small])

    no_budget = select_entries_with_meta(
        kb_or_entries=kb, text="zzz", tags=["grammar"], category="grammar", limit=1
    )
    assert [e["id"] for e in no_budget.entries] == ["big"]

    with_budget = select_entries_with_meta(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        limit=1,
        char_budget=50,
    )
    assert [e["id"] for e in with_budget.entries] == ["small"]
    assert with_budget.stage == FallbackStage.STRONG
    assert with_budget.dropped_count == 1


def test_all_strong_entries_too_long_returns_empty_strong_with_dropped_count():
    strong = make_structural_entry(
        name="Сильная", description="д" * 200, when_to_use=["x"], tags=["blog"], entry_id="strong"
    )
    neutral = make_structural_entry(
        name="Нейтральный",
        description="кратко",
        when_to_use=["x"],
        tags=["neutral", "editing"],
        entry_id="neutral",
    )
    res = select_entries_with_meta(
        kb_or_entries=[strong, neutral],
        text="",
        tags=["blog"],
        category="structural",
        limit=1,
        char_budget=100,
    )
    assert res.entries == []
    assert res.stage == FallbackStage.STRONG
    assert res.dropped_count == 1

    control = select_entries_with_meta(
        kb_or_entries=[neutral],
        text="",
        tags=["blog"],
        category="structural",
        limit=1,
        char_budget=100,
    )
    assert [e["id"] for e in control.entries] == ["neutral"]


@pytest.mark.parametrize("category", ["grammar", "style", "logic", "structural"])
def test_select_entries_with_meta_matches_legacy_paths_for_all_categories(category):
    if category == "structural":
        kb = [
            make_structural_entry(
                name="A", description="d", when_to_use=["x"], tags=["blog"], entry_id="a"
            ),
            make_structural_entry(
                name="B", description="d", when_to_use=["x"], tags=["blog"], entry_id="b"
            ),
        ]
        tags = ["blog"]
        text = "A"
    else:
        attr = {
            "grammar": "grammar_errors",
            "style": "stylistic_issues",
            "logic": "logic_issues",
        }[category]
        kb = SimpleNamespace(
            **{
                attr: [
                    make_rule_entry(
                        wrong="ихний", correct="их", rule="r", tags=[category], entry_id="e1"
                    ),
                    make_rule_entry(
                        wrong="ложить", correct="класть", rule="r2", tags=[category], entry_id="e2"
                    ),
                ]
            }
        )
        tags = [category]
        text = "ихний"

    legacy_meta = select_entries(
        kb_or_entries=kb, text=text, tags=tags, category=category, return_meta=True
    )
    new_meta = select_entries_with_meta(kb_or_entries=kb, text=text, tags=tags, category=category)
    legacy_list = select_entries(
        kb_or_entries=kb, text=text, tags=tags, category=category, return_meta=False
    )
    assert isinstance(legacy_meta, RetrievalResult)
    assert isinstance(new_meta, RetrievalResult)
    assert legacy_meta == new_meta
    assert legacy_list == new_meta.entries


def test_early_empty_matches_between_paths():
    kb = SimpleNamespace(grammar_errors=[])
    legacy_meta = select_entries(
        kb_or_entries=kb, text="x", tags=["grammar"], category="grammar", return_meta=True
    )
    new_meta = select_entries_with_meta(
        kb_or_entries=kb, text="x", tags=["grammar"], category="grammar"
    )
    legacy_list = select_entries(
        kb_or_entries=kb, text="x", tags=["grammar"], category="grammar", return_meta=False
    )
    assert legacy_meta == new_meta
    assert legacy_meta.stage == FallbackStage.EMPTY
    assert legacy_list == []


def test_truncation_matches_between_paths():
    big = make_rule_entry(wrong="a", correct="b", rule="ж" * 200, tags=["grammar"], entry_id="big")
    small = make_rule_entry(wrong="в", correct="г", rule="", tags=["grammar"], entry_id="small")
    kb = SimpleNamespace(grammar_errors=[big, small])
    legacy_meta = select_entries(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        limit=1,
        char_budget=50,
        return_meta=True,
    )
    new_meta = select_entries_with_meta(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        limit=1,
        char_budget=50,
    )
    assert legacy_meta == new_meta
    assert new_meta.dropped_count == 1


@pytest.mark.parametrize("form", ["list", "meta", "with_meta"])
def test_semantic_rerank_double_called_once_with_service_and_text(form, monkeypatch):
    calls = []

    def fake(entries, text, *, semantic_weight, service):
        calls.append((list(entries), text, semantic_weight, service))
        return list(reversed(entries))

    monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", fake)
    kb = SimpleNamespace(
        grammar_errors=[
            make_rule_entry(wrong="ихний", correct="их", rule="r", tags=["grammar"], entry_id="e1"),
            make_rule_entry(
                wrong="ложить", correct="класть", rule="r2", tags=["grammar"], entry_id="e2"
            ),
        ]
    )
    sentinel = object()

    if form == "list":
        res = select_entries(
            kb_or_entries=kb,
            text="ихний",
            tags=["grammar"],
            category="grammar",
            return_meta=False,
            semantic_rerank=True,
            semantic_index_service=sentinel,
        )
        result_entries = res
    elif form == "meta":
        res = select_entries(
            kb_or_entries=kb,
            text="ихний",
            tags=["grammar"],
            category="grammar",
            return_meta=True,
            semantic_rerank=True,
            semantic_index_service=sentinel,
        )
        result_entries = res.entries
    else:
        res = select_entries_with_meta(
            kb_or_entries=kb,
            text="ихний",
            tags=["grammar"],
            category="grammar",
            semantic_rerank=True,
            semantic_index_service=sentinel,
        )
        result_entries = res.entries

    assert len(calls) == 1
    entries_arg, text_arg, weight, service = calls[0]
    assert text_arg == "ихний"
    assert weight == pytest.approx(0.35)
    assert service is sentinel
    assert [e["id"] for e in result_entries] == ["e2", "e1"]
    if form == "list":
        assert isinstance(res, list)
    else:
        assert res.stage == FallbackStage.STRONG
        assert res.dropped_count == 0


def test_params_char_budget_wins_over_external():
    kb = SimpleNamespace(
        grammar_errors=[
            make_rule_entry(wrong="aaa", correct="bbb", rule="", tags=["grammar"], entry_id="e1"),
            make_rule_entry(wrong="ccc", correct="ddd", rule="", tags=["grammar"], entry_id="e2"),
        ]
    )
    params = SelectionParams(scorer=score_rule_entry, min_score=1, char_budget=1000)
    res = select_entries_with_meta(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        params=params,
        char_budget=8,
    )
    assert [e["id"] for e in res.entries] == ["e1", "e2"]
    assert res.dropped_count == 0


def test_params_candidate_limit_wins_over_external():
    entries = [
        make_rule_entry(wrong=f"w{i}", correct="c", rule="", tags=["grammar"], entry_id=f"e{i}")
        for i in range(3)
    ]
    kb = SimpleNamespace(grammar_errors=entries)
    params = SelectionParams(scorer=score_rule_entry, min_score=1, candidate_limit=1)
    res = select_entries_with_meta(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        params=params,
        candidate_limit=10,
    )
    assert [e["id"] for e in res.entries] == ["e0"]


def test_params_min_score_wins_over_external():
    kb = SimpleNamespace(
        grammar_errors=[
            make_rule_entry(wrong="aaa", correct="bbb", rule="", tags=["grammar"], entry_id="e1"),
            make_rule_entry(wrong="ccc", correct="ddd", rule="", tags=["grammar"], entry_id="e2"),
        ]
    )
    params = SelectionParams(scorer=score_rule_entry, min_score=10**9)
    res = select_entries_with_meta(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        params=params,
        min_score=1,
    )
    assert res.stage == FallbackStage.TAG_ONLY
    assert len(res.entries) == 2


def test_params_semantic_rerank_wins_over_external(monkeypatch):
    calls = []

    def fake(entries, text, *, semantic_weight, service):
        calls.append(semantic_weight)
        return list(entries)

    monkeypatch.setattr("src.knowledge_retrieval._semantic_rerank", fake)
    kb = SimpleNamespace(
        grammar_errors=[
            make_rule_entry(wrong="aaa", correct="bbb", rule="", tags=["grammar"], entry_id="e1")
        ]
    )
    params = SelectionParams(scorer=score_rule_entry, min_score=1, semantic_rerank=True)
    select_entries_with_meta(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        params=params,
        semantic_rerank=False,
    )
    assert len(calls) == 1
    assert calls[0] == pytest.approx(0.35)


def test_external_limit_shape_and_params_immutable():
    entries = [
        make_rule_entry(wrong=f"w{i}", correct="c", rule="", tags=["grammar"], entry_id=f"e{i}")
        for i in range(3)
    ]
    kb = SimpleNamespace(grammar_errors=entries)
    params = SelectionParams(scorer=score_rule_entry, min_score=1)
    res_list = select_entries(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        params=params,
        limit=1,
        return_meta=False,
    )
    assert isinstance(res_list, list)
    assert len(res_list) == 1
    assert params.return_meta is False

    params_true = SelectionParams(scorer=score_rule_entry, min_score=1, return_meta=True)
    res_list2 = select_entries(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        params=params_true,
        limit=2,
        return_meta=False,
    )
    assert isinstance(res_list2, list)
    assert len(res_list2) == 2
    assert params_true.return_meta is True

    res_meta = select_entries(
        kb_or_entries=kb,
        text="zzz",
        tags=["grammar"],
        category="grammar",
        params=params,
        return_meta=True,
    )
    assert isinstance(res_meta, RetrievalResult)
