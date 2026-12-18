"""Static type contract for select_entries overloads (N2).

This module is checked by mypy only, not executed by pytest.
Run: python -m mypy tests/typing/knowledge_retrieval_contract.py
"""

from __future__ import annotations

from typing import Any, Literal, assert_type

from src.knowledge_retrieval import RetrievalResult, select_entries


def _static_contract_check() -> None:
    kb: Any = []
    text = "text"
    tags = ["grammar"]
    category: Literal["grammar"] = "grammar"

    # return_meta=True -> RetrievalResult
    r_true = select_entries(kb, text, tags, category, return_meta=True)
    assert_type(r_true, RetrievalResult)

    # return_meta=False -> list[dict[str, Any]]
    r_false = select_entries(kb, text, tags, category, return_meta=False)
    assert_type(r_false, list[dict[str, Any]])

    # return_meta omitted (default False) -> list[dict[str, Any]]
    r_default = select_entries(kb, text, tags, category)
    assert_type(r_default, list[dict[str, Any]])

    # bool variable -> union
    flag: bool = True
    r_bool = select_entries(kb, text, tags, category, return_meta=flag)
    assert_type(r_bool, list[dict[str, Any]] | RetrievalResult)
