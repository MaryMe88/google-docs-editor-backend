"""tests/test_prompt_builder_concurrency.py

Параллельные запросы через реальный PromptBuilder: результаты не смешиваются.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.prompt_builder import BuildOptions, BuildRequest, PromptBuilder
from src.semantic_index import SemanticIndexService

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _normalize_prompt(prompt: str) -> str:
    return re.sub(
        r"(<<<[A-Z_]+_)[0-9a-f]{8}(_(?:START|END)>>>)",
        r"\1TOKEN\2",
        prompt,
    )


def _request(
    text: str,
    *,
    domain: str = "blog",
    intent: str | None = None,
    include_knowledge: bool = False,
    include_few_shot: bool = False,
    deep_semantic_search: bool = False,
    semantic_index_service: SemanticIndexService | None = None,
) -> BuildRequest:
    return BuildRequest(
        text=text,
        domain=domain,
        intent=intent,
        options=BuildOptions(
            include_knowledge=include_knowledge,
            include_few_shot=include_few_shot,
            include_retrieval_meta=True,
            few_shot_seed=42,
            deep_semantic_search=deep_semantic_search,
            semantic_index_service=semantic_index_service,
        ),
    )


def _parallel_run(
    builder: PromptBuilder,
    requests: list[BuildRequest],
) -> list:
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        futures = [pool.submit(builder.build_prompt, req) for req in requests]
        return [f.result(timeout=60.0) for f in futures]


def test_parallel_distinct_requests_do_not_mix(builder: PromptBuilder) -> None:
    requests = [
        _request("Первый текст для блога", domain="blog", include_knowledge=True),
        _request(
            "Второй текст для художественной литературы",
            domain="fiction",
            include_knowledge=False,
        ),
        _request("Третий текст для блога", domain="blog", include_knowledge=True),
        _request(
            "Четвёртый текст для художественной литературы",
            domain="fiction",
            include_knowledge=False,
        ),
    ]

    sequential = [builder.build_prompt(req) for req in requests]
    parallel = _parallel_run(builder, requests)

    for req, seq, par in zip(requests, sequential, parallel):
        assert _normalize_prompt(seq.prompt) == _normalize_prompt(par.prompt), (
            f"Промпт запроса {req.text!r} различается "
            "между последовательным и параллельным запуском"
        )
        assert (
            seq.retrieval_meta == par.retrieval_meta
        ), f"retrieval_meta для {req.text!r} различается"
        assert req.text in par.prompt, f"Промпт не содержит свой исходный текст {req.text!r}"

    assert (
        sequential[0].prompt != sequential[1].prompt
    ), "Домены blog и fiction должны давать разные промпты"


def test_parallel_identical_requests_on_cold_cache() -> None:
    baseline_builder = PromptBuilder()
    baseline_req = _request("Одинаковый текст", domain="blog", include_knowledge=False)
    baseline = baseline_builder.build_prompt(baseline_req)

    cold_builder = PromptBuilder()
    requests = [
        _request("Одинаковый текст", domain="blog", include_knowledge=False) for _ in range(4)
    ]

    import src.prompt_builder.builder as builder_mod

    original_load_domain_config = builder_mod.load_domain_config
    load_calls: list[int] = []

    def counting_loader(*args, **kwargs):
        load_calls.append(1)
        return original_load_domain_config(*args, **kwargs)

    with patch.object(builder_mod, "load_domain_config", side_effect=counting_loader):
        parallel = _parallel_run(cold_builder, requests)

    print(f"OBSERVATION: load_domain_config calls: {len(load_calls)}")

    for par in parallel:
        assert _normalize_prompt(par.prompt) == _normalize_prompt(
            baseline.prompt
        ), "Промпт параллельного запроса на холодном кэше не совпадает с эталоном"


def test_parallel_invalid_domain_does_not_affect_valid(
    builder: PromptBuilder,
) -> None:
    invalid_req = _request(
        "Текст с невалидным доменом",
        domain="nonexistent_domain_xyz_999",
        include_knowledge=False,
    )
    valid_req = _request(
        "Текст с валидным доменом",
        domain="blog",
        include_knowledge=False,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_invalid = pool.submit(builder.build_prompt, invalid_req)
        f_valid = pool.submit(builder.build_prompt, valid_req)

        with pytest.raises(ValueError):
            f_invalid.result(timeout=30.0)

        valid_result = f_valid.result(timeout=30.0)
        assert valid_result.prompt
        assert valid_req.text in valid_result.prompt


def test_parallel_deep_semantic_search_does_not_leak(
    builder: PromptBuilder,
) -> None:
    service = SemanticIndexService()
    service.set_entries(
        [
            {"id": "a1", "name": "Правило грамматики", "tags": ["grammar"]},
            {"id": "a2", "name": "Стилистика", "tags": ["style"]},
        ]
    )

    class MockEncoder:
        def encode(self, texts, **kwargs):
            if isinstance(texts, str):
                texts = [texts]
            return np.zeros((len(texts), 384), dtype=np.float32)

    with patch("src.semantic_index.SemanticIndex._get_model", return_value=MockEncoder()):
        deep_req = _request(
            "Текст с семантическим поиском",
            domain="blog",
            include_knowledge=True,
            deep_semantic_search=True,
            semantic_index_service=service,
        )
        no_deep_req = _request(
            "Текст без семантического поиска",
            domain="blog",
            include_knowledge=True,
            deep_semantic_search=False,
        )

        deep_seq = builder.build_prompt(deep_req)
        no_deep_seq = builder.build_prompt(no_deep_req)

        parallel = _parallel_run(builder, [deep_req, no_deep_req])

        assert _normalize_prompt(parallel[0].prompt) == _normalize_prompt(deep_seq.prompt)
        assert _normalize_prompt(parallel[1].prompt) == _normalize_prompt(no_deep_seq.prompt)
        assert parallel[0].retrieval_meta == deep_seq.retrieval_meta
        assert parallel[1].retrieval_meta == no_deep_seq.retrieval_meta
