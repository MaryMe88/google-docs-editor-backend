"""Прикладные ошибки сервисного слоя.

Не зависят от HTTP/FastAPI — могут использоваться вне веб-слоя.
"""

from __future__ import annotations


class InvalidLLMOutputError(Exception):
    """Ошибка: LLM вернула ответ, не прошедший output guard."""

    def __init__(self, reasons: list[str]) -> None:
        """Инициализирует ошибку.

        Args:
            reasons: Список причин отклонения ответа.
        """
        self.reasons = reasons
        super().__init__(f"Invalid LLM output: {reasons}")
