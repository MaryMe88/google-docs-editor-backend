"""
routers.edit

POST /api/edit — основной эндпоинт редактирования текста.

Выделено из src.main в итерации 8 дорожной карты.

NOTE: no `from __future__ import annotations` here. That future
feature turns annotations into strings; FastAPI then tries to
resolve them via get_type_hints on the endpoint object, but the
outer @limiter.limit(...) decorator returns a wrapper whose
__globals__ do not contain the request/response types (EditRequest,
EditResponse). As a result, endpoint registration fails with
NameError: 'EditRequest' is not defined. Do not re-enable the
future import in this module.
"""

import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    status,
)
from pydantic import ValidationError

from src.auth import verify_api_key
from src.contracts import EditRequest, EditResponse
from src.error_mapping import (
    InvalidLLMOutputError,
    _llm_error_to_http_exception,
)
from src.llm_client import LLMError, LLMFallbackError
from src.prompt_builder import PromptBuilder
from src.rate_limit import RATE_LIMIT, limiter
from src.services.edit_service import run_edit_scenario

logger = logging.getLogger(__name__)

router = APIRouter()


def get_prompt_builder(request: Request) -> PromptBuilder:
    """Возвращает PromptBuilder из app.state.

    Raises:
        RuntimeError: PromptBuilder не инициализирован в lifespan.
    """
    prompt_builder = getattr(request.app.state, "prompt_builder", None)
    if prompt_builder is None:
        raise RuntimeError("PromptBuilder is not initialized")
    return prompt_builder


@router.post(
    "/api/edit",
    response_model=EditResponse,
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit(RATE_LIMIT)
async def edit_text(
    request: Request,
    response: Response,
    body: EditRequest,
) -> EditResponse:
    """Обрабатывает POST /api/edit.

    Строит промпт через PromptBuilder, вызывает LLM с fallback по провайдерам,
    возвращает EditResponse. dry_run=True возвращает промпт без вызова LLM.

    Raises:
        HTTPException: 502 при срабатывании output guard; маппинг LLMError
            в 4xx/5xx; 422 при ValidationError; 500 при FileNotFoundError
            и непредвиденных ошибках.
    """
    try:
        prompt_builder = get_prompt_builder(request)
        semantic_index_service = getattr(request.app.state, "semantic_index", None)
        return await run_edit_scenario(
            body=body,
            prompt_builder=prompt_builder,
            semantic_index_service=semantic_index_service,
        )

    except InvalidLLMOutputError as error:
        logger.error("Output guard blocked response: %s", error.reasons)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=("The editor could not produce a valid formatted result. " "Please try again."),
        ) from error
    except LLMError as error:
        if isinstance(error, LLMFallbackError):
            logger.warning(
                "LLMFallbackError: provider=%s kind=%s upstream_status=%s "
                "skipped=%s unknown=%s prompt_length=%d",
                error.provider,
                error.kind,
                error.upstream_status,
                error.skipped_providers,
                error.unknown_providers,
                error.prompt_length,
            )
        else:
            logger.error("LLM error: %s", error, exc_info=True)
        raise _llm_error_to_http_exception(error) from error
    except FileNotFoundError as error:
        logger.error("Config file not found: %s", error, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Service configuration error. Contact support.",
        ) from error
    except HTTPException:
        raise
    except ValidationError as error:
        logger.error("Validation error: %s", error, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=error.errors(),
        ) from error
    except Exception as error:
        logger.error("Unexpected error: %s", error, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error.",
        ) from error
