from unittest.mock import AsyncMock, Mock

import pytest

from app.schemas.benchmark import BenchmarkQuery
from app.schemas.llm import LLMResponse
from app.services.benchmark_runner import BenchmarkRunner

QUERY = BenchmarkQuery(
    id="simple_001",
    category="simple",
    prompt="What is an API?",
    evaluation_criteria=["Explains the concept correctly"],
)

class RateLimitError(Exception):
    pass


def make_runner(service: AsyncMock) -> BenchmarkRunner:
    return BenchmarkRunner(
        Mock(return_value=service),
        retry_delays=(0.0, 0.0),
    )


@pytest.mark.asyncio
async def test_rate_limit_is_retried_then_succeeds():
    service = AsyncMock()
    service.generate.side_effect = [
        RateLimitError("429 quota exceeded"),
        LLMResponse(text="ok", model="m", provider="p"),
    ]

    result = await make_runner(service).run_query(QUERY, "m")

    assert result.success is True
    assert service.generate.await_count == 2


@pytest.mark.asyncio
async def test_rate_limit_gives_up_after_all_retries():
    service = AsyncMock()
    service.generate.side_effect = RateLimitError("429 quota exceeded")

    result = await make_runner(service).run_query(QUERY, "m")

    assert result.success is False
    assert service.generate.await_count == 3


@pytest.mark.asyncio
async def test_other_errors_are_not_retried():
    service = AsyncMock()
    service.generate.side_effect = RuntimeError("Provider unavailable")

    result = await make_runner(service).run_query(QUERY, "m")

    assert result.success is False
    assert service.generate.await_count == 1