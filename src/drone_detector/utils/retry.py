"""Retry utilities for resilient 24/7 operation.

Implements exponential backoff with jitter for camera reconnection
and API calls. Never blocks the event loop.
"""

from __future__ import annotations

import asyncio
import functools
import random
import time
from collections.abc import Callable
from typing import Any, TypeVar

import structlog

logger = structlog.get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def retry_sync(
    max_attempts: int = 5,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
    jitter: bool = True,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[F], F]:
    """Decorator: retry a synchronous function with exponential backoff.

    Args:
        max_attempts: Maximum number of attempts (0 = infinite).
        initial_delay: Initial delay in seconds between retries.
        max_delay: Maximum delay between retries.
        backoff_factor: Multiplier applied to delay after each failure.
        jitter: Add random jitter to avoid thundering herd.
        exceptions: Tuple of exception types to catch and retry.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            delay = initial_delay
            attempt = 0
            while True:
                attempt += 1
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if max_attempts > 0 and attempt >= max_attempts:
                        logger.error(
                            "Max retry attempts reached",
                            function=func.__name__,
                            attempt=attempt,
                            error=str(exc),
                        )
                        raise
                    sleep_time = delay
                    if jitter:
                        sleep_time = delay * (0.5 + random.random())
                    logger.warning(
                        "Retrying after error",
                        function=func.__name__,
                        attempt=attempt,
                        delay_seconds=round(sleep_time, 2),
                        error=str(exc),
                    )
                    time.sleep(min(sleep_time, max_delay))
                    delay = min(delay * backoff_factor, max_delay)

        return wrapper  # type: ignore[return-value]

    return decorator


async def retry_async(
    coro_func: Callable[..., Any],
    *args: Any,
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    backoff_factor: float = 2.0,
    jitter: bool = True,
    exceptions: tuple[type[Exception], ...] = (Exception,),
    **kwargs: Any,
) -> Any:
    """Retry an async coroutine function with exponential backoff.

    Args:
        coro_func: Async function to call.
        *args: Positional arguments for coro_func.
        max_attempts: Maximum number of attempts.
        initial_delay: Initial delay in seconds.
        max_delay: Maximum delay between retries.
        backoff_factor: Backoff multiplier.
        jitter: Add random jitter.
        exceptions: Exception types to retry on.
        **kwargs: Keyword arguments for coro_func.

    Returns:
        Result from coro_func on success.

    Raises:
        Last exception if all attempts fail.
    """
    delay = initial_delay
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            return await coro_func(*args, **kwargs)
        except exceptions as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            sleep_time = delay
            if jitter:
                sleep_time = delay * (0.5 + random.random())
            sleep_time = min(sleep_time, max_delay)
            logger.warning(
                "Async retry after error",
                function=coro_func.__name__,
                attempt=attempt,
                delay_seconds=round(sleep_time, 2),
                error=str(exc),
            )
            await asyncio.sleep(sleep_time)
            delay = min(delay * backoff_factor, max_delay)

    raise last_exc or RuntimeError("Retry failed with no exception")
