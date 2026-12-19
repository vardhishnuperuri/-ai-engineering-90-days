"""Retry scheduling with injectable time and randomness."""
import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass
class Timing:
    clock: Callable[[], float] = time.monotonic
    wall: Callable[[], float] = time.time
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    jitter: Callable[[], float] = random.random


def backoff(attempt: int, hint: float, jitter: float) -> float:
    """Equal jitter in the upper half of a 1, 2, 4, 8 second window."""
    window = min(8, 2 ** (attempt - 1))
    return max(hint, window * (1 + jitter) / 2)
