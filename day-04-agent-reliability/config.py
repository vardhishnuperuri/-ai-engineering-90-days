"""Day 4 settings. Read secrets only for live runs."""
import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google.genai import types

PRIMARY = "gemini-3.5-flash-lite"
FALLBACK = "gemini-3.1-flash-lite"


@dataclass(frozen=True)
class Settings:
    model: str = PRIMARY
    fallback: str = FALLBACK
    attempts: int = 3
    timeout: int = 15
    budget: int = 40

    def __post_init__(self) -> None:
        for name in (self.model, self.fallback or self.model):
            if not re.fullmatch(r"gemini-[a-z0-9.-]+", name):
                raise ValueError("Invalid Gemini model name.")
        if self.model == self.fallback:
            raise ValueError("Choose a different fallback or disable it.")
        if not (1 <= self.attempts <= 10 and self.timeout >= 10 and self.budget > 0):
            raise ValueError("Check attempts, timeout and budget.")

    def http_options(self) -> types.HttpOptions:
        # Gemini expects milliseconds. The application owns all retries.
        return types.HttpOptions(timeout=self.timeout * 1000, retry_options={"attempts": 1})


def load_settings() -> tuple[str, Settings]:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY in the root .env.")
    fallback = os.getenv("DAY04_FALLBACK", FALLBACK).strip()
    return key, Settings(
        model=os.getenv("GEMINI_MODEL", PRIMARY).strip(),
        fallback="" if fallback.lower() == "off" else fallback,
    )
