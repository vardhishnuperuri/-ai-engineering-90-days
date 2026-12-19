"""A bounded Gemini request with a verified last-attempt fallback."""
import asyncio
from dataclasses import dataclass

from google.genai.client import AsyncClient

from config import Settings
from errors import classify, log_failure
from retry import Timing, backoff


@dataclass(frozen=True)
class Result:
    text: str
    attempts: int
    model: str
    error: str = ""


class ReliableAgent:
    def __init__(self, client: AsyncClient, settings: Settings,
                 timing: Timing | None = None) -> None:
        self.client = client
        self.settings = settings
        self.time = timing or Timing()

    async def ask(self, prompt: str) -> Result:
        cfg = self.settings
        if not prompt.strip():
            return Result("", 0, cfg.model, "empty question")
        deadline = self.time.clock() + cfg.budget
        model = cfg.model
        attempt = 0
        stage = "primary"
        reason = "budget exhausted"
        try:
            # This outer deadline includes backoff and fallback verification.
            async with asyncio.timeout(cfg.budget):
                for number in range(1, cfg.attempts + 1):
                    remaining = deadline - self.time.clock()
                    if remaining <= 0:
                        reason = "budget exhausted"
                        break
                    attempt = number
                    use_backup = bool(cfg.fallback and number == cfg.attempts and number > 1)
                    model = cfg.fallback if use_backup else cfg.model
                    stage = "verify" if use_backup else "primary"
                    try:
                        async with asyncio.timeout(min(cfg.timeout, remaining)):
                            if use_backup:
                                info = await self.client.models.get(model=model)
                                if "generateContent" not in (info.supported_actions or []):
                                    reason = "fallback does not support generation"
                                    break
                                stage = "fallback"
                            response = await self.client.models.generate_content(
                                model=model, contents=prompt
                            )
                            text = (response.text or "").strip()
                        if self.time.clock() >= deadline:
                            reason = "budget exhausted"
                            break
                        if not text:
                            reason = "empty or blocked response"
                            break
                        return Result(text, attempt, model)
                    except Exception as error:
                        failure = classify(error, self.time.wall())
                        reason = failure.reason
                        if not failure.transient or number == cfg.attempts:
                            break
                        delay = backoff(number, failure.retry_after, self.time.jitter())
                        if delay >= deadline - self.time.clock():
                            reason += " (retry exceeds budget)"
                            break
                        log_failure(number, stage, reason, delay)
                        await self.time.sleep(delay)
        except TimeoutError:
            reason = "budget exhausted"
        log_failure(attempt, stage, reason)
        return Result("", attempt, model, reason)
