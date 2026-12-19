"""Offline tests with scripted SDK calls and a virtual clock."""
import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx2
from google.genai.errors import APIError

from agent import ReliableAgent
from config import FALLBACK, PRIMARY, Settings, load_settings
from errors import retry_after
from retry import Timing, backoff


def api(code: int, hint: str = "") -> APIError:
    return APIError(code, {"message": "private"}, response=Mock(headers={"Retry-After": hint}))


class PolicyTests(unittest.TestCase):
    def test_backoff(self) -> None:
        self.assertEqual([backoff(i, 0, 0) for i in range(1, 6)], [0.5, 1, 2, 4, 4])
        self.assertEqual(backoff(2, 0, 1), 2)
        self.assertEqual(backoff(1, 30, 0), 30)

    def test_http_dates(self) -> None:
        self.assertEqual(retry_after("Thu, 01 Jan 1970 00:00:07 GMT", 2), 5)
        for value in ("invalid", "-1", "", "Thu, 01 Jan 1970 00:00:01 GMT"):
            self.assertEqual(retry_after(value, 2), 0)

    def test_sdk_settings(self) -> None:
        options = Settings().http_options()
        self.assertEqual(options.retry_options.attempts, 1)
        self.assertEqual(options.timeout, 15000)

    def test_invalid_settings(self) -> None:
        for options in (dict(attempts=0), dict(timeout=9), dict(budget=0),
                        dict(fallback=PRIMARY), dict(model="")):
            with self.assertRaises(ValueError):
                Settings(**options)

    @patch("config.load_dotenv")
    @patch.dict(os.environ, {}, clear=True)
    def test_environment(self, dotenv: Mock) -> None:
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            load_settings()
        os.environ.update(GEMINI_API_KEY="dummy", DAY04_FALLBACK="off")
        self.assertEqual(load_settings()[1].fallback, "")


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.now = 0.0
        self.client = Mock()
        self.ok = Mock(text="OK")
        self.generate = self.client.models.generate_content = AsyncMock(return_value=self.ok)
        self.get = self.client.models.get = AsyncMock(
            return_value=Mock(supported_actions=["generateContent"])
        )
        self.sleep = AsyncMock(side_effect=self.advance)
        self.timing = Timing(lambda: self.now, lambda: 0, self.sleep, lambda: 0.5)
        self.agent = ReliableAgent(self.client, Settings(), self.timing)
        self.logs = self.enterContext(patch("errors.logger.warning"))

    async def advance(self, seconds: float) -> None:
        self.now += seconds

    async def test_success(self) -> None:
        result = await self.agent.ask("hello")
        self.assertEqual((result.text, result.attempts, result.model), ("OK", 1, PRIMARY))
        self.get.assert_not_awaited()
        self.sleep.assert_not_awaited()

    async def test_empty(self) -> None:
        self.assertEqual((await self.agent.ask(" ")).attempts, 0)
        self.generate.assert_not_awaited()
        self.generate.return_value = Mock(text=None)
        self.assertTrue((await self.agent.ask("q")).error)
        self.sleep.assert_not_awaited()

    async def test_transient_recovery(self) -> None:
        for failure in [TimeoutError(), httpx2.ReadTimeout("private"),
                        *[api(code) for code in (429, 500, 502, 503, 504)]]:
            self.generate.side_effect = [failure, self.ok]
            result = await self.agent.ask("q")
            self.assertEqual((result.text, result.attempts), ("OK", 2))
        self.get.assert_not_awaited()

    async def test_fail_fast(self) -> None:
        for failure in [ValueError("private"), *[api(i) for i in (400, 401, 403, 404, 501)]]:
            self.generate.side_effect = failure
            result = await self.agent.ask("private")
            self.assertEqual(result.attempts, 1)
            self.assertTrue(result.error)
            self.assertNotIn("private", str(result))
        self.sleep.assert_not_awaited()
        self.get.assert_not_awaited()
        self.assertNotIn("private", str(self.logs.call_args_list))
        self.assertEqual(json.loads(self.logs.call_args.args[0])["error"], "HTTP 501")

    async def test_retry_after(self) -> None:
        self.generate.side_effect = [api(429, "5"), self.ok]
        await self.agent.ask("q")
        self.sleep.assert_awaited_once_with(5)

    async def test_no_budget_for_wait(self) -> None:
        self.generate.side_effect = api(429, "40")
        result = await self.agent.ask("q")
        self.assertIn("budget", result.error)
        self.sleep.assert_not_awaited()
        self.generate.assert_awaited_once()

    async def test_deadline_cancels_inflight_request(self) -> None:
        # Expire only the overall timer on the next event loop turn.
        timeout = asyncio.timeout
        async def blocked(**kwargs: object) -> None:
            await asyncio.Event().wait()

        self.generate.side_effect = blocked
        with patch("agent.asyncio.timeout", side_effect=[timeout(0), timeout(15)]) as timer:
            result = await self.agent.ask("q")
        self.assertEqual(timer.call_args_list[0].args, (40,))
        self.assertEqual(result.error, "budget exhausted")
        self.sleep.assert_not_awaited()

    async def test_late_result(self) -> None:
        async def slow(**kwargs: object) -> Mock:
            self.now += 41
            return self.ok

        self.generate.side_effect = slow
        self.assertEqual((await self.agent.ask("q")).error, "budget exhausted")

    async def test_fallback(self) -> None:
        self.generate.side_effect = [api(500), api(503), self.ok]
        result = await self.agent.ask("q")
        self.assertEqual((result.text, result.model, result.attempts), ("OK", FALLBACK, 3))
        self.get.assert_awaited_once_with(model=FALLBACK)
        self.assertEqual([c.kwargs["model"] for c in self.generate.await_args_list],
                         [PRIMARY, PRIMARY, FALLBACK])
        self.assertEqual(self.now, 2.25)

    async def test_unverified_fallback(self) -> None:
        self.get.return_value = Mock(supported_actions=["embedContent"])
        self.generate.side_effect = api(503)
        self.assertIn("support", (await self.agent.ask("q")).error)
        self.assertEqual(self.generate.await_count, 2)

    async def test_failed_verification(self) -> None:
        self.get.side_effect = api(403)
        self.generate.side_effect = api(503)
        self.assertEqual((await self.agent.ask("q")).error, "HTTP 403")
        self.assertEqual(self.generate.await_count, 2)

    async def test_disabled_fallback(self) -> None:
        agent = ReliableAgent(self.client, Settings(fallback=""), self.timing)
        self.generate.side_effect = api(503)
        self.assertEqual((await agent.ask("q")).model, PRIMARY)
        self.get.assert_not_awaited()

    async def test_total_failure(self) -> None:
        self.generate.side_effect = api(504)
        result = await self.agent.ask("q")
        self.assertEqual((result.error, self.generate.await_count, self.sleep.await_count),
                         ("HTTP 504", 3, 2))

    async def test_cancel(self) -> None:
        self.generate.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.agent.ask("q")
        self.sleep.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
