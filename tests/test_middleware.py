import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_modeling.middleware import retry_model_call


class ModelRetryTests(unittest.TestCase):
    def test_provider_response_status_and_retry_after(self):
        failure = RuntimeError("provider rate limit")
        failure.response = SimpleNamespace(status_code=429, headers={"Retry-After": "1"})
        invoke = Mock(side_effect=[failure, "ok"])
        with patch("agent_modeling.middleware.time.monotonic", side_effect=[10, 10.95, 11]), \
                patch("agent_modeling.middleware.time.sleep") as sleep:
            self.assertEqual(retry_model_call(invoke, Mock()), "ok")
        self.assertAlmostEqual(sleep.call_args.args[0], 0.05)
        first, second = [call.args for call in invoke.call_args_list]
        self.assertEqual((first[0], second[0]), (1, 2))
        self.assertEqual(first[1], second[1])

    def test_permanent_status_and_long_cooldown_do_not_retry(self):
        for status, headers in ((401, {}), (429, {"Retry-After": "60"})):
            with self.subTest(status=status):
                failure = RuntimeError("provider rejected request")
                failure.response = SimpleNamespace(status_code=status, headers=headers)
                invoke = Mock(side_effect=failure)
                with self.assertRaises(RuntimeError) as caught:
                    retry_model_call(invoke, Mock())
                self.assertIs(caught.exception, failure)
                invoke.assert_called_once()

    def test_cancellation_interrupts_backoff_before_second_call(self):
        class Cancelled(BaseException):
            pass

        invoke = Mock(side_effect=TimeoutError())
        check = Mock(side_effect=[None, Cancelled()])
        with self.assertRaises(Cancelled):
            retry_model_call(invoke, check)
        invoke.assert_called_once()
