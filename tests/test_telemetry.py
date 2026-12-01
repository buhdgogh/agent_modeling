"""Instrumentation preserves application behavior without credentials/network."""
from contextlib import contextmanager
import os
import unittest
from unittest.mock import Mock, MagicMock, patch
from agent_modeling import telemetry as t


class TelemetryTests(unittest.TestCase):
    def test_real_sdk_parentage_and_scores_without_network(self):
        try:
            from langfuse import Langfuse
            from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        except ImportError:
            self.skipTest("Optional Langfuse SDK not installed")
        exporter = InMemorySpanExporter()
        sdk = Langfuse(public_key="pk-lf-unit-test", secret_key="sk-lf-unit-test",
                       base_url="http://localhost:3000", span_exporter=exporter)
        @t.trace_workflow
        def workflow(self, initial, record):
            @t.trace_node("decider")
            def node(state):
                @t.trace_generation
                def generate(model, inputs, **kwargs):
                    return {"task_type": "chat"}
                return generate(None, [], name="router", model_name="qwen", attempt=1, operation_id="op")
            result = node(initial)
            return {**initial, **result, "task_record": {"status": "completed"}}
        with patch.object(t, "client", return_value=sdk), patch.object(t, "enabled", return_value=True), \
                patch.object(sdk, "get_trace_url", return_value="http://localhost:3000/trace/test"), \
                patch.object(sdk, "create_score") as scores:
            result = workflow(None, {}, {"task_id": "task", "version": 1, "session_id": "session"})
        sdk.flush()
        spans = exporter.get_finished_spans()
        by_name = {s.name: s for s in spans}
        self.assertEqual(set(by_name), {"geological-workflow", "decider", "router"})
        self.assertEqual(by_name["router"].parent.span_id, by_name["decider"].context.span_id)
        self.assertEqual(by_name["decider"].parent.span_id, by_name["geological-workflow"].context.span_id)
        self.assertEqual(len(result["langfuse_trace_id"]), 32)
        self.assertIn("task_completed", [c.kwargs["name"] for c in scores.call_args_list])
        sdk.shutdown()

    def test_disabled(self):
        with patch.dict(os.environ, {"APP_ENABLE_LANGFUSE": "false"}):
            with t.observation("disabled") as span:
                self.assertIsNone(span)

    def test_failure_to_start_does_not_run_application_twice(self):
        sdk = Mock()
        sdk.start_as_current_observation.side_effect = RuntimeError("offline")
        calls = []
        with patch.object(t, "client", return_value=sdk):
            with t.observation("broken"):
                calls.append(1)
        self.assertEqual(calls, [1])

    def test_exception_preserved_and_span_closed(self):
        sdk, span = MagicMock(), Mock()
        sdk.start_as_current_observation.return_value.__enter__.return_value = span
        with patch.object(t, "client", return_value=sdk):
            with self.assertRaisesRegex(ValueError, "business"):
                with t.observation("node"):
                    raise ValueError("business")
        span.update.assert_called_with(level="ERROR", status_message="ValueError")
        sdk.start_as_current_observation.return_value.__exit__.assert_called_once()

    def test_payload_redacts_credentials_and_images(self):
        result = t.payload({"nested": {"api_key": "secret"}, "image": "data:image/png;base64,abc"})
        self.assertEqual(result["nested"]["api_key"], "[redacted]")
        self.assertNotIn("abc", result["image"])

    def test_review_status_and_unknown_confidence(self):
        span = Mock()
        t.evaluate(span, {"task_record": {"status": "awaiting_review"},
                          "issues": [{"status": "open"}], "overall_confidence": float("nan")})
        scores = {call.kwargs["name"]: call.kwargs["value"] for call in span.score_trace.call_args_list}
        self.assertEqual(scores["task_completed"], 0)
        self.assertEqual(scores["open_issue_count"], 1)
        self.assertNotIn("self_reported_overall_confidence", scores)

    def test_generation_usage_and_retries(self):
        span = Mock()
        @contextmanager
        def observation(*args, **kwargs):
            self.assertEqual(kwargs["metadata"]["attempt"], 2)
            yield span
        response = Mock(usage_metadata={"input_tokens": 10, "output_tokens": 4})
        function = t.trace_generation(Mock(return_value=response))
        with patch.object(t, "observation", observation), patch.object(t, "enabled", return_value=True):
            self.assertIs(function(Mock(), [], name="router", model_name="qwen", attempt=2,
                                   operation_id="op"), response)
        self.assertEqual(span.update.call_args.kwargs["usage_details"]["output_tokens"], 4)


if __name__ == "__main__":
    unittest.main()
