import json
import unittest

from agent_modeling.model_output import extract_json_object, strip_json_wrapper


class ModelOutputTests(unittest.TestCase):
    def test_json_wrapper_preserves_strict_route_fence_handling(self):
        raw = '<think>{"task_type":"image"}\n</think>\n```JSON\n{"task_type":"text"}\n```'
        self.assertEqual(json.loads(strip_json_wrapper(raw)), {"task_type": "text"})
        with self.assertRaises(json.JSONDecodeError):
            json.loads(strip_json_wrapper(raw, case_sensitive=True))

    def test_fallback_extracts_embedded_object_without_relaxing_strict_calls(self):
        raw = '结果如下：\n```json\n{"strata":[]}\n```\n结束。'
        self.assertEqual(extract_json_object(raw, missing_message="missing"), {"strata": []})
        with self.assertRaises(json.JSONDecodeError):
            json.loads(strip_json_wrapper(raw))
        with self.assertRaisesRegex(ValueError, "missing"):
            extract_json_object("没有结构化内容", missing_message="missing")
