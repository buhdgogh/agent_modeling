"""Cold-start boundaries and concurrency regressions."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from threading import RLock
import unittest
from unittest.mock import Mock, patch

from agent_modeling.startup import LazyEngine
from agent_modeling.execution import TaskStore


class StartupTests(unittest.TestCase):
    def test_text_task_does_not_load_unrelated_specialists(self):
        import test_orchestration as graph_tests
        if not graph_tests.HAS_GRAPH:
            self.skipTest("LangGraph dependencies not installed")
        master_type, _ = graph_tests.load_master()
        master = master_type.__new__(master_type)
        master.model_name, master.api_key = "qwen", "test"
        master._specialist_lock = RLock()
        service = Mock()
        service.run.return_value = {"extraction": {"strata": [], "profiles": []}}
        module = Mock(TextExtractionAgent=Mock(return_value=service))
        with patch("importlib.import_module", return_value=module) as loader:
            result = master._text_node({"task_type": "text", "input_text": "report"})
        self.assertNotIn("errors", result)
        loader.assert_called_once_with("agent_modeling.agents.text")
        self.assertNotIn("image_bot", master.__dict__)
        self.assertNotIn("borehole_bot", master.__dict__)

    def test_missing_optional_fusion_inputs_do_not_initialize_specialists(self):
        import test_orchestration as graph_tests
        if not graph_tests.HAS_GRAPH:
            self.skipTest("LangGraph dependencies not installed")
        master_type, _ = graph_tests.load_master()
        master = master_type.__new__(master_type)
        master.model_name = "qwen"
        with patch("importlib.import_module", side_effect=AssertionError("unexpected service import")):
            for kind in ("text", "image"):
                result = master._specialist_node({"task_type": "fusion_borehole"}, kind)
                self.assertEqual(result["node_statuses"]["borehole_" + kind]["status"], "skipped")

    def test_ui_handle_does_not_import_model_or_spatial_dependencies(self):
        script = """
import sys
from agent_modeling.startup import LazyEngine
handle = LazyEngine('test', 'qwen-max')
assert not ({'agent_modeling.orchestrator', 'torch', 'cv2', 'geopandas',
             'langchain_core', 'langgraph', 'rasterio'} & set(sys.modules))
"""
        subprocess.run([sys.executable, "-c", script], check=True, timeout=30)

    def test_engine_constructed_once_under_concurrent_first_requests(self):
        engine = Mock()
        factory = Mock(return_value=engine)
        handle = LazyEngine("test", "qwen", factory=factory)
        factory.assert_not_called()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: handle.run(text="report"), range(8)))
        factory.assert_called_once_with(api_key="test", model_name="qwen")
        self.assertEqual(engine.run.call_count, 8)

    def test_history_and_cancellation_do_not_wait_for_engine_initialization(self):
        entered, release = Event(), Event()
        def factory(**kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test initialization blocked")
            return Mock()
        handle = LazyEngine("test", "qwen", factory=factory)
        handle._store = Mock()
        handle._store.list.return_value = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(handle.run, text="report")
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(handle.list_tasks("session"), [])
                with patch("agent_modeling.execution.cancel_job", return_value=True):
                    self.assertTrue(handle.cancel("task", session_id="session"))
            finally:
                release.set()
            future.result(timeout=3)

    def test_failed_constructor_can_retry(self):
        factory = Mock(side_effect=[RuntimeError("temporary"), Mock()])
        handle = LazyEngine("test", "qwen", factory=factory)
        with self.assertRaises(RuntimeError):
            handle.run()
        handle.run()
        self.assertEqual(factory.call_count, 2)

    def test_task_listing_is_session_scoped_without_per_task_queries(self):
        with TemporaryDirectory() as folder:
            store = TaskStore(Path(folder) / "tasks.sqlite")
            store.create("one", "a")
            store.create("two", "a")
            store.create("other", "b")
            with patch.object(store, "get", side_effect=AssertionError("N+1 read")):
                records = store.list("a")
            self.assertEqual({r["task_id"] for r in records}, {"one", "two"})
            self.assertTrue(all("snapshot" not in r for r in records))


if __name__ == "__main__":
    unittest.main()
