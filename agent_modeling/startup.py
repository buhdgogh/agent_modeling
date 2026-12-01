"""Lightweight engine handle; backend initialization happens on first use."""
from threading import RLock
import logging
import time

logger = logging.getLogger(__name__)


class LazyEngine:
    def __init__(self, api_key, model_name, *, factory=None):
        self._api_key, self._model_name = api_key, model_name
        self._factory, self._engine = factory, None
        self._lock = RLock()
        self._store_lock, self._store = RLock(), None

    @property
    def task_store(self):
        # Task history/polling must not wait for model initialization.
        if self._engine is not None:
            return self._engine.task_store
        with self._store_lock:
            if self._store is None:
                from agent_modeling.execution import TaskStore
                self._store = TaskStore()
            return self._store

    def list_tasks(self, session_id):
        return self.task_store.list(session_id)

    def get_task(self, task_id, *, session_id):
        from agent_modeling.execution import inspect_task
        return inspect_task(self.task_store, task_id, session_id)

    def cancel(self, task_id, *, session_id):
        from agent_modeling.execution import cancel_job
        background_cancelled = cancel_job(task_id, session_id)
        return self.task_store.cancel(task_id, session_id) or background_cancelled

    def resume(self, *args, **kwargs):
        return self._get_engine().resume(*args, **kwargs)

    def _get_engine(self):
        with self._lock:
            if self._engine is None:
                started = time.perf_counter()
                factory = self._factory
                if factory is None:
                    from agent_modeling.orchestrator import MasterAgent
                    factory = MasterAgent
                self._engine = factory(api_key=self._api_key, model_name=self._model_name)
                logger.info("Agent engine initialized in %.3fs", time.perf_counter() - started)
            return self._engine

    def run(self, **kwargs):
        return self._get_engine().run(**kwargs)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._get_engine(), name)
