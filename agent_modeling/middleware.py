"""Policies shared by the model gateway and Agent tool loops."""
import json
import math
import random
import time
import uuid


def _retry_delay(error, attempt):
    response = getattr(error, "response", None)
    status = getattr(error, "status_code", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    try:
        status = int(status)
    except (ValueError, TypeError, OverflowError):
        status = None

    transport_error = any(
        cls.__module__.split(".")[0] in {"httpx", "httpcore", "requests"}
        and cls.__name__ in {"TimeoutException", "Timeout", "NetworkError", "ConnectionError"}
        for cls in type(error).__mro__
    )
    if status is not None:
        if status not in {408, 429, 500, 502, 503, 504}:
            return None
    elif not isinstance(error, (TimeoutError, ConnectionError)) and not transport_error:
        return None

    headers = getattr(response, "headers", None) or {}
    try:
        retry_after = float(headers.get("Retry-After", 0))
    except (ValueError, TypeError):
        retry_after = 0
    if math.isfinite(retry_after) and retry_after > 0:
        return retry_after if retry_after <= 10 else None
    return 0.5 * 2 ** (attempt - 1) + random.uniform(0, 0.2)


def retry_model_call(invoke, check_cancelled):
    """Retry temporary provider errors while preserving individual attempt spans."""
    operation_id = uuid.uuid4().hex
    for attempt in range(1, 4):
        check_cancelled()
        try:
            return invoke(attempt, operation_id)
        except Exception as error:
            delay = _retry_delay(error, attempt) if attempt < 3 else None
            if delay is None:
                raise
            deadline = time.monotonic() + delay
            while (remaining := deadline - time.monotonic()) > 0:
                check_cancelled()
                time.sleep(min(0.1, remaining))


class ReadOnlyToolMemo:
    """Remember successful evidence already present in one Agent conversation."""

    def __init__(self):
        self._observed = set()

    @staticmethod
    def key(name, arguments):
        return name, json.dumps(arguments, ensure_ascii=False, sort_keys=True)

    def contains(self, key):
        return key in self._observed

    def remember(self, key):
        self._observed.add(key)
