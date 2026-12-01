"""Optional Langfuse instrumentation; telemetry failures never change task results."""
from contextlib import contextmanager, ExitStack
from functools import wraps
import logging
import math
import os

logger = logging.getLogger(__name__)


def enabled():
    return os.getenv("APP_ENABLE_LANGFUSE", "false").lower().strip() in {"1", "true", "yes"}


def client():
    if not enabled():
        return None
    try:
        if not all(os.getenv(key) for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
            raise ValueError("Langfuse keys missing")
        from langfuse import get_client
        return get_client()
    except Exception:
        logger.warning("Langfuse unavailable; continuing with local monitoring")
        return None


def payload(value, depth=0):
    """Bound payloads and remove credentials and inline image data before export."""
    if depth > 8:
        return "[depth limit]"
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    if isinstance(value, dict):
        return {str(k): ("[redacted]" if any(s in str(k).lower() for s in
                ("api_key", "secret", "password", "authorization", "base64")) else payload(v, depth + 1))
                for k, v in list(value.items())[:100]}
    if isinstance(value, (list, tuple)):
        return [payload(v, depth + 1) for v in value[:60]]
    if isinstance(value, str):
        if "data:image/" in value:
            return "[inline image omitted]"
        return value[:int(os.getenv("APP_LANGFUSE_MAX_TEXT", "12000"))]
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return type(value).__name__


def safe(method, **kwargs):
    try:
        return method(**kwargs)
    except Exception:
        logger.warning("Langfuse export failed; continuing with local monitoring")


def update(span, **kwargs):
    if span is not None:
        safe(span.update, **kwargs)


@contextmanager
def observation(name, kind="span", *, input=None, metadata=None, model=None, session_id=None):
    sdk, span, stack = client(), None, ExitStack()
    if sdk is not None:
        try:
            if session_id is not None:
                from langfuse import propagate_attributes
                stack.enter_context(propagate_attributes(session_id=str(session_id), tags=["agent-modeling"]))
            options = dict(name=name, as_type=kind, input=payload(input), metadata=payload(metadata))
            if model:
                options["model"] = model
            span = stack.enter_context(sdk.start_as_current_observation(**options))
        except Exception:
            logger.warning("Langfuse observation unavailable")
            safe(stack.close)
            span = None
    try:
        yield span
    except BaseException as exc:
        update(span, level="ERROR", status_message=type(exc).__name__)
        raise
    finally:
        safe(stack.close)
        if sdk is not None and session_id is not None:
            safe(sdk.flush)


def score(span, name, value, comment="", data_type="NUMERIC"):
    if span is not None:
        safe(span.score_trace, name=name, value=value, data_type=data_type, comment=comment)


def evaluate(span, result):
    status = result.get("task_record", {}).get("status", "unknown")
    score(span, "execution_status", status, data_type="CATEGORICAL")
    score(span, "task_completed", int(status == "completed"), data_type="BOOLEAN")
    score(span, "error_count", len(result.get("errors") or []))
    score(span, "open_issue_count", sum(i.get("status") == "open" for i in result.get("issues") or []))
    review = (result.get("pipeline") or {}).get("semantic_review")
    if isinstance(review, dict) and review.get("status"):
        score(span, "semantic_review_status", str(review["status"]),
              "Existing semantic reviewer judgment; not ground-truth accuracy", "CATEGORICAL")
    for key in ("overall_confidence", "text_extraction_confidence", "image_extraction_confidence", "fusion_confidence"):
        value = result.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1:
            score(span, "self_reported_" + key, value, "Model confidence; not ground-truth accuracy")


def trace_workflow(function):
    @wraps(function)
    def wrapped(self, initial, record, **kwargs):
        if not enabled():
            return function(self, initial, record, **kwargs)
        with observation("geological-workflow", "agent", input={
                "instruction": initial.get("user_instruction"), "text": initial.get("input_text")},
                metadata={"task_id": record["task_id"], "version": record["version"]},
                session_id=record["session_id"]) as span:
            # Added before execution so the link survives task-result persistence.
            sdk = client() if span is not None else None
            if sdk:
                trace_id = safe(sdk.get_current_trace_id)
                initial["langfuse_trace_id"] = trace_id
                initial["langfuse_trace_url"] = safe(sdk.get_trace_url, trace_id=trace_id)
            result = function(self, initial, record, **kwargs)
            update(span, output=payload({k: result.get(k) for k in (
                "task_type", "final_response", "final_text_info", "final_image_analysis",
                "final_boreholes", "issues", "execution_metrics")}))
            evaluate(span, result)
            if result.get("task_record", {}).get("status") in {"failed", "cancelled"}:
                update(span, level="ERROR", status_message=result["task_record"]["status"])
        return result
    return wrapped


def record_usage(event):
    sdk = client()
    if sdk and event.get("input_tokens") is not None:
        safe(sdk.update_current_generation, usage_details={
            "input_tokens": event["input_tokens"], "output_tokens": event["output_tokens"]})


def trace_node(name):
    def decorate(function):
        @wraps(function)
        def wrapped(state):
            if not enabled():
                return function(state)
            with observation(name, "agent", input={k: state.get(k) for k in (
                    "user_instruction", "task_type", "input_text")}) as span:
                result = function(state)
                update(span, output=payload(result))
                if result.get("errors"):
                    update(span, level="ERROR", status_message="Node returned errors")
                if name == "decider":
                    score(span, "routing_structure_valid", int(result.get("task_type") in {
                        "text", "image", "kg", "fusion_borehole", "chat"}),
                        "Schema validity only; does not measure routing accuracy", "BOOLEAN")
                return result
        return wrapped
    return decorate


def trace_generation(function):
    @wraps(function)
    def wrapped(model, inputs, *, name, model_name, attempt, operation_id):
        if not enabled():
            return function(model, inputs, name=name, model_name=model_name,
                            attempt=attempt, operation_id=operation_id)
        with observation(name, "generation", input=inputs, model=model_name,
                metadata={"attempt": attempt, "operation_id": operation_id}) as span:
            result = function(model, inputs, name=name, model_name=model_name,
                              attempt=attempt, operation_id=operation_id)
            update(span, output=payload(result))
            usage = getattr(result, "usage_metadata", None) or {}
            if usage:
                update(span, usage_details={k: usage[k] for k in ("input_tokens", "output_tokens", "total_tokens")
                                           if isinstance(usage.get(k), int)})
            return result
    return wrapped


def trace_tool(function):
    @wraps(function)
    def wrapped(tool, arguments, name):
        if not enabled():
            return function(tool, arguments, name)
        with observation(name, "tool", input=arguments) as span:
            result = function(tool, arguments, name)
            update(span, output=payload(result))
            return result
    return wrapped
