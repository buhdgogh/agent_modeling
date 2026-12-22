"""Shared cleanup for model-generated JSON before business-specific validation."""
import json
import re


def _strip_reasoning(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def strip_json_wrapper(text: str, *, case_sensitive: bool = False) -> str:
    """Strip reasoning and boundary fences while leaving the payload intact."""
    content = _strip_reasoning(text)
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=flags).strip()


def extract_json_object(text: str, *, missing_message: str):
    """Read an embedded object for callers that allow prose around the JSON."""
    content = _strip_reasoning(text)
    content = re.sub(r"^```json|^```|```$", "", content, flags=re.IGNORECASE | re.MULTILINE).strip()
    match = re.search(r"\{[\s\S]*\}", content)
    if match is None:
        raise ValueError(missing_message)
    return json.loads(match.group())
