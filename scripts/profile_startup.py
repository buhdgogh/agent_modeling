"""Measure isolated cold imports. No credentials, model calls or DB connections.

Run with the same interpreter as Streamlit: python scripts/profile_startup.py
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROBE = """
import importlib, json, sys, time
started = time.perf_counter()
try:
    importlib.import_module(sys.argv[1])
    if sys.argv[1] == 'agent_modeling.startup':
        from agent_modeling.startup import LazyEngine
        LazyEngine('not-used', 'qwen-max')
    error = None
except Exception as exc:
    error = type(exc).__name__ + ': ' + str(exc)
print(json.dumps({'module': sys.argv[1], 'seconds': round(time.perf_counter()-started, 4),
                  'error': error, 'heavy_modules': [m for m in
                  ('torch','cv2','geopandas','rasterio','ultralytics') if m in sys.modules]}))
"""


if __name__ == "__main__":
    results = []
    for module in ("agent_modeling.startup", "agent_modeling.execution", "agent_modeling.orchestrator"):
        try:
            result = subprocess.run([sys.executable, "-c", PROBE, module], cwd=ROOT,
                                    capture_output=True, text=True, timeout=60)
            results.append(json.loads(result.stdout.splitlines()[-1]))
        except (subprocess.TimeoutExpired, ValueError, IndexError):
            results.append({"module": module, "error": "Probe failed or timed out"})
    print(json.dumps(results, ensure_ascii=False, indent=2))
