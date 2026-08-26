"""
Local server that mirrors the runpod-translate RunPod contract.

POST /runsync   body: {"input": {...}}   →  response (same shape as RunPod)
POST /run       body: {"input": {...}}   →  {"id": "local-<uuid>", "status": "IN_QUEUE"}
GET  /status/<id>                       →  echoes back the queued payload

The handler is the upstream `handler.handler(event)` from dwin-gharibi/runpod-translate.
Same payload, same response shape, same edge cases (marian can't auto-detect,
FLORES-200 vs ISO, document paragraph round-trip, per-row errors).
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, request

# Import the upstream handler verbatim
REPO = Path(os.environ.get(
    "RUNPOD_TRANSLATE_REPO",
    str(Path.home() / "ghq/github.com/dwin-gharibi/runpod-translate"),
))
sys.path.insert(0, str(REPO))
import handler  # noqa: E402

# Local job queue for /run (in-process; no Redis)
_jobs: Dict[str, Dict[str, Any]] = {}


# ponytail: transformers 5.x removed the "translation" pipeline task.
# The upstream handler (transformers>=4.40 era) uses pipeline("translation", ...).
# Pin transformers<5 in requirements to match the upstream contract.
try:
    import transformers as _tf  # noqa: E402
    _tf_ver = tuple(int(x) for x in _tf.__version__.split(".")[:2])
    if _tf_ver >= (5, 0):
        print(
            f"WARNING: transformers {_tf.__version__} detected (>=5). "
            "Upstream runpod-translate requires <5 (uses pipeline('translation', ...)). "
            "Reinstall: pip install 'transformers>=4.40,<5'"
        )
except Exception:
    pass

app = Flask(__name__)


@app.route("/runsync", methods=["POST"])
def runsync():
    event = request.get_json(silent=True) or {}
    if "input" not in event:
        # RunPod wraps everything under "input"; mirror that contract.
        return jsonify({"error": "missing 'input' key"}), 400
    try:
        result = handler.handler(event)
    except Exception as e:
        return jsonify({"error": str(e), "engine": event.get("input", {}).get("engine")}), 500
    return jsonify(result)


@app.route("/run", methods=["POST"])
def run_async():
    event = request.get_json(silent=True) or {}
    if "input" not in event:
        return jsonify({"error": "missing 'input' key"}), 400
    job_id = f"local-{uuid.uuid4().hex[:8]}"
    try:
        # Sync execution under the hood; this is a local single-host server.
        result = handler.handler(event)
        _jobs[job_id] = {"status": "COMPLETED", "output": result}
    except Exception as e:
        _jobs[job_id] = {"status": "FAILED", "error": str(e)}
    return jsonify({"id": job_id, "status": _jobs[job_id]["status"]})


@app.route("/status/<job_id>", methods=["GET"])
def status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "unknown job"}), 404
    return jsonify({"id": job_id, **job})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "handler": str(REPO),
        "engine_default": "nllb",
        "model_default": handler.DEFAULT_NLLB_MODEL,
        "supported_engines": sorted(handler.VALID_ENGINES),
        "supported_tasks": sorted(handler.VALID_TASKS),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"runpod-translate local server on http://127.0.0.1:{port}")
    print(f"  repo: {REPO}")
    print(f"  default model: {handler.DEFAULT_NLLB_MODEL}")
    print(f"  POST /runsync  body: {{\"input\": {{...}}}}")
    print(f"  POST /run      body: {{\"input\": {{...}}}}  → async-style id")
    print(f"  GET  /status/<id>")
    print(f"  GET  /health")
    app.run(host="127.0.0.1", port=port, debug=False)
