"""Local API for running the offline Nasdaq LOB research pipeline."""

from __future__ import annotations

import re
import threading
import traceback
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from research_pipeline import ARCHIVE, EXPECTED_MESSAGES, EXPECTED_PHYSICAL_LINES, run_research_pipeline

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
allowed_origins = {
    "null",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
}


@app.after_request
def add_local_cors(response):
    origin = request.headers.get("Origin")
    if origin in allowed_origins:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.get("/")
@app.get("/index.html")
def website():
    return send_from_directory(ROOT, "index.html")


@app.get("/app.js")
def javascript():
    return send_from_directory(ROOT, "app.js")


@app.get("/styles.css")
def stylesheet():
    return send_from_directory(ROOT, "styles.css")


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ready",
        "archive_available": ARCHIVE.is_file(),
        "archive_bytes": ARCHIVE.stat().st_size if ARCHIVE.is_file() else 0,
        "dataset_rows": EXPECTED_MESSAGES,
        "archive_physical_lines": EXPECTED_PHYSICAL_LINES,
        "protocol": "Nasdaq ITCH 1.x legacy fixed-width ASCII",
        "output_directory": str(ROOT / "data" / "processed"),
    })


@app.route("/api/run", methods=["POST", "OPTIONS"])
def start_run():
    if request.method == "OPTIONS":
        return ("", 204)
    if not ARCHIVE.is_file():
        return jsonify({"error": f"Nasdaq archive not found at {ARCHIVE}"}), 503
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    symbol = str(body.get("symbol", "MSFT")).strip().upper()
    if not re.fullmatch(r"[A-Z0-9._-]{1,10}", symbol):
        return jsonify({"error": "Symbol must be 1-10 letters, numbers, dots, underscores, or hyphens."}), 400
    try:
        delay = int(body.get("routing_delay_events", 2))
    except (TypeError, ValueError):
        return jsonify({"error": "routing_delay_events must be an integer from 0 to 6."}), 400
    if delay < 0 or delay > 6:
        return jsonify({"error": "routing_delay_events must be an integer from 0 to 6."}), 400
    with jobs_lock:
        if any(job["status"] == "running" for job in jobs.values()):
            return jsonify({"error": "A Nasdaq experiment is already running."}), 409
        job_id = uuid.uuid4().hex
        jobs[job_id] = {
            "status": "running",
            "progress": 0.0,
            "message": "Queued",
            "result": None,
            "error": None,
        }

    def update(progress: float, message: str) -> None:
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["progress"] = max(0.0, min(1.0, float(progress)))
                jobs[job_id]["message"] = message

    def worker() -> None:
        try:
            result = run_research_pipeline(symbol, delay, update)
            with jobs_lock:
                jobs[job_id].update(
                    status="completed",
                    progress=1.0,
                    message="Completed",
                    result=result,
                )
        except Exception as exc:
            traceback.print_exc()
            with jobs_lock:
                jobs[job_id].update(
                    status="failed",
                    message="Experiment failed",
                    error=str(exc),
                )

    threading.Thread(target=worker, name=f"nasdaq-replay-{job_id[:8]}", daemon=True).start()
    return jsonify({"job_id": job_id, "status": "running"}), 202


@app.get("/api/status/<job_id>")
def job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job ID."}), 404
        return jsonify(job)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8001, threaded=True, debug=False)
