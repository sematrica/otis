"""Capture real engine protocol messages as fixtures for the Swift client tests.

Starts ``verbatim-engine serve`` as a subprocess (exactly like the app),
transcribes the JFK corpus sample with a real model, and writes every message
type the app decodes to ``shared/protocol-fixtures/``. Paths that depend on the
machine are replaced with neutral placeholders; everything else is verbatim.

    uv run python scripts/capture_protocol_fixtures.py --model-path /path/to/faster-whisper-model \
        --diarization-dir /path/to/diarization/model --alignment-dir /path/to/alignment/model \
        --conversation /path/to/sample.wav

With the speaker and alignment models, a two-person conversation is also
transcribed in Maximum Accuracy mode (speakers, word alignment, quality checks
and re-checking), and the correction methods (rename, split, undo, re-check,
mark reviewed, remove) are captured. With ``--ollama-model`` (a model pulled
into a local Ollama), an AI review of that conversation is captured too.

With ``--without-model`` only the messages that need no speech model are
captured (engine.info and a download-only import); the other fixtures are
left as they are.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).resolve().parents[2]


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass
OUT = ROOT / "shared" / "protocol-fixtures"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path")
    parser.add_argument("--without-model", action="store_true",
                        help="capture only the messages that need no speech model")
    parser.add_argument("--backend", default="faster-whisper")
    parser.add_argument("--diarization-dir", help="installed diarization model folder")
    parser.add_argument("--alignment-dir", help="installed English alignment model folder")
    parser.add_argument("--conversation", help="a short multi-speaker recording (e.g. the speaker corpus sample.wav)")
    parser.add_argument("--ollama-model", help="a model pulled into a local Ollama, for the AI review messages")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    if not args.model_path and not args.without_model:
        parser.error("--model-path is required (or --without-model)")

    data_dir = Path(tempfile.mkdtemp(prefix="verbatim-fixtures-"))
    downloads = Path(tempfile.mkdtemp(prefix="verbatim-downloads-"))

    # Stage 4: a local page with an HTML5 audio element and a caption track,
    # retrieved through the YouTube import path (YouTube itself is not used for
    # fixtures; the engine accepts this loopback host only because it is named
    # in VERBATIM_TEST_MEDIA_HOST).
    site = Path(tempfile.mkdtemp(prefix="verbatim-site-"))
    shutil.copy(ROOT / "engine" / "tests" / "corpus" / "jfk.wav", site / "talk.wav")
    (site / "talk.en.vtt").write_text("WEBVTT\n\n00:00:00.300 --> 00:00:03.000\nAnd so, my fellow Americans,\n\n"
                                      "00:00:03.000 --> 00:00:08.000\nask not what your country can do for you\n")
    (site / "index.html").write_text(
        '<html><head><title>JFK talk</title></head><body><audio controls><source src="talk.wav" type="audio/wav">'
        '<track kind="captions" src="talk.en.vtt" srclang="en" label="English"></audio></body></html>')
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(_QuietHandler, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    page_host = f"127.0.0.1:{server.server_address[1]}"
    os.environ["VERBATIM_TEST_MEDIA_HOST"] = page_host
    page = f"http://{page_host}/index.html"

    def install_speaker_models() -> None:
        # Make the installed models visible to this fresh data folder. Done only
        # after the JFK part, whose fixtures show the app before the speaker and
        # alignment models are downloaded (both stages skipped, with a reason).
        for group, family, folder in (("diarization", "pyannote-wespeaker", args.diarization_dir),
                                      ("alignment", "en-conformer-small", args.alignment_dir)):
            target = data_dir / "models" / group / family
            target.mkdir(parents=True)
            for item in Path(folder).iterdir():
                (target / item.name).symlink_to(item.resolve())

    proc = subprocess.Popen(
        [sys.executable, "-m", "verbatim_engine", "serve", "--data-dir", str(data_dir)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )
    inbox: Queue = Queue()
    threading.Thread(target=lambda: [inbox.put(json.loads(l)) for l in proc.stdout], daemon=True).start()
    notifications: list[dict] = []
    counter = [0]

    def call(method: str, params: dict | None = None) -> dict:
        counter[0] += 1
        rid = counter[0]
        proc.stdin.write(json.dumps({"id": rid, "method": method, "params": params or {}}) + "\n")
        proc.stdin.flush()
        while True:
            msg = inbox.get(timeout=600)
            if msg.get("id") == rid:
                return msg
            if "id" not in msg:
                notifications.append(msg)

    OUT.mkdir(parents=True, exist_ok=True)

    replacements = [
        (page_host, "127.0.0.1:8000"),
        (str(downloads.resolve()), "/Users/example/Downloads"),
        (str(downloads), "/Users/example/Downloads"),
        (str(site), "/private/tmp/verbatim-site"),
        *([(args.model_path, "/Users/example/Models/faster-whisper-small")] if args.model_path else []),
        *([(args.conversation, "/Users/example/Recordings/call.wav")] if args.conversation else []),
        (str(data_dir.resolve()), "/Users/example/Library/Application Support/Verbatim"),
        (str(data_dir), "/Users/example/Library/Application Support/Verbatim"),
        (str(ROOT), "/Users/example/verbatim"),
        (sys.executable, "/Applications/Verbatim.app/Contents/Resources/python/bin/python3"),
    ]

    def save(name: str, message: dict) -> None:
        # Only machine-specific paths are replaced; everything else is verbatim engine output.
        text = json.dumps(message, indent=2, sort_keys=True)
        for old, new in replacements:
            text = text.replace(json.dumps(old)[1:-1], json.dumps(new)[1:-1])
        (OUT / f"{name}.json").write_text(text + "\n")

    def wait(job_id: str) -> dict:
        while True:
            snapshot = call("jobs.get", {"job_id": job_id})
            if snapshot["result"]["status"] in ("completed", "failed", "cancelled", "interrupted"):
                return snapshot
            time.sleep(0.3)

    def capture_download_only() -> dict:
        # download only (no model): retrieved and saved to the user's folder with its captions
        created = call("projects.createFromYouTube", {"url": page, "authorized": True, "transcribe": False,
                                                      "save_dir": str(downloads), "media": "audio",
                                                      "captions": [{"language": "en", "kind": "manual"}]})
        save("projects.createFromYouTube.download", created)
        snapshot = wait(created["result"]["job"]["id"])
        save("jobs.get.completed.download", snapshot)
        save("projects.get.download", call("projects.get", {"project_id": created["result"]["project"]["id"]}))
        return snapshot

    jfk = ROOT / "engine" / "tests" / "corpus" / "jfk.wav"
    save("engine.info", call("engine.info"))
    if args.without_model:
        snapshot = capture_download_only()
        call("engine.shutdown")
        proc.wait(timeout=30)
        server.shutdown()
        print(f"wrote the fixtures that need no model to {OUT}")
        return 0 if snapshot["result"]["status"] == "completed" else 1
    save("transcription.modes", call("transcription.modes"))
    save("models.list", call("models.list"))
    save("settings.get", call("settings.get"))
    save("error.model_not_installed", call("transcription.preflight", {"options": {"mode": "maximum", "backend": "faster-whisper"}}))
    save("error.not_found", call("projects.get", {"project_id": "missing"}))
    save("media.probe", call("media.probe", {"path": str(jfk)}))
    project = call("projects.create", {"path": str(jfk), "title": "JFK"})
    save("projects.create", project)
    options = {"backend": args.backend, "model_path": args.model_path, "mode": "balanced"}
    save("transcription.preflight", call("transcription.preflight", {"options": options}))
    job = call("jobs.start", {"project_id": project["result"]["id"], "options": options})
    save("jobs.start", job)
    job_id = job["result"]["id"]
    while True:
        snapshot = call("jobs.get", {"job_id": job_id})
        if snapshot["result"]["status"] in ("completed", "failed", "cancelled", "interrupted"):
            break
        time.sleep(0.3)
    save("jobs.get.completed", snapshot)
    running = next((n for n in notifications if n["method"] == "job.updated" and n["params"]["status"] == "running"
                    and any(s["status"] == "running" and s["fraction"] is not None for s in n["params"]["stages"])), None)
    if running:
        save("notification.job.updated.running", running)
    project_note = next((n for n in notifications if n["method"] == "project.updated"), None)
    if project_note:
        save("notification.project.updated", project_note)
    save("transcript.get", call("transcript.get", {"project_id": project["result"]["id"], "include_words": True}))
    save("export.render", call("export.render", {"project_id": project["result"]["id"], "format": "txt"}))
    # Stage 4: exports, search, queue
    save("export.formats", call("export.formats"))
    for fmt in ("srt", "vtt", "json", "csv", "md"):
        save(f"export.render.{fmt}", call("export.render", {"project_id": project["result"]["id"], "format": fmt}))
    save("search.transcripts", call("search.transcripts", {"query": "fellow americ"}))
    save("error.search_empty", call("search.transcripts", {"query": " ;; "}))
    # a paused queue holding two jobs, reordered, then resumed
    save("queue.pause", call("queue.pause", {"interrupt": False}))
    waiting = []
    for title in ("Queued first", "Queued second"):
        queued_project = call("projects.create", {"path": str(jfk), "title": title})["result"]
        waiting.append(call("jobs.start", {"project_id": queued_project["id"],
                                           "options": {**options, "mode": "fast"}})["result"]["id"])
    save("queue.get", call("queue.get"))
    save("queue.reorder", call("queue.reorder", {"job_ids": waiting[::-1]}))
    queue_note = next((n for n in reversed(notifications) if n["method"] == "queue.updated"), None)
    if queue_note:
        save("notification.queue.updated", queue_note)
    save("queue.resume", call("queue.resume"))
    for queued_job in waiting:
        while call("jobs.get", {"job_id": queued_job})["result"]["status"] in ("queued", "running"):
            time.sleep(0.3)

    # Stage 4: import from a (local) video page with captions
    save("error.youtube_bad_url", call("youtube.inspect", {"url": "https://vimeo.com/123456"}))
    save("youtube.inspect", call("youtube.inspect", {"url": page}))
    save("error.youtube_not_authorized", call("projects.createFromYouTube", {"url": page, "options": options}))
    created = call("projects.createFromYouTube", {"url": page, "authorized": True, "options": options,
                                                  "media": "audio",
                                                  "captions": [{"language": "en", "kind": "manual"}]})
    save("projects.createFromYouTube", created)
    imported = created["result"]["project"]["id"]
    while True:
        snapshot = call("jobs.get", {"job_id": created["result"]["job"]["id"]})
        if snapshot["result"]["status"] in ("completed", "failed", "cancelled", "interrupted"):
            break
        time.sleep(0.3)
    save("jobs.get.completed.youtube", snapshot)
    save("projects.get.youtube", call("projects.get", {"project_id": imported}))
    tracks = call("captions.list", {"project_id": imported})
    save("captions.list", tracks)
    capture_download_only()
    save("captions.export", call("captions.export", {"project_id": imported,
                                                     "caption_id": tracks["result"]["captions"][0]["id"],
                                                     "format": "vtt"}))
    if args.conversation and args.diarization_dir and args.alignment_dir:
        install_speaker_models()
        call_project = call("projects.create", {"path": args.conversation, "title": "Call"})["result"]
        speaker_options = {**options, "mode": "maximum", "diarize": True, "align": True}
        job = call("jobs.start", {"project_id": call_project["id"], "options": speaker_options})["result"]
        while True:
            snapshot = call("jobs.get", {"job_id": job["id"]})
            if snapshot["result"]["status"] in ("completed", "failed", "cancelled", "interrupted"):
                break
            time.sleep(0.3)
        save("jobs.get.completed.speakers", snapshot)
        transcript = call("transcript.get", {"project_id": call_project["id"], "include_words": True})
        save("transcript.get.speakers", transcript)
        speaker = transcript["result"]["speakers"][0]
        save("transcript.renameSpeaker", call("transcript.renameSpeaker", {
            "project_id": call_project["id"], "speaker_id": speaker["id"], "name": "Diane"}))
        segments = transcript["result"]["segments"]
        splittable = next(s for s in segments if len(s["words"]) >= 2)
        save("transcript.splitSegment", call("transcript.splitSegment", {
            "project_id": call_project["id"], "segment_id": splittable["id"], "word_index": 1}))
        save("transcript.undo", call("transcript.undo", {"project_id": call_project["id"]}))
        save("transcript.history", call("transcript.history", {"project_id": call_project["id"]}))
        save("transcript.original", call("transcript.original", {"project_id": call_project["id"]}))
        save("error.speaker_not_found", call("transcript.renameSpeaker", {
            "project_id": call_project["id"], "speaker_id": 999999, "name": "x"}))
        note = next((n for n in notifications if n["method"] == "transcript.updated"), None)
        if note is None:
            time.sleep(0.5)
            note = next((n for n in notifications if n["method"] == "transcript.updated"), None)
        if note:
            save("notification.transcript.updated", note)

        # Stage 3: on-demand re-check, review marks, removing a passage
        pid = call_project["id"]
        segments = call("transcript.get", {"project_id": pid, "include_words": True})["result"]["segments"]
        chosen = [s["id"] for s in segments if s["words"]][:2]
        recheck = call("transcript.recheck", {"project_id": pid, "segment_ids": chosen})
        save("transcript.recheck", recheck)
        while True:
            snapshot = call("jobs.get", {"job_id": recheck["result"]["id"]})
            if snapshot["result"]["status"] in ("completed", "failed", "cancelled", "interrupted"):
                break
            time.sleep(0.3)
        save("jobs.get.completed.recheck", snapshot)
        save("transcript.get.rechecked", call("transcript.get", {"project_id": pid, "include_words": True}))
        save("transcript.markReviewed", call("transcript.markReviewed", {"project_id": pid, "segment_ids": chosen[:1]}))
        save("transcript.deleteSegment", call("transcript.deleteSegment", {"project_id": pid, "segment_id": chosen[-1]}))
        call("transcript.undo", {"project_id": pid})
        save("error.recheck_segment_not_found",
             call("transcript.recheck", {"project_id": pid, "segment_ids": [999999]}))

        if args.ollama_model:
            provider = {"provider": "ollama", "model": args.ollama_model, "base_url": args.ollama_url}
            save("llm.models", call("llm.models", {"provider": "ollama", "base_url": args.ollama_url}))
            save("error.llm_remote_not_allowed", call("llm.review", {
                "project_id": pid, "provider": "openai", "model": "example-model",
                "base_url": "https://api.openai.example/v1", "api_key": "placeholder"}))
            run = call("llm.review", {"project_id": pid, **provider})
            save("llm.review", run)
            while True:
                detail = call("llm.run", {"run_id": run["result"]["id"], "exchanges": True})
                if detail["result"]["status"] != "running":
                    break
                time.sleep(0.5)
            save("llm.run", detail)
            save("llm.runs", call("llm.runs", {"project_id": pid}))
            suggestions = call("suggestions.list", {"project_id": pid})
            save("suggestions.list", suggestions)
            pending = [x for x in suggestions["result"]["suggestions"] if x["status"] == "pending"]
            applicable = [x for x in pending if x["kind"] != "retranscribe"]
            if applicable:
                save("suggestions.accept", call("suggestions.accept", {"suggestion_id": applicable[0]["id"]}))
            if len(pending) > 1:
                rest = [x for x in pending if not applicable or x["id"] != applicable[0]["id"]]
                save("suggestions.reject", call("suggestions.reject", {"suggestion_id": rest[0]["id"]}))
            update = next((n for n in notifications if n["method"] == "llm.run.updated"
                           and n["params"]["status"] != "running"), None)
            if update is None:
                time.sleep(0.5)
                update = next((n for n in notifications if n["method"] == "llm.run.updated"), None)
            if update:
                save("notification.llm.run.updated", update)
    save("projects.list", call("projects.list"))
    call("engine.shutdown")
    proc.wait(timeout=30)
    server.shutdown()
    print(f"wrote fixtures to {OUT}")
    return 0 if snapshot["result"]["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
