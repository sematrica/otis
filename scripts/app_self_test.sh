#!/usr/bin/env bash
# Run the packaged app's built-in self-test: import MEDIA, transcribe it with
# the real model in MODEL_DIR through the app's own model layer, open the
# transcript workspace, snapshot the window, and quit.
#   scripts/app_self_test.sh build/Verbatim.app MEDIA MODEL_DIR BACKEND EXPECTED_PHRASE [SPEAKERS] [PAGE]
# With SPEAKERS=N the speaker identification and alignment models must be
# installed in the app's models folder; the job runs in Maximum Accuracy mode,
# N speakers are expected, a speaker is renamed and the rename undone, and two
# passages are re-checked on demand. With PAGE (http://127.0.0.1:PORT/...: a
# local page with the same speech and a caption track), every export format,
# search and the queue are checked, and the page is imported through the
# bundled yt-dlp and transcribed.
set -euo pipefail
APP="$1"; MEDIA="$2"; MODEL_DIR="$3"; BACKEND="$4"; EXPECTED="$5"; SPEAKERS="${6:-0}"; PAGE="${7:-}"
PAGE_HOST="$(sed -E 's#^https?://([^/]+).*#\1#' <<<"$PAGE")"
OUT="$(mktemp -d)"
echo "==> Self-test ($BACKEND) on $(basename "$MEDIA")"
VERBATIM_SELF_TEST_MEDIA="$MEDIA" VERBATIM_SELF_TEST_MODEL_DIR="$MODEL_DIR" \
VERBATIM_SELF_TEST_BACKEND="$BACKEND" VERBATIM_SELF_TEST_OUTPUT="$OUT" \
VERBATIM_SELF_TEST_SPEAKERS="$([[ "$SPEAKERS" != 0 ]] && echo 1 || echo 0)" \
VERBATIM_SELF_TEST_PAGE="$PAGE" VERBATIM_TEST_MEDIA_HOST="$PAGE_HOST" \
    "$APP/Contents/MacOS/Verbatim" > "$OUT/app.log" 2>&1 &
app_pid=$!
for _ in $(seq 1 720); do
    kill -0 "$app_pid" 2>/dev/null || break
    sleep 0.5
done
if kill -0 "$app_pid" 2>/dev/null; then
    echo "error: app did not finish the self-test" >&2
    echo "---- progress ----"; cat "$OUT/progress.log" 2>/dev/null || true
    echo "---- app log ----"; tail -40 "$OUT/app.log" || true
    echo "---- main thread sample ----"
    sample "$app_pid" 2 -file "$OUT/sample.txt" >/dev/null 2>&1 || true
    awk '/^Call graph:/{p=1} p{print} /^Total number in stack/{exit}' "$OUT/sample.txt" | head -120 || true
    kill "$app_pid"
    exit 1
fi
status=0
wait "$app_pid" || status=$?
echo "app exit status: $status"
if [[ ! -f "$OUT/result.json" || $status -ne 0 ]]; then
    echo "---- progress ----"; cat "$OUT/progress.log" 2>/dev/null || true
    echo "---- app log ----"; tail -80 "$OUT/app.log" || true
    echo "---- engine log ----"; tail -40 "$HOME/Library/Application Support/Verbatim/logs/engine.log" 2>/dev/null || true
    report="$(ls -t "$HOME"/Library/Logs/DiagnosticReports/Verbatim*.ips 2>/dev/null | head -1 || true)"
    if [[ -n "$report" ]]; then
        echo "---- crash report: $report ----"
        python3 - "$report" <<'PY'
import json, sys
text = open(sys.argv[1]).read()
header, _, body = text.partition("\n")
crash = json.loads(body)
print("exception:", json.dumps(crash.get("exception")))
print("termination:", json.dumps(crash.get("termination")))
for key in ("asi", "lastExceptionBacktrace", "ktriageinfo"):
    if key in crash:
        print(key + ":", json.dumps(crash[key])[:3000])
images = crash.get("usedImages", [])
thread = crash["threads"][crash.get("faultingThread", 0)]
print("faulting thread", crash.get("faultingThread"), thread.get("queue"))
for frame in thread.get("frames", [])[:40]:
    image = images[frame["imageIndex"]].get("name", "?") if frame.get("imageIndex", -1) < len(images) else "?"
    print(f"  {image:28} {frame.get('symbol', hex(frame.get('imageOffset', 0)))}")
PY
    fi
    exit 1
fi
cat "$OUT/result.json"
python3 - "$OUT/result.json" "$EXPECTED" "$SPEAKERS" "$PAGE" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
speakers = int(sys.argv[3])
page = sys.argv[4]
assert result["status"] == "completed", result
assert sys.argv[2].lower() in result["text"].lower(), result["text"]
# skipped when their models are not installed; re-checking runs only in Maximum Accuracy
optional = set() if speakers else {"diarize", "align", "retranscribe"}
for entry in result["stages"]:
    stage, status = entry.split(":")
    assert status == "completed" or (stage in optional and status == "skipped"), result["stages"]
assert result["words"] > 0, result  # word timings reach the app (seek and highlight need them)
if speakers:
    assert len(result["speakers"]) == speakers, result["speakers"]
    assert result["aligned_words"] >= 0.7 * result["words"], result
    assert result["renamed"] == "Diane" and result["after_undo"] == "Speaker 1" and result["can_redo"], result
    assert result["recheck_stages"] == ["prepare:completed", "retranscribe:completed", "finalize:completed"], result
    assert result["rechecked"] == 2 and result["recheck_summary"].startswith("Re-check 2 passages"), result
if page:
    assert set(result["exports"]) == {"txt", "srt", "vtt", "json", "csv", "md"}, result["exports"]
    assert all(size > 0 for size in result["exports"].values()), result["exports"]
    assert result["search"]["hits"] >= 1 and result["queue_paused"] is False, result
    imported = result["import"]
    assert imported["stages"][0] == "download:completed" and imported["has_media"], imported
    assert all(s.split(":")[1] in ("completed", "skipped") for s in imported["stages"]), imported
    assert imported["captions"] == ["manual"], imported
    assert sys.argv[2].lower() in imported["text"].lower(), imported
    saved = result["download_only"]
    assert saved["stages"] == ["download:completed", "save:completed"] and saved["status"] == "new", saved
    assert saved["source_in_folder"] and "JFK talk (1).en.srt" in saved["files"], saved
    assert any(f.startswith("JFK talk (1).") and not f.endswith(".srt") for f in saved["files"]), saved
    print("stage 4 checks passed: exports", result["exports"], "search", result["search"],
          "download only", saved["files"])
print("self-test passed:", result["segments"], "segment(s), language", result["language"],
      "speakers", result.get("speakers"), "aligned words", result.get("aligned_words"), "/", result.get("words"))
PY
if pgrep -f "$APP/Contents/Resources/python/bin/python3 -I -m verbatim_engine" >/dev/null; then
    echo "error: engine still running after the app quit" >&2; exit 1
fi
if [[ -f "$OUT/window.png" ]]; then
    echo "----BEGIN WINDOW PNG ($BACKEND)----"
    base64 -b 120 -i "$OUT/window.png"
    echo "----END WINDOW PNG----"
fi
