#!/usr/bin/env bash
# One clip from upload to report, on the command line.
#
#   VIE_HOST=http://localhost:8007 scripts/demo.sh ride.mp4 1:23
#   VIE_HOST=http://localhost:8007 scripts/demo.sh ride.mp4 ride_sensor_log.json
#
# The second argument is when the accident happens, or a sensor log that shows
# it. Without a clip, one with a moving rectangle is made: that only shows that
# the pipeline runs. The engine has to be running at $VIE_HOST (default:
# http://localhost:8000, where Docker puts it).
set -euo pipefail

VIE_HOST="${VIE_HOST:-http://localhost:8000}"
CLIP="${1:-demo_clip.mp4}"
WHEN="${2:-3}"
# "python" first: in an active virtual environment on Windows, python3 is another one.
PYTHON="$(command -v python || command -v python3)"

field() { "$PYTHON" -c "import sys, json; d = json.load(sys.stdin); print($1)"; }

if ! curl -sf "$VIE_HOST/health" >/dev/null; then
  echo "No engine answers at $VIE_HOST. Start it, or set VIE_HOST." >&2
  exit 1
fi

if [ $# -eq 0 ]; then
  if ! "$PYTHON" -c "import cv2" 2>/dev/null; then
    echo "Making a sample clip needs OpenCV. Activate the virtual environment first, or give a clip of your own." >&2
    exit 1
  fi
  echo "Making a sample clip, $CLIP ..."
  "$PYTHON" - "$CLIP" <<'PY'
import sys
import cv2, numpy as np
out = cv2.VideoWriter(sys.argv[1], cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
for i in range(60):
    frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    cv2.rectangle(frame, (40 + i * 6, 260), (160 + i * 6, 340), (0, 0, 200), -1)
    out.write(frame)
out.release()
PY
fi

if [ ! -f "$CLIP" ]; then
  echo "There is no file $CLIP." >&2
  exit 1
fi

if [ -f "$WHEN" ]; then
  EXTRA=(-F "sensor_log=@$WHEN;type=application/json")
else
  EXTRA=(-F "incident_time=$WHEN")
fi

echo "Uploading $CLIP ..."
RESPONSE="$(curl -s -X POST "$VIE_HOST/ingest" -F "video=@$CLIP;type=video/mp4" "${EXTRA[@]}")"
INCIDENT_ID="$(field "d.get('incident_id', '')" <<<"$RESPONSE")"
if [ -z "$INCIDENT_ID" ]; then
  echo "Not accepted: $(field "d.get('detail', d)" <<<"$RESPONSE")" >&2
  exit 1
fi
echo "Investigation $INCIDENT_ID"

LAST=""
while true; do
  STATE="$(curl -s "$VIE_HOST/incidents/$INCIDENT_ID")"
  STATUS="$(field "d['job']['status']" <<<"$STATE")"
  STEP="$(field "next((s['label'] for s in d['job']['steps'] if s['state'] == 'running'), '')" <<<"$STATE")"
  if [ -n "$STEP" ] && [ "$STEP" != "$LAST" ]; then
    echo "  $STEP ..."
    LAST="$STEP"
  fi
  [ "$STATUS" = "completed" ] || [ "$STATUS" = "failed" ] && break
  sleep 1
done

if [ "$STATUS" = "failed" ]; then
  echo "Failed: $(field "d['job']['error']" <<<"$STATE")" >&2
  exit 1
fi
NOTES="$(field "'\n'.join('Note: ' + w for w in d['job']['warnings'])" <<<"$STATE")"
[ -z "$NOTES" ] || echo "$NOTES"

OUT="report_${INCIDENT_ID}.pdf"
curl -sf -o "$OUT" "$VIE_HOST/incidents/$INCIDENT_ID/report"
echo "Saved $OUT. On the website: /report/$INCIDENT_ID"
