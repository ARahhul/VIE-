# VigilNetra investigation engine

Upload a dashcam clip of an accident. VigilNetra cuts out the minute before it and the 15 seconds after it, follows every
road user, measures distances and speeds, lets an AI model describe what happened, checks every statement of that
description against the measurements, and shows the result: the video with everything marked in it, all events and
measurements on one time line, and a PDF report.

It describes. It never says who was at fault.

- [Start it](#start-it)
- [Use it](#use-it)
- [How it works](#how-it-works)
- [Settings](#settings)
- [Demo, tests and benchmark](#demo-tests-and-benchmark)
- [What the numbers are worth](#what-the-numbers-are-worth)
- [When something goes wrong](#when-something-goes-wrong)

## Start it

### With Docker

```bash
cp .env.example .env      # then fill in GEMINI_API_KEY, or set VIDEO_LLM_BACKEND=none
docker compose up --build
```

Open http://localhost:8080. The first build downloads a few gigabytes (PyTorch).

Uploads, reports and the database are kept in Docker volumes. `docker compose down` keeps them, `docker compose down -v`
deletes them.

### Without Docker

You need Python 3.11 and Node 22.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows. Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then fill it in, see Settings
uvicorn app.main:app --port 8007
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The page expects the engine on port 8007; set `VIE_API` to use another address, for example
`VIE_API=http://localhost:8000 npm run dev`.

The detector's weights (`yolo11n.pt`, 5 MB) are downloaded the first time a clip is analysed.

## Use it

### Upload a clip

| Field | |
|---|---|
| Video clip | MP4, MOV, AVI or MKV, up to 500 MB, half a second to ten minutes |
| Sensor log | JSON, optional. Its impact marks the accident. |
| When does the accident happen? | `1:23` or seconds. Needed when there is no sensor log; wins over the log when both are given. |
| Driver camera | Optional second clip, facing the driver. It has to start at the same moment as the main clip. |
| Device ID | Optional. Which camera recorded the clip, see [Cameras](#cameras-and-lens-files). |

After the upload the page shows every step as it runs. It can be closed; its address keeps the result.

**Run it again** on a finished report analyses the stored clip once more, for example after a camera was measured. The
old report stays until the new one is complete. It also stays if the AI model can't write an account this time.

### Sensor log

A JSON list with one object per reading. Only `t`, the seconds since the start of the video, is required.

```json
[
  {"t": 0.00, "imu_ax": 0.1, "imu_ay": -0.2, "imu_az": 9.8},
  {"t": 0.02, "obd_speed_mps": 12.3, "gps_speed_mps": 12.1, "gps_lat": 12.97, "gps_lon": 77.59},
  {"t": 1.50, "depth_m": 1.42},
  {"t": 4.10, "impact_switch": "front"}
]
```

| Field | Unit | Used for |
|---|---|---|
| `obd_speed_mps`, `gps_speed_mps` | m/s, not km/h | the camera car's own speed, which turns other speeds into road speeds |
| `imu_ax`, `imu_ay`, `imu_az` | m/s², with gravity | finding the impact, the shake curve |
| `impact_switch` | `front`, `back`, `left`, `right` | the moment of the accident; wins over the IMU |
| `depth_m` | m | the measured distance straight ahead |
| `gps_lat`, `gps_lon` | degrees | the camera car's speed, from one position to the next, when no speed was logged |

If the log's speed contradicts what the video shows, the report says so and leaves the speeds out of the pictures.

### Recordings from the Raspberry Pi rig

Switch the rig on in the same Wi-Fi and press **Connect to Raspberry Pi** on the upload page. It lists the recordings,
plays them, and takes video and sensor log over into the upload form. `PI_ADDRESS` sets the address the page starts with.
The rig's own code is in a separate repository.

### Cameras and lens files

Every speed has a possible error, and most of it comes from not knowing the camera. On **Cameras** you can store, per
device ID, its height above the road, its tilt, and its measured lens.

The rig's stereo calibration already contains its lens:

```bash
python scripts/profile_from_rig.py path/to/stereo_calibration.npz --height 1.2 --tilt 5
```

Choose the resulting `rig_lens.json` under Cameras → Edit → Lens file. A lens stays the same when the camera is moved or
turned; height and tilt don't.

For another camera, calibrate it with a checkerboard in OpenCV and write the same fields:

```json
{
  "intrinsics": {"K": [[638, 0, 319], [0, 629, 239], [0, 0, 1]], "width": 640, "height": 480},
  "fisheye_coeffs": {"model": "standard", "D": [0.006, 0.029, 0.0, 0.0, -0.335]}
}
```

`"model": "standard"` is OpenCV's usual lens model, `"fisheye"` its model for very wide lenses (4 numbers in `D`).

## How it works

```
upload → cut → clean → detect and track → measure → AI account → claim check → driver camera → report
```

| Step | What it does | Code |
|---|---|---|
| Cut | 60 s before to 15 s after the accident; everything later sees only this part | `app/events`, `app/preprocessing/cut.py` |
| Clean | takes out lens distortion, steadies the picture, enlarges it if it is poor, 15 frames a second | `app/preprocessing` |
| Detect and track | YOLO11 and ByteTrack: a box and a number for every road user in every frame | `app/perception` |
| Measure | distance from the known size of a vehicle class (or the road plane, with a measured camera height), relative speed from how the distance changes, checked against optical flow; plus the camera car's speed from the log | `app/kinematics` |
| AI account | a video model gets the cut clip with the boxes drawn in, and the measurements | `app/llm` |
| Claim check | every statement is compared with tracks, times, speeds and distances; judging words are taken out; what doesn't hold is marked "not verified" | `app/verification` |
| Driver camera | fixed questions about eyes, hands and head; only answers from a list are accepted | `app/events/driver_state.py` |
| Report | PDF and page are built from the same data, so they always say the same | `app/report` |

The steps are nodes of a LangGraph graph (`app/graph`). One investigation runs at a time; the others wait in a queue.

Everything about an investigation lies in `uploads/<id>/`: the uploaded files, the cut and cleaned video, `tracks.json`,
`kinematics.json`, `narrative.json`, `report.pdf`, and `review/` with what the page needs. A second run has its own folder
in there, `run_<number>/`.

### API

`http://localhost:8007/docs` (Docker: port 8000) has the full description. The most useful calls:

| | |
|---|---|
| `POST /ingest` | form fields `video`, `sensor_log`, `driver_video`, `incident_time`, `device_id` → `incident_id` |
| `GET /incidents`, `GET /incidents/{id}` | all investigations; one with the state of every step |
| `GET /incidents/{id}/report` | the PDF |
| `GET /incidents/{id}/page`, `/boxes`, `/video`, `/driver-video`, `/stills/{n}` | what the report page is made of |
| `POST /incidents/{id}/rerun` | run it again |
| `GET /device-profiles`, `PUT` and `DELETE /device-profiles/{id}` | cameras |
| `GET /health` | is the engine up, and is an AI model set up |

Errors are JSON: `detail` is a sentence for people, `code` a fixed word for programs.

The API has no login. Run it on your own computer or network, not openly on the internet.

## Settings

Copy `.env.example` to `.env`. The file is ignored by git: never commit it.

| Setting | |
|---|---|
| `VIDEO_LLM_BACKEND` | `gemini`, `qwen_vl`, `nvidia_nim` or `none`. With `none` reports have tracking, speeds and sensor data but no written account. |
| `GEMINI_API_KEY`, `GEMINI_BASE_URL`, `GEMINI_MODEL` | key, address and model name at an OpenAI-compatible gateway |
| `DATABASE_URL` | SQLite by default. For Postgres: `postgresql://user:password@host:5432/name` |
| `UPLOAD_DIR` | where clips and reports are kept |
| `PI_ADDRESS` | the Raspberry Pi's address in your Wi-Fi |
| `LANGFUSE_…`, `LANGCHAIN_…` | optional tracing. Prompts and answers then also go to that service. |

A prompt that was stored in Langfuse under the same name is used instead of the one in `app/llm/prompts.py`.

## Demo, tests and benchmark

**Demo.** With the engine running:

```bash
VIE_HOST=http://localhost:8007 scripts/demo.sh ride.mp4 1:23
```

It uploads the clip, prints the steps, and saves the PDF. Without a clip it makes one with a moving rectangle, which only
shows that the pipeline runs.

**Tests.**

```bash
pip install -r requirements-dev.txt
pytest
cd frontend && npm run lint && npm run build
```

The tests use their own database and folder and never call an AI model.

**Benchmark.** Times every step, and with `--ai` counts how many of the AI's statements held against the measurements:

```bash
python scripts/benchmark.py path/to/clips --times times.csv
```

`times.csv` has the columns `clip,incident_time`. The table of the [Car Crash Dataset](https://github.com/Cogito2012/CarCrashDataset)
works as it is.

Measured on 2026-12-23 on a PC with 16 CPU threads, without a graphics card and without the AI model, for 15 clips of
that dataset (5 seconds, 1280×720). All 15 finished.

| | Median time per clip | Range |
|---|---|---|
| Picture good enough as it is (8 clips) | 9 s | 8 to 9 s |
| Poor picture, enlarged first (7 clips) | 20 s | 17 to 24 s |

With the AI model there is one full run so far: the 75 seconds around an accident, in a 720×480 clip, took four minutes,
81 seconds of them for the AI model. All 15 statements of its account held. One clip is no measure of quality; run the
benchmark with `--ai` on clips of your own to get one.

**Load test.** `locust -f locustfile.py --host http://localhost:8007` uploads clips from many users at once.

## What the numbers are worth

- **Speeds without a sensor log** only say how fast somebody moved against the camera car. The report says so everywhere.
- **The possible error (±)** covers the size of the vehicle, the lens, and the scatter of the readings. With an unknown
  lens it is large. Cars parked along the road can give the lens away: if enough of them are passed, the engine uses them.
- **How it was checked.** `tests/drive_sim.py` simulates drives in which every speed is known. With a known lens, the
  median speed of each vehicle comes out within 1.5 m/s of the true one, and at least 80% of the readings lie inside their
  stated error. There is no such check against real traffic yet: no footage with measured real speeds was available.
- **The written account** comes from an AI model. The claim check finds invented vehicles, times, speeds and distances. It
  can't find a wrong colour, or a wrong reading of a gesture.
- **Enlarging a poor picture** is ordinary resizing (Lanczos), not a neural network. It helps the detector with small
  road users; it doesn't bring back detail.

A report is a draft for people who investigate, not a certified forensic document.

## When something goes wrong

| What you see | What to do |
|---|---|
| "Can't reach the investigation engine" | Start the engine, or check that `VIE_API` points at it. |
| "The budget or credit of the AI account is used up" | Raise it on the provider's website, then run the investigation again. |
| A report without a written account | The page says why. `GET /health` shows whether an AI model is set up. |
| "The sensor log and the video don't fit together" | Check that both are from the same drive and start at the same moment, and that speeds are in m/s. |
| The video can't be shown on the page | Browsers need H.264. Install `ffmpeg` (Docker has it); on Windows the system's own encoder is used. |
| "The server restarted before this investigation finished" | Press **Run it again**. The queue lives in memory. |
