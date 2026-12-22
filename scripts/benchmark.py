"""Runs clips through the same pipeline as the website and writes one row per
clip: how long each stage took, what was found, and how many of the AI's
statements held against the measurements.

    python scripts/benchmark.py path/to/clips --times times.csv
    python scripts/benchmark.py path/to/clips --times Crash_Table.csv --ai

Only the part around the accident is analysed, so every clip needs its accident
time. It comes from a sensor log next to the clip (ride.mp4 and ride.json or
ride_sensor_log.json) or from --times, which is either

  - a CSV with the columns clip and incident_time (seconds, or 1:23), or
  - the table of the Car Crash Dataset (Crash_Table.csv), which labels every
    picture of its clips.

A clip without a time is left out, and the script says so.

The AI model is only used with --ai: every clip then costs credits. The
database, the videos and the reports of the run go to a folder of their own
(--work), never to the website's.
"""

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

VIDEO_ENDINGS = (".mp4", ".mov", ".avi", ".mkv")
CRASH_DATASET_FPS = 10.0


def _seconds(text: str) -> float:
    minutes, _, seconds = text.strip().rpartition(":")
    return (float(minutes) * 60 if minutes else 0.0) + float(seconds)


def _key(name: str) -> str:
    """"ride.mp4" -> "ride", "C_000001.mp4" -> "000001": the dataset's table leaves the C_ out."""
    return re.sub(r"^C_(?=\d+$)", "", Path(name).stem)


def accident_times(path: Path) -> dict[str, float]:
    times: dict[str, float] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if "vidname" in row:
                labels = [row[k] for k in row if k and k.startswith("frame_")]
                if "1" in labels:
                    times[_key(row["vidname"])] = labels.index("1") / CRASH_DATASET_FPS
            elif row.get("clip") and row.get("incident_time"):
                times[_key(row["clip"])] = _seconds(row["incident_time"])
    return times


def verified_share(narrative_path: Path) -> tuple[int, int]:
    """(statements that held against tracks and measurements, all statements)."""
    data = json.loads(Path(narrative_path).read_text(encoding="utf-8"))
    said = [*data.get("claims", []), *data.get("conditions", [])]
    return sum(bool(s.get("grounded", True)) for s in said), len(said)


def _sensor_log(clip: Path) -> Path | None:
    found = (clip.with_suffix(".json"), clip.with_name(f"{clip.stem}_sensor_log.json"))
    return next((p for p in found if p.is_file()), None)


def _run(clip: Path, incident_t: float, source: str, log: Path | None) -> dict:
    from app.db.base import SessionLocal
    from app.db.models import Incident, ReportJob, VideoAsset
    from app.graph.build import compiled_graph
    from app.jobs.progress import steps
    from app.jobs.queue import initial_state
    from app.core.validation import validate_video_file

    facts = validate_video_file(clip)
    row = {"clip": clip.name, "accident_at_s": round(incident_t, 2), "located_by": source}
    if not facts.is_valid:
        return {**row, "error": facts.error}
    with SessionLocal() as db:
        incident = Incident(device_id=None)
        db.add(incident)
        db.flush()
        asset = VideoAsset(
            incident_id=incident.id, file_path=str(clip), original_filename=clip.name, size_bytes=clip.stat().st_size,
            duration_s=facts.duration_s, width=facts.width, height=facts.height, fps=facts.fps, is_valid=True,
            incident_time_s=incident_t, incident_time_source=source,
        )
        db.add(asset)
        db.flush()
        job = ReportJob(incident_id=incident.id, video_asset_id=asset.id, status="running")
        db.add(job)
        db.commit()

        started = time.perf_counter()
        result = compiled_graph.invoke(initial_state(asset, job, None, str(log) if log else None))
        total = time.perf_counter() - started

        db.refresh(asset)
        db.refresh(job)
        analysed = (asset.event_window_end_s or 0) - (asset.event_window_start_s or 0)
        held, said = verified_share(asset.narrative_path) if asset.narrative_available else (0, 0)
        return {
            **row,
            "error": result.get("error"),
            "resolution": f"{facts.width}x{facts.height}",
            "analysed_s": round(analysed, 1),
            "total_s": round(total, 1),
            **{f"{s['name']}_s": s["seconds"] for s in steps(job, with_driver=False)},
            "quality_before": asset.quality_score_pre,
            "upscaled": asset.was_upscaled,
            "road_users": asset.num_tracks,
            "speeds": asset.kinematics_method,
            "statements": said,
            "verified": held,
            "ai_problem": asset.narrative_error,
            "report": bool(asset.report_path),
        }


def _summary(rows: list[dict]) -> str:
    done = [r for r in rows if not r.get("error")]
    lines = [f"{len(done)} of {len(rows)} clips finished."]
    if done:
        lines.append(f"Median time per clip: {statistics.median(r['total_s'] for r in done):.0f} s, slowest {max(r['total_s'] for r in done):.0f} s.")
        speed = statistics.median(r["total_s"] / r["analysed_s"] for r in done if r["analysed_s"])
        lines.append(f"Median: {speed:.1f} s of work for each second of video.")
        stages = {k: statistics.median(r[k] or 0 for r in done) for k in done[0] if k.endswith("_s") and k not in ("accident_at_s", "analysed_s", "total_s")}
        lines += [f"  {name[:-2]}: {seconds:.1f} s" for name, seconds in stages.items()]
        said, held = sum(r["statements"] for r in done), sum(r["verified"] for r in done)
        if said:
            lines.append(f"Statements that held against the measurements: {held} of {said} ({held / said:.0%}).")
        without = sum(1 for r in done if r["ai_problem"])
        if without:
            lines.append(f"Reports without a written account: {without}. First reason: {next(r['ai_problem'] for r in done if r['ai_problem'])}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", type=Path, help="folder with the clips")
    parser.add_argument("--times", type=Path, help="CSV with the accident times")
    parser.add_argument("--limit", type=int, help="only the first so many clips")
    parser.add_argument("--ai", action="store_true", help="also ask the AI model set up in .env (costs credits)")
    parser.add_argument("--out", type=Path, default=Path("benchmark_results.csv"))
    parser.add_argument("--work", type=Path, help="folder for the run's own files (default: benchmark_files next to --out)")
    args = parser.parse_args()

    clips = sorted(p.resolve() for p in args.clips.iterdir() if p.suffix.lower() in VIDEO_ENDINGS)[: args.limit]
    if not clips:
        sys.exit(f"No video clips in {args.clips}.")
    times = accident_times(args.times) if args.times else {}

    # Settings are read once, when app.* is first imported, so these come before that.
    work = (args.work or args.out.with_name("benchmark_files")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.environ["DATABASE_URL"] = f"sqlite:///{(work / 'benchmark.db').as_posix()}"
    os.environ["UPLOAD_DIR"] = str(work / "uploads")
    if not args.ai:
        os.environ["VIDEO_LLM_BACKEND"] = "none"

    from app.core.tracing import configure_tracing
    from app.db.base import init_db
    from app.kinematics.sensor_log import detect_impact, load_sensor_log

    if args.ai:
        configure_tracing()  # before app.llm.backends is imported: its @observe decorators read the environment
    init_db()

    rows = []
    for i, clip in enumerate(clips, 1):
        log = _sensor_log(clip)
        impact = detect_impact(load_sensor_log(str(log))) if log else None
        incident_t = times.get(_key(clip.name), impact.t if impact else None)
        if incident_t is None:
            print(f"[{i}/{len(clips)}] {clip.name}: left out, no accident time")
            continue
        source = "user" if _key(clip.name) in times else "sensor_log"
        print(f"[{i}/{len(clips)}] {clip.name} ...", end=" ", flush=True)
        rows.append(_run(clip, incident_t, source, log))
        print(rows[-1].get("error") or f"{rows[-1]['total_s']} s")
    if not rows:
        sys.exit("No clip has an accident time. Give them with --times (see --help).")

    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{_summary(rows)}\nWrote {args.out}.")


if __name__ == "__main__":
    main()
