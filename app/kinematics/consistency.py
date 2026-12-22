"""Does the speed in the sensor log fit what the video shows?

The usual way a log goes wrong is not a bad sensor but the wrong file: a log
from another drive, or one that starts at another moment. The video can't
measure the camera car's speed, but it does show whether the car moves at
all, and whether it speeds up and slows down when the log says so.
"""

from dataclasses import dataclass
from statistics import median

import numpy as np

from app.kinematics.ego import EgoMotionPoint, ego_speed_at

STILL_MPS = 0.3
MOVING_MPS = 3.0
# Movement of the background, in picture widths per second.
STILL_FLOW = 0.006
MOVING_FLOW = 0.05
# A contradiction must last this long: a short one is a passing shadow, or a car pulling away.
MIN_CONFLICT_S = 3
# With a speed that changes this much, the background has to change along with it.
MIN_SPEED_RANGE_MPS = 4.0
MIN_SECONDS = 12
MIN_AGREEMENT = 0.1


@dataclass
class LogConflict:
    start_s: float
    end_s: float
    # "log_moves" | "video_moves" | "unrelated". From measure.fit_scale: "log_too_fast" | "log_too_slow" | "log_unsteady"
    kind: str


def _ranks(values: list[float]) -> np.ndarray:
    return np.argsort(np.argsort(values)).astype(float)


def find_log_conflict(ego: list[EgoMotionPoint] | None, scene: list[tuple[float, float]]) -> LogConflict | None:
    """The longest stretch where log and video contradict each other, or the
    whole clip when the two simply don't follow each other. None when they
    fit, or when there is too little to tell."""
    if not ego or not scene:
        return None
    by_second: dict[int, list[float]] = {}
    for t, moved in scene:
        by_second.setdefault(int(t), []).append(moved)
    rows = []  # (second, logged speed, movement in the video)
    for second, moved in sorted(by_second.items()):
        measured = ego_speed_at(ego, second + 0.5)
        if measured is not None:
            rows.append((second, measured.speed_mps, median(moved)))

    best: LogConflict | None = None
    for kind, clashes in (
        ("log_moves", lambda v, m: v >= MOVING_MPS and m <= STILL_FLOW),
        ("video_moves", lambda v, m: v <= STILL_MPS and m >= MOVING_FLOW),
    ):
        run: list[int] = []
        for second, speed, moved in [*rows, (None, 0.0, 0.0)]:
            if second is not None and clashes(speed, moved) and (not run or second == run[-1] + 1):
                run.append(second)
                continue
            if len(run) >= MIN_CONFLICT_S and (best is None or len(run) > best.end_s - best.start_s):
                best = LogConflict(run[0], run[-1] + 1, kind)
            run = [second] if second is not None and clashes(speed, moved) else []
    if best:
        return best

    speeds, moves = [r[1] for r in rows], [r[2] for r in rows]
    if len(rows) >= MIN_SECONDS and max(speeds) - min(speeds) >= MIN_SPEED_RANGE_MPS and max(moves) > 2 * min(moves):
        if float(np.corrcoef(_ranks(speeds), _ranks(moves))[0, 1]) < MIN_AGREEMENT:
            return LogConflict(rows[0][0], rows[-1][0] + 1, "unrelated")
    return None
