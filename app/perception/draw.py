"""Tracked road users drawn into a frame, as "#7 car".

The number is the track_id used everywhere else, so what is said about a road
user can be matched to what is seen of it. The video-LLM's prompt describes
exactly this label, so notes (a speed, for example) are only for people.
"""

import cv2

from app.perception.detect_track import TrackPoint

BOX_COLOURS = [(80, 200, 255), (255, 170, 60), (120, 230, 120), (240, 110, 200), (90, 140, 255), (230, 230, 90)]


# How many label heights a label may move away from its box to find a free spot.
MAX_LABEL_STEPS = 4


def _tag_box(frame, text: str, x: int, y: int, scale: float, thickness: int) -> tuple[int, int, int, int]:
    """The background of a label whose text stands on line y, kept inside the picture's width."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(0, min(x, frame.shape[1] - tw - 4))
    return x, y - th - 3, x + tw + 4, y + base - 1


def _tag(frame, text: str, x: int, y: int, colour, scale: float, thickness: int) -> None:
    x1, y1, x2, y2 = _tag_box(frame, text, x, y, scale, thickness)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, -1)
    cv2.putText(frame, text, (x1 + 2, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _free_line(frame, text: str, box: tuple[int, int, int, int], taken: list, scale: float, thickness: int) -> int | None:
    """Where the label's text can stand without covering another label: right
    above the box, right below it, or a few lines further off."""
    x1, y1, _, y2 = box
    left, top, right, bottom = _tag_box(frame, text, x1, 0, scale, thickness)
    height = bottom - top + 1
    lines = [y1 - 4 - k * height for k in range(MAX_LABEL_STEPS)] + [y2 - top + 1 + k * height for k in range(MAX_LABEL_STEPS)]
    for y in sorted(lines, key=lambda y: min(abs(y - y1), abs(y - y2 - height))):
        if y + top < 0 or y + bottom > frame.shape[0]:
            continue
        if all(right <= a or left >= c or y + bottom <= b or y + top >= d for a, b, c, d in taken):
            return y
    return None


def draw_tracks(frame, points: list[TrackPoint], notes: dict[int, str] | None = None) -> None:
    """notes: text to add after a road user's label, by track_id."""
    w = frame.shape[1]
    thickness = max(1, round(w / 400))
    scale = max(0.4, w / 1600)
    # The nearest road users, whose boxes are the biggest, get the best places for their labels.
    points = sorted(points, key=lambda p: -(p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]))
    for p in points:
        x1, y1, x2, y2 = (int(v) for v in p.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOURS[p.track_id % len(BOX_COLOURS)], thickness)
    taken: list[tuple[int, int, int, int]] = []
    for p in points:
        box = tuple(int(v) for v in p.bbox)
        label, note = f"#{p.track_id} {p.class_name}", (notes or {}).get(p.track_id)
        for text in ([f"{label}, {note}"] if note else []) + [label]:
            y = _free_line(frame, text, box, taken, scale, thickness)
            if y is not None:
                break
        else:  # so crowded that labels cover each other wherever they go
            (_, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            y = max(th + 4, box[1] - 4)
        taken.append(_tag_box(frame, text, box[0], y, scale, thickness))
        _tag(frame, text, box[0], y, BOX_COLOURS[p.track_id % len(BOX_COLOURS)], scale, thickness)


def draw_caption(frame, text: str) -> None:
    """A line in the lower left corner."""
    h, w = frame.shape[:2]
    _tag(frame, text, round(w * 0.01), round(h * 0.98), (235, 235, 235), max(0.45, w / 1500), max(1, round(w / 640)))
