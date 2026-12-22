"""A small simulated drive with speeds that are known exactly.

Real footage with measured speeds of every other vehicle doesn't exist for
this project, so the speed maths is checked against a drive where the truth is
an input: a road with textured ground and walls, a camera car, and other road
users, seen through a plain pinhole camera.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.perception.detect_track import TrackPoint

SIZES = {"car": (1.8, 1.5), "truck": (2.5, 3.0), "bus": (2.5, 3.1), "motorcycle": (0.8, 1.2), "pedestrian": (0.5, 1.65)}
WALL_M = 9.0


@dataclass
class Vehicle:
    track_id: int
    x: float  # metres to the right of the road's middle, at t = 0
    z: float  # metres down the road, at t = 0
    vz: float = 0.0  # over the road; negative = towards the camera car
    vx: float = 0.0
    kind: str = "car"
    height: float | None = None  # a taller or lower one than usual

    @property
    def size(self) -> tuple[float, float]:
        w, h = SIZES[self.kind]
        return w, self.height or h


@dataclass
class Drive:
    vehicles: list[Vehicle]
    speed: Callable[[float], float] = lambda t: 14.0  # the camera car, m/s
    yaw_rate: Callable[[float], float] = lambda t: 0.0  # rad/s, right = positive
    seconds: float = 6.0
    fps: float = 15.0
    width: int = 1280
    height: int = 720
    focal: float = 0.7 * 1280
    mount: float = 1.3
    poses: list[tuple[float, float, float]] = field(default_factory=list)  # x, z, yaw of the camera per frame

    def __post_init__(self):
        x = z = yaw = 0.0
        steps = 8
        for i in range(int(self.seconds * self.fps)):
            self.poses.append((x, z, yaw))
            for k in range(steps):
                t, dt = (i + k / steps) / self.fps, 1 / self.fps / steps
                yaw += self.yaw_rate(t) * dt
                x += self.speed(t) * np.sin(yaw) * dt
                z += self.speed(t) * np.cos(yaw) * dt

    def seen(self, v: Vehicle, i: int) -> tuple[float, float]:
        """(metres to the right, metres ahead) of the camera at frame i."""
        cx, cz, yaw = self.poses[i]
        dx, dz = v.x + v.vx * i / self.fps - cx, v.z + v.vz * i / self.fps - cz
        return dx * np.cos(yaw) - dz * np.sin(yaw), dx * np.sin(yaw) + dz * np.cos(yaw)

    def box(self, v: Vehicle, i: int) -> list[float] | None:
        x, z = self.seen(v, i)
        if z < 2.0:
            return None
        (w, h), px = v.size, self.focal / z
        box = [
            self.width / 2 + (x - w / 2) * px,
            self.height / 2 + (self.mount - h) * px,
            self.width / 2 + (x + w / 2) * px,
            self.height / 2 + self.mount * px,
        ]
        inside = box[2] > 0 and box[0] < self.width and box[1] < self.height
        return [max(0, box[0]), max(0, box[1]), min(self.width, box[2]), min(self.height, box[3])] if inside else None

    def tracks(self, jitter_px: float = 1.0, seed: int = 0) -> list[TrackPoint]:
        """What a detector would report: every box, its edges off by about jitter_px."""
        rng, out = np.random.default_rng(seed), []
        for i in range(len(self.poses)):
            for v in self.vehicles:
                box = self.box(v, i)
                if box is not None and box[3] - box[1] >= 8:
                    noisy = [float(e + n) for e, n in zip(box, rng.normal(0, jitter_px, 4))]
                    out.append(TrackPoint(i, i / self.fps, v.track_id, 2, v.kind, noisy, 0.9))
        return out

    def video(self, path: str, scale: float = 0.5) -> str:
        """The drive as a video file, at scale times the size of its boxes."""
        w, h, f = int(self.width * scale), int(self.height * scale), self.focal * scale
        rng = np.random.default_rng(7)
        surface = cv2.GaussianBlur(rng.integers(0, 256, (1024, 1024), np.uint8), (0, 0), 1.6)
        surface = cv2.normalize(surface, None, 40, 215, cv2.NORM_MINMAX)
        coats = {v.track_id: cv2.resize(rng.integers(20, 235, (12, 14), np.uint8), (140, 120), interpolation=cv2.INTER_CUBIC) for v in self.vehicles}
        px, py = np.meshgrid((np.arange(w) - w / 2) / f, (np.arange(h) - h / 2) / f)
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        for i, (cx, cz, yaw) in enumerate(self.poses):
            rx, rz = px * np.cos(yaw) + np.sin(yaw), -px * np.sin(yaw) + np.cos(yaw)
            with np.errstate(divide="ignore", invalid="ignore"):
                ground = np.where(py > 1e-4, self.mount / py, np.inf)
                wall = np.where(rx > 0, (WALL_M - cx) / rx, np.where(rx < 0, (-WALL_M - cx) / rx, np.inf))
            wall = np.where(wall > 0, wall, np.inf)
            reach = np.minimum(np.minimum(ground, wall), 400.0)
            along, across = cz + rz * reach, np.where(ground < wall, cx + rx * reach, 60 + py * reach)
            frame = cv2.remap(surface, ((across * 12) % 1023).astype(np.float32), ((along * 12) % 1023).astype(np.float32), cv2.INTER_LINEAR)
            # Far away, the pattern is finer than a pixel and only flickers.
            haze = np.clip((reach - 40) / 60, 0, 1)
            frame = (frame * (1 - haze) + 128 * haze).astype(np.uint8)
            for v in sorted(self.vehicles, key=lambda v: -self.seen(v, i)[1]):
                box = self.box(v, i)
                if box is None:
                    continue
                x1, y1, x2, y2 = (e * scale for e in box)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                coat = coats[v.track_id]
                m = np.float32([[(x2 - x1) / coat.shape[1], 0, x1], [0, (y2 - y1) / coat.shape[0], y1]])
                mask = cv2.warpAffine(np.full_like(coat, 255), m, (w, h))
                frame = np.where(mask > 127, cv2.warpAffine(coat, m, (w, h), flags=cv2.INTER_LINEAR), frame)
            out.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        out.release()
        return path
