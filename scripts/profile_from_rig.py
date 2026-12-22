"""Makes a lens file for the Cameras page out of the Raspberry Pi rig's stereo
calibration (stereo_calibration.npz, written by run_stereo_calibration.py).

    python scripts/profile_from_rig.py path/to/stereo_calibration.npz --height 1.2 --tilt 5

The rig's recordings are the left webcam's picture, so that lens is used.
The calibration may have been measured at a smaller picture size than the
recordings have. mode_map.json (from the rig's mode_map.py, looked for next to
the calibration) says how the two sizes relate; without it, the whole sensor
is taken to be scaled to the new size.

Then open Cameras on the site, add or edit the camera, and choose the file.
Enter the camera's ID as "Device ID" when you upload its recordings.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SIDES = {"left": ("mtxL", "distL"), "right": ("mtxR", "distR")}


def _size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"a size looks like 640x480, not {text!r}") from None
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("a size is above 0")
    return width, height


def _scaling(calibrated: tuple[int, int], recorded: tuple[int, int], mode_map: dict | None, side: str) -> np.ndarray:
    """The 3x3 matrix from a pixel of the calibrated picture to the same spot in the recorded one."""
    if calibrated == recorded:
        return np.eye(3)
    if mode_map and tuple(mode_map["calib_size"]) == calibrated and tuple(mode_map["capture_size"]) == recorded:
        return np.vstack([np.array(mode_map[side]["affine"], dtype=float), [0, 0, 1]])
    # The centre of the first pixel is at 0, its edge at -0.5: scaling is about the edges.
    sx, sy = recorded[0] / calibrated[0], recorded[1] / calibrated[1]
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def lens_file(
    calibration: Path,
    side: str = "left",
    size: tuple[int, int] = (640, 480),
    mode_map: Path | None = None,
    height_m: float | None = None,
    tilt_deg: float | None = None,
) -> dict:
    """The content of the lens file: the fields of a camera profile that are known."""
    with np.load(calibration, allow_pickle=False) as data:
        matrix, distortion = SIDES[side]
        missing = {matrix, distortion, "image_size"} - set(data.files)
        if missing:
            raise ValueError(f"{calibration} isn't the rig's calibration: {', '.join(sorted(missing))} is missing")
        k, d = data[matrix].astype(float), data[distortion].astype(float).ravel()
        calibrated = tuple(int(v) for v in data["image_size"])
    found = mode_map or calibration.with_name("mode_map.json")
    sizes = json.loads(found.read_text(encoding="utf-8")) if found.is_file() else None
    k = _scaling(calibrated, size, sizes, side) @ k
    out = {
        "intrinsics": {"K": [[round(v, 4) for v in row] for row in k.tolist()], "width": size[0], "height": size[1]},
        "fisheye_coeffs": {"model": "standard", "D": [round(v, 6) for v in d.tolist()]},
    }
    if height_m is not None:
        out["mount_height_m"] = height_m
    if tilt_deg is not None:
        out["pitch_deg"] = tilt_deg
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--side", choices=SIDES, default="left", help="which webcam (default: left, the one in the recordings)")
    parser.add_argument("--size", type=_size, default=(640, 480), help="picture size of the recordings (default: 640x480)")
    parser.add_argument("--mode-map", type=Path, help="default: mode_map.json next to the calibration")
    parser.add_argument("--height", type=float, help="lens above the road, in metres")
    parser.add_argument("--tilt", type=float, help="degrees; 5 looks 5° down, -5 looks 5° up")
    parser.add_argument("-o", "--out", type=Path, default=Path("rig_lens.json"))
    args = parser.parse_args()
    try:
        content = lens_file(args.calibration, args.side, args.size, args.mode_map, args.height, args.tilt)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Can't make a lens file: {exc}")
    args.out.write_text(json.dumps(content, indent=2), encoding="utf-8")
    k = content["intrinsics"]["K"]
    print(f"Wrote {args.out}: focal length {k[0][0]:.0f} × {k[1][1]:.0f} px at {args.size[0]}x{args.size[1]}.")
    if abs(k[0][0] / k[1][1] - 1) > 0.05:
        print("Warning: webcam pixels are square, so both numbers should be nearly equal. Is --size the size of the recordings?")


if __name__ == "__main__":
    main()
