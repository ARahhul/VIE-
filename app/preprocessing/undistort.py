"""Lens undistortion — runs before every other vision step.

Non-negotiable per the architecture notes: a homography (Phase 4) fitted to
a warped ground plane produces speeds that look plausible but are wrong.
Without a calibrated DeviceProfile for the source device, this is a no-op
passthrough rather than a guess.

Two lens models: "fisheye" (4 numbers, wide dashcam lenses) and "standard"
(5 or more numbers, OpenCV's usual model, which is what the Raspberry Pi
rig's own checkerboard calibration writes for its webcams).
"""

import shutil

import cv2
import numpy as np

from app.db.models import DeviceProfile
from app.kinematics.camera import lens_matrix


def _lens(profile: DeviceProfile | None, width: int, height: int) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """(camera matrix, distortion numbers, is it a fisheye lens)."""
    coeffs = (profile.fisheye_coeffs if profile is not None else None) or {}
    k = lens_matrix(profile, width, height)
    if k is None or not coeffs.get("D"):
        return None
    d = np.array(coeffs["D"], dtype=np.float64).ravel()
    fisheye = coeffs.get("model", "fisheye") == "fisheye"
    if (fisheye and d.size != 4) or (not fisheye and d.size not in (4, 5, 8, 12, 14)):
        return None
    return k, d, fisheye


def _new_matrix(k: np.ndarray, d: np.ndarray, fisheye: bool, size: tuple[int, int]) -> np.ndarray:
    if fisheye:
        return cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(k, d, size, np.eye(3), balance=0.0)
    return cv2.getOptimalNewCameraMatrix(k, d, size, 0)[0]


def matrix_after_undistort(profile: DeviceProfile | None, width: int, height: int) -> np.ndarray | None:
    """The camera matrix the undistorted video has: straightening the picture
    also changes its focal length. None when it wasn't undistorted."""
    lens = _lens(profile, width, height)
    return None if lens is None else _new_matrix(*lens, (width, height))


def undistort_video(input_path: str, output_path: str, device_profile: DeviceProfile | None) -> bool:
    """Writes an undistorted copy to output_path. Returns whether it actually undistorted."""
    cap = cv2.VideoCapture(input_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open {input_path} for undistortion")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        lens = _lens(device_profile, width, height)
        if lens is None:
            cap.release()
            shutil.copyfile(input_path, output_path)
            return False
        k, d, fisheye = lens
        new_k = _new_matrix(k, d, fisheye, (width, height))
        make_map = cv2.fisheye.initUndistortRectifyMap if fisheye else cv2.initUndistortRectifyMap
        map1, map2 = make_map(k, d, np.eye(3), new_k, (width, height), cv2.CV_16SC2)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR))
        finally:
            writer.release()
        return True
    finally:
        cap.release()
