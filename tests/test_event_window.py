import cv2
import numpy as np

from app.events.event_window import POST_S, PRE_S, window_around
from app.kinematics.sensor_log import SensorSample, detect_impact
from app.preprocessing.cut import cut_segment


def _write_clip(path, frames=40, fps=10.0, size=(160, 120)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        out.write(np.full((size[1], size[0], 3), (i * 3) % 255, dtype=np.uint8))
    out.release()


def _imu_log(spike_at=None, spike=40.0, n=200, noise=0.3):
    rng = np.random.default_rng(0)
    samples = []
    for i in range(n):
        t = i * 0.1
        ax = rng.normal(0, noise)
        if spike_at is not None and abs(t - spike_at) < 1e-9:
            ax = spike
        samples.append(SensorSample(t=t, imu_ax=float(ax), imu_ay=0.0, imu_az=9.81))
    return samples


def test_window_is_a_minute_before_and_15s_after():
    w = window_around(120.0, 300.0, "sensor_log")
    assert (w.start_s, w.end_s, w.center_s) == (120.0 - PRE_S, 120.0 + POST_S, 120.0)
    assert w.confidence == "high"


def test_window_is_clamped_to_the_clip():
    w = window_around(20.0, 30.0, "user")
    assert (w.start_s, w.end_s) == (0.0, 30.0)
    assert w.confidence == "medium"


def test_detect_impact_finds_a_clear_imu_spike():
    impact = detect_impact(_imu_log(spike_at=12.3))
    assert impact is not None
    assert abs(impact.t - 12.3) < 1e-6
    assert impact.method == "imu_spike" and impact.peak_g > 3


def test_detect_impact_ignores_an_ordinary_bumpy_drive():
    # Pothole-sized bump: well inside normal driving.
    assert detect_impact(_imu_log(spike_at=5.0, spike=2.0)) is None
    assert detect_impact(_imu_log()) is None


def test_detect_impact_falls_back_to_a_sharp_speed_drop_without_imu():
    samples = [SensorSample(t=t, obd_speed_mps=v) for t, v in [(0, 15), (1, 15), (2, 15), (2.5, 2), (3, 0)]]
    impact = detect_impact(samples)
    assert impact is not None and impact.method == "speed_drop" and impact.t == 2.5
    gentle = [SensorSample(t=t, obd_speed_mps=v) for t, v in [(0, 15), (5, 10), (10, 0)]]
    assert detect_impact(gentle) is None


def test_cut_segment_keeps_only_the_window(tmp_path):
    src, dst = tmp_path / "clip.mp4", tmp_path / "seg.mp4"
    _write_clip(src, frames=100)  # 10 s at 10 fps
    cut_segment(str(src), str(dst), 2.0, 5.0)
    cap = cv2.VideoCapture(str(dst))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert 29 <= frames <= 31  # 2.0 s .. 5.0 s inclusive at 10 fps
