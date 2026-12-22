def clock(seconds: float | None) -> str:
    """Seconds -> m:ss.s, the format people use to scrub a video."""
    if seconds is None:
        return "–"
    tenths = round(max(0.0, seconds) * 10)  # rounded first, so that 59.97 s is 1:00.0 and not 0:60.0
    return f"{tenths // 600}:{tenths % 600 / 10:04.1f}"
