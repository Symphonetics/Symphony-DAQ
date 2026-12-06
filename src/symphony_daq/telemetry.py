from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .bundle import CaptureEvent


@dataclass(slots=True)
class TelemetrySummary:
    event_counts: dict[str, int]
    duration_s: float
    boot_cutoff_s: float
    underruns_boot: int
    underruns_gameplay: int
    trims_boot: int
    trims_gameplay: int
    ols_samples: int
    ols_window_s: tuple[float, float]
    nominal_rate_hz: int
    measured_dac_hz: float | None
    drift_ppm: float | None
    max_jitter_ms: float | None
    p95_jitter_ms: float | None
    callback_frames_median: int | None
    callback_period_ms: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def analyze_telemetry(
    events: list[CaptureEvent],
    *,
    nominal_rate_hz: int = 48000,
    boot_cutoff_s: float = 10.0,
    ols_start_s: float | None = None,
    ols_end_s: float | None = None,
) -> TelemetrySummary:
    counts = {"C": 0, "U": 0, "T": 0, "S": 0}
    if not events:
        return TelemetrySummary(
            counts, 0.0, boot_cutoff_s, 0, 0, 0, 0, 0, (0.0, 0.0),
            nominal_rate_hz, None, None, None, None, None, None,
        )

    t0 = events[0].ns
    duration_s = (events[-1].ns - t0) / 1e9
    u_boot = u_play = t_boot = t_play = 0

    c_frames = sorted(e.frames for e in events if e.kind == "C" and e.frames > 0)
    cb_med = c_frames[len(c_frames) // 2] if c_frames else None
    cb_ms = (cb_med / nominal_rate_hz * 1000.0) if cb_med is not None else None

    for ev in events:
        counts[ev.kind] = counts.get(ev.kind, 0) + 1
        sec = (ev.ns - t0) / 1e9
        if ev.kind == "U":
            if sec < boot_cutoff_s:
                u_boot += 1
            else:
                u_play += 1
        elif ev.kind == "T":
            if sec < boot_cutoff_s:
                t_boot += 1
            else:
                t_play += 1

    lo = ols_start_s if ols_start_s is not None else (15.0 if duration_s >= 25.0 else duration_s * 0.20)
    hi = ols_end_s if ols_end_s is not None else (min(50.0, duration_s * 0.95) if duration_s >= 25.0 else duration_s * 0.90)

    win = [e for e in events if e.kind == "C" and lo <= (e.ns - t0) / 1e9 <= hi]
    measured_hz: float | None = None
    drift_ppm: float | None = None
    max_jitter: float | None = None
    p95_jitter: float | None = None

    if len(win) >= 5:
        xs = [(e.ns - win[0].ns) / 1e9 for e in win]
        ys: list[float] = []
        acc = 0
        for i, e in enumerate(win):
            if i > 0:
                acc += e.frames
            ys.append(float(acc))

        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom > 0.0:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
            measured_hz = slope
            drift_ppm = (slope - nominal_rate_hz) / nominal_rate_hz * 1e6
            frames_per_ms = nominal_rate_hz / 1000.0
            resids = sorted(abs(y - (my + slope * (x - mx))) / frames_per_ms for x, y in zip(xs, ys))
            max_jitter = resids[-1]
            p95_jitter = _percentile(resids, 95.0)

    return TelemetrySummary(
        event_counts=counts,
        duration_s=duration_s,
        boot_cutoff_s=boot_cutoff_s,
        underruns_boot=u_boot,
        underruns_gameplay=u_play,
        trims_boot=t_boot,
        trims_gameplay=t_play,
        ols_samples=len(win),
        ols_window_s=(lo, hi),
        nominal_rate_hz=nominal_rate_hz,
        measured_dac_hz=measured_hz,
        drift_ppm=drift_ppm,
        max_jitter_ms=max_jitter,
        p95_jitter_ms=p95_jitter,
        callback_frames_median=cb_med,
        callback_period_ms=cb_ms,
    )