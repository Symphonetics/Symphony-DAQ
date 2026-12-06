from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .bundle import WavAudio


@dataclass(slots=True)
class ChannelLevels:
    channel: str
    rms_dbfs: float
    peak: float
    peak_dbfs: float
    crest_db: float
    dc_offset: float
    avg_abs_diff: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _to_dbfs(linear: float) -> float:
    return 20.0 * math.log10(max(linear, 1e-9))


def analyze_levels(wav: WavAudio) -> list[ChannelLevels]:
    results: list[ChannelLevels] = []
    for name, ch in zip(wav.channel_names, wav.channel_data):
        n = len(ch)
        if n == 0:
            results.append(ChannelLevels(name, -180.0, 0.0, -180.0, 0.0, 0.0, 0.0))
            continue

        sum_sq = 0.0
        sum_val = 0.0
        peak = 0.0
        diff_sum = 0.0
        prev = ch[0]
        for i, x in enumerate(ch):
            ax = abs(x)
            if ax > peak:
                peak = ax
            sum_sq += x * x
            sum_val += x
            if i > 0:
                diff_sum += abs(x - prev)
                prev = x

        rms = math.sqrt(sum_sq / n)
        rms_db = _to_dbfs(rms)
        peak_db = _to_dbfs(peak)
        crest_db = peak_db - rms_db if peak > 0.0 else 0.0
        avg_diff = diff_sum / max(1, n - 1)

        results.append(
            ChannelLevels(
                channel=name,
                rms_dbfs=rms_db,
                peak=peak,
                peak_dbfs=peak_db,
                crest_db=crest_db,
                dc_offset=sum_val / n,
                avg_abs_diff=avg_diff,
            )
        )
    return results