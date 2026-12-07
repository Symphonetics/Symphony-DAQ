from __future__ import annotations

import collections
from dataclasses import asdict, dataclass

from .bundle import WavAudio


@dataclass(slots=True)
class ClickEvent:
    sample_index: int
    time_s: float
    mod_block: int
    d2: float
    window: list[float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class ChannelGlitches:
    channel: str
    clicks: int
    pops: int
    hard_steps: int
    top_mod_buckets: list[tuple[int, int]]
    worst_clicks: list[ClickEvent]

    def to_dict(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "clicks": self.clicks,
            "pops": self.pops,
            "hard_steps": self.hard_steps,
            "top_mod_buckets": self.top_mod_buckets,
            "worst_clicks": [c.to_dict() for c in self.worst_clicks],
        }


def analyze_source_glitches(
    wav: WavAudio,
    *,
    d2_thresh: float = 0.05,
    d1_thresh: float = 0.03,
    pop_thresh: float = 0.15,
    step_thresh: float = 0.25,
    block_size: int = 32,
    debounce: int = 16,
    top_n: int = 3,
) -> list[ChannelGlitches]:
    results: list[ChannelGlitches] = []
    rate = float(wav.sample_rate)

    for name, v in zip(wav.channel_names, wav.channel_data):
        n = len(v)
        hits: list[tuple[float, int]] = []
        pops = 0
        hard_steps = 0

        if n >= 3:
            for i in range(1, n - 1):
                d_prev = v[i] - v[i - 1]
                d_next = v[i + 1] - v[i]
                a = abs(d_prev)
                if a > step_thresh:
                    hard_steps += 1
                # True single-sample impulse/pop reverses direction on both sides
                if a > pop_thresh and abs(d_next) > pop_thresh and (d_prev * d_next < 0.0):
                    pops += 1

            i = 2
            while i < n - 2:
                d1 = abs(v[i] - v[i - 1])
                d2 = abs(v[i] - 2.0 * v[i - 1] + v[i - 2])
                if d2 > d2_thresh and d1 > d1_thresh:
                    hits.append((d2, i))
                    i += debounce
                else:
                    i += 1

        mod_counts = collections.Counter(idx % block_size for _, idx in hits).most_common(5)
        worst: list[ClickEvent] = []
        for d2, idx in sorted(hits, reverse=True)[:top_n]:
            lo = max(0, idx - 3)
            hi = min(n, idx + 5)
            worst.append(
                ClickEvent(
                    sample_index=idx,
                    time_s=idx / rate,
                    mod_block=idx % block_size,
                    d2=d2,
                    window=[round(float(v[k]), 4) for k in range(lo, hi)],
                )
            )

        results.append(
            ChannelGlitches(
                channel=name,
                clicks=len(hits),
                pops=pops,
                hard_steps=hard_steps,
                top_mod_buckets=mod_counts,
                worst_clicks=worst,
            )
        )
    return results


def count_device_zero_dropouts(
    wav: WavAudio,
    *,
    amplitude_thresh: float = 1000.0 / 32768.0,
    zero_run: int = 8,
) -> int:
    edges = 0
    for v in wav.channel_data:
        n = len(v)
        i = 1
        while i < n - zero_run:
            if abs(v[i - 1]) > amplitude_thresh and v[i] == 0.0:
                if all(v[i + k] == 0.0 for k in range(zero_run)):
                    edges += 1
                    i += zero_run
                    continue
            i += 1
    return edges