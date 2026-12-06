from __future__ import annotations

from dataclasses import asdict, dataclass

from .bundle import WavAudio


@dataclass(slots=True)
class BlockLagMatch:
    channel: str
    sample_index: int
    best_lag_samples: int | None
    mae: float
    pre: list[float]
    block_head: list[float]
    block_tail: list[float]
    post: list[float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def inspect_block_lag(
    wav: WavAudio,
    sample_index: int,
    *,
    block_size: int = 32,
    max_lag: int = 2048,
) -> list[BlockLagMatch]:
    matches: list[BlockLagMatch] = []
    for name, v in zip(wav.channel_names, wav.channel_data):
        n = len(v)
        if sample_index < block_size or sample_index + block_size > n:
            matches.append(BlockLagMatch(name, sample_index, None, float("nan"), [], [], [], []))
            continue

        blk = v[sample_index : sample_index + block_size]
        pre = [round(float(x), 4) for x in v[max(0, sample_index - 4) : sample_index]]
        post = [round(float(x), 4) for x in v[sample_index + block_size : min(n, sample_index + block_size + 4)]]

        best_lag: int | None = None
        best_mae = float("inf")
        limit = min(max_lag, sample_index)
        for lag in range(block_size, limit + 1, block_size):
            prev = v[sample_index - lag : sample_index - lag + block_size]
            err = sum(abs(a - b) for a, b in zip(blk, prev)) / block_size
            if err < best_mae:
                best_mae = err
                best_lag = lag

        matches.append(
            BlockLagMatch(
                channel=name,
                sample_index=sample_index,
                best_lag_samples=best_lag,
                mae=best_mae if best_lag is not None else float("nan"),
                pre=pre,
                block_head=[round(float(x), 4) for x in blk[:3]],
                block_tail=[round(float(x), 4) for x in blk[-2:]],
                post=post,
            )
        )
    return matches