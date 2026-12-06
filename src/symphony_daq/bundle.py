from __future__ import annotations

import array
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

WAVE_FORMAT_PCM = 0x0001
WAVE_FORMAT_IEEE_FLOAT = 0x0003
WAVE_FORMAT_EXTENSIBLE = 0xFFFE

AC3_6CH_NAMES = ("L", "C", "R", "Ls", "Rs", "LFE")
WAVE_6CH_NAMES = ("L", "R", "C", "LFE", "Ls", "Rs")


@dataclass(slots=True)
class WavAudio:
    path: Path
    sample_rate: int
    channels: int
    bits_per_sample: int
    audio_format: int
    frame_count: int
    channel_names: tuple[str, ...]
    channel_data: list[array.array]

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.sample_rate if self.sample_rate > 0 else 0.0


@dataclass(slots=True)
class CaptureEvent:
    ns: int
    kind: str
    frames: int
    position: int


@dataclass(slots=True)
class CaptureBundle:
    directory: Path
    name: str
    source: WavAudio | None
    device: WavAudio | None
    events: list[CaptureEvent]
    event_comments: list[str]


def default_channel_names(channels: int, role: str = "source") -> tuple[str, ...]:
    if channels == 1:
        return ("Mono",)
    if channels == 2:
        return ("L", "R")
    if channels == 6:
        return WAVE_6CH_NAMES if role == "device" else AC3_6CH_NAMES
    return tuple(f"Ch{i}" for i in range(channels))


def load_wav(path: str | os.PathLike[str], role: str = "source") -> WavAudio:
    p = Path(path)
    with p.open("rb") as f:
        riff_hdr = f.read(12)
        if len(riff_hdr) < 12 or riff_hdr[0:4] != b"RIFF" or riff_hdr[8:12] != b"WAVE":
            raise ValueError(f"Not a valid RIFF/WAVE file: {p}")

        fmt_tag = 0
        channels = 0
        sample_rate = 0
        bits = 0
        raw_data = b""

        while True:
            chunk_hdr = f.read(8)
            if len(chunk_hdr) < 8:
                break
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
            if chunk_id == b"fmt ":
                fmt_bytes = f.read(chunk_size)
                fmt_tag, channels, sample_rate, _, _, bits = struct.unpack_from("<HHIIHH", fmt_bytes, 0)
                if fmt_tag == WAVE_FORMAT_EXTENSIBLE and len(fmt_bytes) >= 40:
                    subformat_tag = struct.unpack_from("<H", fmt_bytes, 24)[0]
                    fmt_tag = subformat_tag
            elif chunk_id == b"data":
                # Recover gracefully if a crash left data_size unpatched (0)
                raw_data = f.read() if chunk_size == 0 else f.read(chunk_size)
                break
            else:
                f.seek(chunk_size, os.SEEK_CUR)
            if chunk_size & 1:
                f.seek(1, os.SEEK_CUR)

    if channels <= 0 or sample_rate <= 0:
        raise ValueError(f"Missing or invalid fmt chunk in {p}")

    bytes_per_sample = bits // 8
    frame_stride = bytes_per_sample * channels
    frame_count = len(raw_data) // frame_stride
    usable = raw_data[: frame_count * frame_stride]

    interleaved = array.array("f")
    if fmt_tag == WAVE_FORMAT_IEEE_FLOAT and bits == 32:
        interleaved.frombytes(usable)
        if sys.byteorder != "little":
            interleaved.byteswap()
    elif fmt_tag == WAVE_FORMAT_PCM and bits == 16:
        pcm = array.array("h")
        pcm.frombytes(usable)
        if sys.byteorder != "little":
            pcm.byteswap()
        scale = 1.0 / 32768.0
        interleaved = array.array("f", (s * scale for s in pcm))
    elif fmt_tag == WAVE_FORMAT_PCM and bits == 24:
        scale = 1.0 / 8388608.0
        mv = memoryview(usable)
        vals = []
        for off in range(0, len(mv), 3):
            v = mv[off] | (mv[off + 1] << 8) | (mv[off + 2] << 16)
            if v & 0x800000:
                v -= 0x1000000
            vals.append(v * scale)
        interleaved = array.array("f", vals)
    else:
        raise ValueError(f"Unsupported WAV format tag={fmt_tag:#x}, bits={bits} in {p}")

    channel_data = [interleaved[c::channels] for c in range(channels)]
    return WavAudio(
        path=p,
        sample_rate=sample_rate,
        channels=channels,
        bits_per_sample=bits,
        audio_format=fmt_tag,
        frame_count=frame_count,
        channel_names=default_channel_names(channels, role=role),
        channel_data=channel_data,
    )


def load_events(path: str | os.PathLike[str]) -> tuple[list[CaptureEvent], list[str]]:
    p = Path(path)
    events: list[CaptureEvent] = []
    comments: list[str] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                comments.append(s)
                continue
            parts = s.split(",")
            if len(parts) < 4:
                continue
            events.append(
                CaptureEvent(
                    ns=int(parts[0]),
                    kind=parts[1].strip(),
                    frames=int(parts[2]),
                    position=int(parts[3]),
                )
            )
    return events, comments


def load_bundle(directory: str | os.PathLike[str]) -> CaptureBundle:
    d = Path(directory)
    if not d.is_dir():
        raise FileNotFoundError(f"Capture bundle directory not found: {d}")

    src_path = d / "source.wav"
    dev_path = d / "device.wav"
    ev_path = d / "events.csv"

    source = load_wav(src_path, role="source") if src_path.is_file() else None
    device = load_wav(dev_path, role="device") if dev_path.is_file() else None
    events, comments = load_events(ev_path) if ev_path.is_file() else ([], [])

    return CaptureBundle(
        directory=d,
        name=d.name,
        source=source,
        device=device,
        events=events,
        event_comments=comments,
    )