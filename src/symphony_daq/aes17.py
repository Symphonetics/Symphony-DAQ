from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .bundle import WavAudio

# 7-term Blackman-Harris coefficients (sidelobes < -180 dB for 24-bit dynamic range)
_BH7_COEFFS = (
    0.27105140069342,
    -0.43329793923448,
    0.21812299954311,
    -0.06592544638803,
    0.01081174209837,
    -0.00077658482522,
    0.00001388721735,
)
_MAINLOBE_HALF_BINS = 8
_FLOOR_DB = -180.0


@dataclass(slots=True)
class ChannelAes17:
    channel: str
    fundamental_hz: float
    fundamental_rms_dbfs: float
    fundamental_peak_dbfs: float
    thdn_db: float
    thd_db: float
    snr_db: float
    sinad_db: float
    enob_bits: float
    sfdr_db: float
    worst_spur_hz: float | None
    worst_crosstalk_db: float | None
    crosstalk_by_channel_db: dict[str, float]
    harmonics_dbc: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "AES17 FFT analysis requires numpy. Install with: python -m pip install numpy"
        ) from exc
    return np


def _bh7_window(n: int, np: Any) -> Any:
    idx = np.arange(n, dtype=np.float64)
    phase = (2.0 * math.pi / n) * idx
    w = np.full(n, _BH7_COEFFS[0], dtype=np.float64)
    for k in range(1, len(_BH7_COEFFS)):
        w += _BH7_COEFFS[k] * np.cos(k * phase)
    return w


def _safe_db10(ratio: float) -> float:
    return 10.0 * math.log10(max(ratio, 1e-18))


def _parabolic_freq(p: Any, peak_bin: int, df: float) -> float:
    if 1 <= peak_bin < len(p) - 1 and p[peak_bin - 1] > 0 and p[peak_bin + 1] > 0:
        y_m = math.log(float(p[peak_bin - 1]))
        y_0 = math.log(float(p[peak_bin]))
        y_p = math.log(float(p[peak_bin + 1]))
        denom = y_m - 2.0 * y_0 + y_p
        delta = 0.5 * (y_m - y_p) / denom if denom != 0.0 else 0.0
        delta = max(-0.5, min(0.5, delta))
    else:
        delta = 0.0
    return (peak_bin + delta) * df


def analyze_aes17(
    wav: WavAudio,
    *,
    channels: list[str] | None = None,
    band_low_hz: float = 20.0,
    band_high_hz: float = 20000.0,
    trim_ms: float = 0.0,
    active_thresh_dbfs: float = -90.0,
) -> list[ChannelAes17]:
    np = _require_numpy()

    rate = float(wav.sample_rate)
    trim = int(round(trim_ms * rate / 1000.0))
    n_total = wav.frame_count
    lo_idx = min(trim, n_total)
    hi_idx = max(lo_idx, n_total - trim)
    n = hi_idx - lo_idx
    if n < 256:
        raise ValueError(f"Audio segment too short for FFT ({n} samples)")

    w = _bh7_window(n, np)
    w_pow_sum = float(np.sum(w * w))
    freqs = np.fft.rfftfreq(n, d=1.0 / rate)
    df = rate / n
    hi_hz = min(band_high_hz, rate * 0.5 - df * (_MAINLOBE_HALF_BINS + 1))

    # Precompute power spectra for every channel so crosstalk is instant
    spectra: list[Any] = []
    rms_list: list[float] = []
    for ch_arr in wav.channel_data:
        sig = np.asarray(ch_arr[lo_idx:hi_idx], dtype=np.float64)
        rms = float(np.sqrt(np.mean(sig * sig))) if n > 0 else 0.0
        rms_list.append(20.0 * math.log10(max(rms, 1e-9)))
        spec = np.fft.rfft(sig * w)
        spectra.append(np.abs(spec) ** 2)

    want_names = {c.lower() for c in channels} if channels else None
    target_indices: list[int] = []
    for idx, name in enumerate(wav.channel_names):
        if want_names is not None:
            if name.lower() in want_names:
                target_indices.append(idx)
        elif rms_list[idx] > active_thresh_dbfs:
            target_indices.append(idx)

    band_mask = (freqs >= band_low_hz) & (freqs <= hi_hz)
    results: list[ChannelAes17] = []

    for ch_idx in target_indices:
        p = spectra[ch_idx]
        p_band = np.where(band_mask, p, 0.0)
        peak_bin = int(np.argmax(p_band))
        if p_band[peak_bin] <= 0.0:
            continue

        f0_hz = _parabolic_freq(p, peak_bin, df)

        f_lo = max(1, peak_bin - _MAINLOBE_HALF_BINS)
        f_hi = min(len(p), peak_bin + _MAINLOBE_HALF_BINS + 1)
        fund_mask = np.zeros(len(p), dtype=bool)
        fund_mask[f_lo:f_hi] = True

        p_fund = float(np.sum(p[fund_mask]))
        fund_rms_sq = (2.0 * p_fund) / (n * w_pow_sum)
        fund_rms_db = _safe_db10(fund_rms_sq)
        fund_peak_db = fund_rms_db + 3.010299956639812

        # Harmonics H2..H20 inside measurement band
        harm_mask = np.zeros(len(p), dtype=bool)
        harmonics_dbc: dict[str, float] = {}
        k = 2
        while k * f0_hz <= hi_hz and k <= 20:
            h_bin = int(round(k * f0_hz / df))
            h_lo = max(1, h_bin - _MAINLOBE_HALF_BINS)
            h_hi = min(len(p), h_bin + _MAINLOBE_HALF_BINS + 1)
            local = np.zeros(len(p), dtype=bool)
            local[h_lo:h_hi] = True
            local &= band_mask & (~fund_mask)
            if np.any(local):
                h_pow = float(np.sum(p[local]))
                if k <= 5:
                    harmonics_dbc[f"H{k}"] = round(_safe_db10(h_pow / p_fund), 2)
                harm_mask |= local
            k += 1

        thdn_mask = band_mask & (~fund_mask)
        noise_mask = thdn_mask & (~harm_mask)

        p_thdn = float(np.sum(p[thdn_mask]))
        p_harm = float(np.sum(p[harm_mask]))
        p_noise = float(np.sum(p[noise_mask]))

        thdn_db = _safe_db10(p_thdn / p_fund) if p_thdn > 0 else _FLOOR_DB
        thd_db = _safe_db10(p_harm / p_fund) if p_harm > 0 else _FLOOR_DB
        snr_db = -_safe_db10(p_noise / p_fund) if p_noise > 0 else -_FLOOR_DB
        sinad_db = -thdn_db
        enob = (sinad_db - 1.76) / 6.020599913279624

        # SFDR: strongest single spur (harmonic or aliased/imaging) anywhere in band outside fundamental
        p_nonfund = np.where(thdn_mask, p, 0.0)
        spur_bin = int(np.argmax(p_nonfund))
        if p_nonfund[spur_bin] > 0.0:
            s_lo = max(1, spur_bin - _MAINLOBE_HALF_BINS)
            s_hi = min(len(p), spur_bin + _MAINLOBE_HALF_BINS + 1)
            spur_mask = np.zeros(len(p), dtype=bool)
            spur_mask[s_lo:s_hi] = True
            spur_mask &= thdn_mask
            p_spur = float(np.sum(p[spur_mask]))
            sfdr_db = -_safe_db10(p_spur / p_fund) if p_spur > 0 else -_FLOOR_DB
            worst_spur_hz: float | None = round(_parabolic_freq(p, spur_bin, df), 2)
        else:
            sfdr_db = -_FLOOR_DB
            worst_spur_hz = None

        # Inter-channel crosstalk measured strictly into UNDRIVEN channels at f0
        xtalk: dict[str, float] = {}
        for other_idx, other_name in enumerate(wav.channel_names):
            if other_idx == ch_idx:
                continue
            if rms_list[other_idx] > active_thresh_dbfs:
                continue
            p_other = float(np.sum(spectra[other_idx][fund_mask]))
            xtalk[other_name] = round(_safe_db10(p_other / p_fund) if p_other > 0 else _FLOOR_DB, 2)
        worst_xtalk: float | None = round(max(xtalk.values()), 2) if xtalk else None

        results.append(
            ChannelAes17(
                channel=wav.channel_names[ch_idx],
                fundamental_hz=round(f0_hz, 4),
                fundamental_rms_dbfs=round(fund_rms_db, 3),
                fundamental_peak_dbfs=round(fund_peak_db, 3),
                thdn_db=round(thdn_db, 2),
                thd_db=round(thd_db, 2),
                snr_db=round(snr_db, 2),
                sinad_db=round(sinad_db, 2),
                enob_bits=round(enob, 2),
                sfdr_db=round(sfdr_db, 2),
                worst_spur_hz=worst_spur_hz,
                worst_crosstalk_db=worst_xtalk,
                crosstalk_by_channel_db=xtalk,
                harmonics_dbc=harmonics_dbc,
            )
        )

    return results