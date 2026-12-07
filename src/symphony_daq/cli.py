from __future__ import annotations

import argparse
import sys
from typing import Any

from .bundle import CaptureBundle, load_bundle
from .fatx import FatxPartition, open_disk_image
from .glitches import analyze_source_glitches, count_device_zero_dropouts
from .levels import analyze_levels
from .report import render_compare_html, render_inspect_html, write_html_report, write_json_report
from .ring_forensics import inspect_block_lag
from .telemetry import analyze_telemetry


def build_inspect_report(bundle: CaptureBundle, *, boot_sec: float = 10.0, run_forensics: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "bundle": bundle.name,
        "path": str(bundle.directory),
        "source_meta": None,
        "device_meta": None,
        "source_levels": [],
        "source_glitches": [],
        "device_zero_dropouts": None,
        "telemetry": None,
        "forensics": [],
    }

    if bundle.source is not None:
        s = bundle.source
        out["source_meta"] = {
            "sample_rate": s.sample_rate,
            "channels": s.channels,
            "bits_per_sample": s.bits_per_sample,
            "duration_s": round(s.duration_s, 3),
        }
        levels = analyze_levels(s)
        glitches = analyze_source_glitches(s)
        out["source_levels"] = [lv.to_dict() for lv in levels]
        out["source_glitches"] = [g.to_dict() for g in glitches]

        if run_forensics:
            worst_indices: list[int] = []
            for g in glitches:
                if g.worst_clicks:
                    worst_indices.append(g.worst_clicks[0].sample_index)
            seen: set[int] = set()
            for idx in worst_indices:
                if idx in seen:
                    continue
                seen.add(idx)
                matches = inspect_block_lag(s, idx)
                out["forensics"].append(
                    {"sample_index": idx, "channels": [m.to_dict() for m in matches]}
                )

    if bundle.device is not None:
        d = bundle.device
        out["device_meta"] = {
            "sample_rate": d.sample_rate,
            "channels": d.channels,
            "bits_per_sample": d.bits_per_sample,
            "duration_s": round(d.duration_s, 3),
        }
        out["device_zero_dropouts"] = count_device_zero_dropouts(d)

    if bundle.events:
        nom_rate = bundle.device.sample_rate if bundle.device else (bundle.source.sample_rate if bundle.source else 48000)
        tel = analyze_telemetry(bundle.events, nominal_rate_hz=nom_rate, boot_cutoff_s=boot_sec)
        out["telemetry"] = tel.to_dict()

    return out


def print_inspect(report: dict[str, Any]) -> None:
    s_meta = report["source_meta"]
    d_meta = report["device_meta"]
    hdr = f"=== {report['bundle']} ==="
    if s_meta:
        hdr += f"  (source: {s_meta['duration_s']:.1f}s, {s_meta['channels']}ch @ {s_meta['sample_rate']} Hz)"
    print(hdr)

    g_map = {g["channel"]: g for g in report["source_glitches"]}
    for lv in report["source_levels"]:
        g = g_map.get(lv["channel"], {})
        print(
            f"  {lv['channel']:3s}: rms={lv['rms_dbfs']:6.1f} dB  peak={lv['peak']:.4f}  "
            f"dc={lv['dc_offset']:+.5f}  avg|diff|={lv['avg_abs_diff']:.5f}  "
            f"clicks={g.get('clicks', 0):4d}  pops={g.get('pops', 0):3d}  mod32={g.get('top_mod_buckets', [])[:3]}"
        )

    tel = report["telemetry"]
    if tel:
        dac = "n/a" if tel["measured_dac_hz"] is None else f"{tel['measured_dac_hz']:.3f} Hz ({tel['drift_ppm']:+.1f} ppm)"
        jit = "n/a" if tel["max_jitter_ms"] is None else f"p95={tel['p95_jitter_ms']:.2f} ms, max={tel['max_jitter_ms']:.2f} ms"
        cb = "n/a" if tel["callback_frames_median"] is None else f"{tel['callback_frames_median']}f ({tel['callback_period_ms']:.2f} ms)"
        print(
            f"  transport: cb={cb}  U(boot/play)={tel['underruns_boot']}/{tel['underruns_gameplay']}  "
            f"T(play)={tel['trims_gameplay']}  DAC={dac}  jitter=({jit})"
        )
    if d_meta:
        print(
            f"  device.wav ({d_meta['channels']}ch @ {d_meta['sample_rate']} Hz): "
            f"hard zero-dropout edges={report['device_zero_dropouts']}"
        )


def cmd_inspect(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.bundle)
    report = build_inspect_report(bundle, boot_sec=args.boot_sec, run_forensics=args.forensics)
    print_inspect(report)
    if args.json:
        write_json_report(report, args.json)
    if args.html:
        write_html_report(render_inspect_html(report), args.html)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    ref_rep = build_inspect_report(load_bundle(args.reference), boot_sec=args.boot_sec)
    dut_rep = build_inspect_report(load_bundle(args.dut), boot_sec=args.boot_sec)

    ref_lv = {x["channel"]: x for x in ref_rep["source_levels"]}
    dut_lv = {x["channel"]: x for x in dut_rep["source_levels"]}
    ref_gl = {x["channel"]: x for x in ref_rep["source_glitches"]}
    dut_gl = {x["channel"]: x for x in dut_rep["source_glitches"]}

    deltas: list[dict[str, Any]] = []
    print(f"=== Symphony-DAQ Compare: {ref_rep['bundle']} (Ref) vs {dut_rep['bundle']} (DUT) ===")
    for ch, r in ref_lv.items():
        if ch not in dut_lv:
            continue
        d = dut_lv[ch]
        row = {
            "channel": ch,
            "ref_rms_dbfs": r["rms_dbfs"],
            "dut_rms_dbfs": d["rms_dbfs"],
            "delta_rms_db": d["rms_dbfs"] - r["rms_dbfs"],
            "ref_peak": r["peak"],
            "dut_peak": d["peak"],
            "ref_avg_diff": r["avg_abs_diff"],
            "dut_avg_diff": d["avg_abs_diff"],
            "ref_clicks": ref_gl[ch]["clicks"],
            "dut_clicks": dut_gl[ch]["clicks"],
        }
        deltas.append(row)
        print(
            f"  {ch:3s}: RMS {r['rms_dbfs']:6.1f} -> {d['rms_dbfs']:6.1f} dB ({row['delta_rms_db']:+5.2f} dB) | "
            f"peak {r['peak']:.4f} -> {d['peak']:.4f} | "
            f"avg|diff| {r['avg_abs_diff']:.5f} -> {d['avg_abs_diff']:.5f} | "
            f"clicks {row['ref_clicks']} -> {row['dut_clicks']}"
        )

    combined = {"reference": ref_rep, "dut": dut_rep, "channel_deltas": deltas}
    if args.json:
        write_json_report(combined, args.json)
    if args.html:
        write_html_report(render_compare_html(combined), args.html)
    return 0


def cmd_forensics(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.bundle)
    if bundle.source is None:
        print("Error: bundle has no source.wav", file=sys.stderr)
        return 1
    matches = inspect_block_lag(
        bundle.source,
        args.index,
        block_size=args.block_size,
        max_lag=args.max_lag,
    )
    print(f"=== Ring Forensics: {bundle.name} @ sample {args.index} (block={args.block_size}) ===")
    for m in matches:
        print(
            f"  {m.channel:3s}: pre={m.pre} -> blk={m.block_head}..{m.block_tail} -> post={m.post} | "
            f"nearest_prev_lag=-{m.best_lag_samples} (mae={m.mae:.4f})"
        )
    return 0


def cmd_extract_hdd(args: argparse.Namespace) -> int:
    with open_disk_image(args.image) as disk:
        part = FatxPartition(disk, drive=args.partition)
        if args.list:
            target = part.resolve(args.path)
            if target is None or not target.is_dir:
                print(f"Directory not found: {part.drive}:\\{args.path}", file=sys.stderr)
                return 1
            print(f"=== {part.drive}:\\{args.path} ({'FAT32' if part.is_fat32 else 'FAT16'}, cluster={part.bytes_per_cluster}B) ===")
            for e in part.list_dir(target.first_cluster):
                kind = "<DIR>" if e.is_dir else f"{e.size:10d} B"
                print(f"  {kind:>12s}  {e.name}")
            return 0

        if not args.out:
            print("Error: --out <dir> is required unless --list is set", file=sys.stderr)
            return 1

        files = part.extract_tree(args.path, args.out)
        print(f"Extracted {len(files)} file(s) from {part.drive}:\\{args.path} -> {args.out}")
        for f in files:
            print(f"  {f}")
    return 0


def cmd_aes17(args: argparse.Namespace) -> int:
    from .aes17 import analyze_aes17

    dut_bundle = load_bundle(args.bundle)
    wav = dut_bundle.device if args.stream == "device" else dut_bundle.source
    if wav is None:
        print(f"Error: bundle has no {args.stream}.wav", file=sys.stderr)
        return 1

    ch_filter = [c.strip() for c in args.channel.split(",")] if args.channel else None
    dut_res = analyze_aes17(wav, channels=ch_filter, trim_ms=args.trim_ms)

    print(f"=== AES17:2020 Analysis: {dut_bundle.name} ({args.stream}.wav, {wav.duration_s:.2f}s @ {wav.sample_rate} Hz) ===")
    if not dut_res:
        print("  No active channels found above -90 dBFS.")
    for r in dut_res:
        harms = " ".join(f"{k}={v:+.1f}" for k, v in r.harmonics_dbc.items()) or "none"
        xtalk_s = "    n/a" if r.worst_crosstalk_db is None else f"{r.worst_crosstalk_db:7.2f} dB"
        spur_s = "none" if r.worst_spur_hz is None else f"@ {r.worst_spur_hz:.1f} Hz"
        print(
            f"  {r.channel:3s}: f0={r.fundamental_hz:9.3f} Hz  RMS={r.fundamental_rms_dbfs:7.2f} dBFS  "
            f"THD+N={r.thdn_db:7.2f} dB  THD={r.thd_db:7.2f} dB  SNR={r.snr_db:6.2f} dB  "
            f"ENOB={r.enob_bits:5.2f}b  xtalk={xtalk_s}"
        )
        print(f"       SFDR={r.sfdr_db:6.2f} dB ({spur_s}) | harmonics(dBc): {harms}")

    payload: dict[str, Any] = {
        "dut": dut_bundle.name,
        "stream": args.stream,
        "channels": [r.to_dict() for r in dut_res],
    }

    if args.ref:
        ref_bundle = load_bundle(args.ref)
        ref_wav = ref_bundle.device if args.stream == "device" else ref_bundle.source
        if ref_wav is None:
            print(f"Error: reference bundle has no {args.stream}.wav", file=sys.stderr)
            return 1
        ref_res = analyze_aes17(ref_wav, channels=ch_filter, trim_ms=args.trim_ms)
        ref_map = {r.channel: r for r in ref_res}
        deltas: list[dict[str, Any]] = []
        print(f"--- Delta vs Reference ({ref_bundle.name}) ---")
        for r in dut_res:
            ref = ref_map.get(r.channel)
            if not ref:
                continue
            row = {
                "channel": r.channel,
                "delta_f0_hz": round(r.fundamental_hz - ref.fundamental_hz, 4),
                "delta_rms_db": round(r.fundamental_rms_dbfs - ref.fundamental_rms_dbfs, 3),
                "delta_thdn_db": round(r.thdn_db - ref.thdn_db, 2),
                "delta_snr_db": round(r.snr_db - ref.snr_db, 2),
                "delta_sfdr_db": round(r.sfdr_db - ref.sfdr_db, 2),
                "delta_enob": round(r.enob_bits - ref.enob_bits, 2),
            }
            deltas.append(row)
            print(
                f"  {r.channel:3s}: df0={row['delta_f0_hz']:+.4f} Hz  "
                f"dRMS={row['delta_rms_db']:+.3f} dB  dTHD+N={row['delta_thdn_db']:+.2f} dB  "
                f"dSNR={row['delta_snr_db']:+.2f} dB  dSFDR={row['delta_sfdr_db']:+.2f} dB  "
                f"dENOB={row['delta_enob']:+.2f}b"
            )
        payload["reference"] = ref_bundle.name
        payload["deltas"] = deltas

    if args.json:
        write_json_report(payload, args.json)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="symphony-daq", description="Symphony-DAQ audio verification toolkit.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a single capture bundle directory.")
    p_ins.add_argument("bundle", help="Path to capture bundle directory.")
    p_ins.add_argument("--boot-sec", type=float, default=10.0, help="Boot warmup cutoff in seconds (default: 10.0).")
    p_ins.add_argument("--forensics", action="store_true", help="Run ring-lag forensics on worst click per channel.")
    p_ins.add_argument("--json", help="Write JSON report to path.")
    p_ins.add_argument("--html", help="Write static HTML report to path.")
    p_ins.set_defaults(func=cmd_inspect)

    p_cmp = sub.add_parser("compare", help="Compare a reference bundle against a DUT bundle.")
    p_cmp.add_argument("reference", help="Path to reference bundle directory.")
    p_cmp.add_argument("dut", help="Path to DUT bundle directory.")
    p_cmp.add_argument("--boot-sec", type=float, default=10.0, help="Boot warmup cutoff in seconds.")
    p_cmp.add_argument("--json", help="Write JSON report to path.")
    p_cmp.add_argument("--html", help="Write static HTML report to path.")
    p_cmp.set_defaults(func=cmd_compare)

    p_for = sub.add_parser("forensics", help="Inspect ring-buffer block lag at a specific sample index.")
    p_for.add_argument("bundle", help="Path to capture bundle directory.")
    p_for.add_argument("--index", type=int, required=True, help="Zero-based sample frame index in source.wav.")
    p_for.add_argument("--block-size", type=int, default=32, help="Block stride in samples (default: 32).")
    p_for.add_argument("--max-lag", type=int, default=2048, help="Max backward search lag in samples (default: 2048).")
    p_for.set_defaults(func=cmd_forensics)

    p_ext = sub.add_parser("extract-hdd", help="List or extract files from an Xbox QCOW2 or raw FATX HDD image.")
    p_ext.add_argument("image", help="Path to Xbox .qcow2 or raw .img/.bin disk image.")
    p_ext.add_argument("--partition", default="E", help="Xbox FATX partition letter: C, E, X, Y, or Z (default: E).")
    p_ext.add_argument("--path", default="symphony-probe", help="Path inside partition (default: symphony-probe).")
    p_ext.add_argument("--out", help="Destination directory on host PC.")
    p_ext.add_argument("--list", action="store_true", help="List directory contents instead of extracting.")
    p_ext.set_defaults(func=cmd_extract_hdd)

    p_aes = sub.add_parser("aes17", help="Run AES17:2020 FFT THD+N, SNR, SFDR, ENOB, and crosstalk analysis.")
    p_aes.add_argument("bundle", help="Path to DUT capture bundle directory.")
    p_aes.add_argument("--ref", help="Optional reference bundle directory (e.g., retail Xbox capture) for delta scoring.")
    p_aes.add_argument("--stream", choices=("source", "device"), default="source", help="Which WAV to analyze (default: source).")
    p_aes.add_argument("--channel", help="Comma-separated channel names to analyze (default: auto-detect active channels).")
    p_aes.add_argument("--trim-ms", type=float, default=0.0, help="Trim milliseconds from start and end before FFT.")
    p_aes.add_argument("--json", help="Write JSON report to path.")
    p_aes.set_defaults(func=cmd_aes17)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())