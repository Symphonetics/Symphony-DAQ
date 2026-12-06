from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def write_json_report(data: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _fmt_opt(val: float | None, fmt: str, suffix: str = "") -> str:
    return "n/a" if val is None else f"{val:{fmt}}{suffix}"


def render_inspect_html(report: dict[str, Any]) -> str:
    title = html.escape(f"Symphony-DAQ Inspection — {report['bundle']}")
    tel = report.get("telemetry")
    levels = report.get("source_levels", [])
    glitches = report.get("source_glitches", [])
    g_map = {g["channel"]: g for g in glitches}

    rows_html = []
    for lv in levels:
        g = g_map.get(lv["channel"], {})
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(lv['channel'])}</strong></td>"
            f"<td>{lv['rms_dbfs']:.2f} dB</td>"
            f"<td>{lv['peak']:.4f} ({lv['peak_dbfs']:.2f} dB)</td>"
            f"<td>{lv['crest_db']:.2f} dB</td>"
            f"<td>{lv['dc_offset']:+.6f}</td>"
            f"<td>{lv['avg_abs_diff']:.5f}</td>"
            f"<td>{g.get('clicks', 0)}</td>"
            f"<td>{g.get('pops', 0)}</td>"
            f"<td>{g.get('hard_steps', 0)}</td>"
            "</tr>"
        )

    tel_html = "<p>No <code>events.csv</code> present in bundle.</p>"
    if tel:
        tel_html = (
            "<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>"
            f"<tr><td>Duration</td><td>{tel['duration_s']:.2f} s</td></tr>"
            f"<tr><td>Callbacks / Underruns / Trims</td><td>{tel['event_counts'].get('C', 0)} / {tel['event_counts'].get('U', 0)} / {tel['event_counts'].get('T', 0)}</td></tr>"
            f"<tr><td>Underruns (Boot <{tel['boot_cutoff_s']:.0f}s / Gameplay)</td><td>{tel['underruns_boot']} / {tel['underruns_gameplay']}</td></tr>"
            f"<tr><td>Latency-Cap Trims (Gameplay)</td><td>{tel['trims_gameplay']}</td></tr>"
            f"<tr><td>Measured Host DAC Rate (OLS)</td><td>{_fmt_opt(tel['measured_dac_hz'], '.3f', ' Hz')} ({_fmt_opt(tel['drift_ppm'], '+.1f', ' ppm')})</td></tr>"
            f"<tr><td>Callback Timing Jitter (p95 / Max)</td><td>{_fmt_opt(tel['p95_jitter_ms'], '.2f', ' ms')} / {_fmt_opt(tel['max_jitter_ms'], '.2f', ' ms')}</td></tr>"
            f"<tr><td>Device Zero-Dropout Edges</td><td>{report.get('device_zero_dropouts', 'n/a')}</td></tr>"
            "</tbody></table>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 2rem; }}
  h1, h2 {{ color: #f0f6fc; border-bottom: 1px solid #30363d; padding-bottom: 0.35rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; font-variant-numeric: tabular-nums; }}
  th, td {{ border: 1px solid #30363d; padding: 0.5rem 0.75rem; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #161b22; color: #8b949e; font-weight: 600; }}
  tr:nth-child(even) {{ background: #12171e; }}
  code {{ background: #161b22; padding: 0.15rem 0.35rem; border-radius: 4px; }}
</style>
</head>
<body>
  <h1>{title}</h1>
  <p><code>{html.escape(report['path'])}</code></p>
  <h2>Source Waveform Levels & Discontinuities</h2>
  <table>
    <thead><tr>
      <th>Ch</th><th>RMS</th><th>Peak</th><th>Crest</th><th>DC Offset</th><th>avg|diff|</th><th>Clicks (2nd-diff)</th><th>Pops</th><th>Steps >0.25</th>
    </tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  <h2>Host Transport & Clock Telemetry</h2>
  {tel_html}
</body>
</html>
"""


def render_compare_html(report: dict[str, Any]) -> str:
    ref_name = html.escape(report["reference"]["bundle"])
    dut_name = html.escape(report["dut"]["bundle"])
    title = f"Symphony-DAQ A/B Comparison — {ref_name} vs {dut_name}"

    rows_html = []
    for row in report.get("channel_deltas", []):
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(row['channel'])}</strong></td>"
            f"<td>{row['ref_rms_dbfs']:.2f} dB</td>"
            f"<td>{row['dut_rms_dbfs']:.2f} dB</td>"
            f"<td>{row['delta_rms_db']:+.2f} dB</td>"
            f"<td>{row['ref_peak']:.4f} / {row['dut_peak']:.4f}</td>"
            f"<td>{row['ref_avg_diff']:.5f} / {row['dut_avg_diff']:.5f}</td>"
            f"<td>{row['ref_clicks']} / {row['dut_clicks']}</td>"
            "</tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 2rem; }}
  h1, h2 {{ color: #f0f6fc; border-bottom: 1px solid #30363d; padding-bottom: 0.35rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; font-variant-numeric: tabular-nums; }}
  th, td {{ border: 1px solid #30363d; padding: 0.5rem 0.75rem; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #161b22; color: #8b949e; font-weight: 600; }}
  tr:nth-child(even) {{ background: #12171e; }}
</style>
</head>
<body>
  <h1>{title}</h1>
  <h2>Per-Channel Parity (Reference vs. DUT)</h2>
  <table>
    <thead><tr>
      <th>Ch</th><th>Ref RMS</th><th>DUT RMS</th><th>Delta RMS</th><th>Peak (Ref / DUT)</th><th>avg|diff| (Ref / DUT)</th><th>Clicks (Ref / DUT)</th>
    </tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</body>
</html>
"""


def write_html_report(html_text: str, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html_text, encoding="utf-8")