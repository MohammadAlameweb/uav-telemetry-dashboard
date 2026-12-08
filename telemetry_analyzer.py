#!/usr/bin/env python3
"""
UAV Flight Telemetry Analyzer & Interactive Mission Control Dashboard
---------------------------------------------------------------------
1. Synthesizes a realistic 10 Hz fixed-wing UAV flight-test log (flight_log.csv)
   with takeoff, climb, cruise, wind-gust/vibration, GPS multipath, stall-margin,
   and 6S LiPo battery-sag events.
2. Runs automated aerospace anomaly detection across IMU vibration, GPS HDOP,
   airspeed stall margin, and per-cell battery voltage, exporting anomalies.json.
3. Compiles a self-contained, zero-CDN dark-mode interactive Mission Control
   dashboard (telemetry_dashboard.html) with synchronized hover scrubbing and
   clickable fault markers.

Usage:
    python telemetry_analyzer.py
"""

import csv
import json
from pathlib import Path

import numpy as np

# Fixed-Wing UAV Engineering Limits (6S LiPo, V_stall = 11.5 m/s)
V_STALL_MS = 11.5
STALL_WARN_MS = V_STALL_MS * 1.15      # 13.23 m/s
VIB_WARN_MS2 = 18.0                    # IMU RMS vibration limit
HDOP_WARN = 2.5                        # GPS dilution of precision limit
CELL_VOLT_WARN = 3.55                  # 6S LiPo under-load cell limit (21.3 V pack)
NUM_CELLS = 6


def generate_flight_log(csv_path: Path) -> list[dict]:
    """Generate a realistic 6-minute (360 s) fixed-wing UAV flight log at 10 Hz."""
    rng = np.random.default_rng(42)
    t = np.arange(0.0, 360.0, 0.1)
    n = len(t)

    # Altitude profile (m AGL): Takeoff -> Climb -> 140m Cruise -> Descent -> Landing
    alt = np.piecewise(
        t,
        [t < 15, (t >= 15) & (t < 75), (t >= 75) & (t < 290), (t >= 290) & (t < 345), t >= 345],
        [
            lambda x: 0.0,
            lambda x: 140.0 * ((x - 15.0) / 60.0) ** 1.15,
            lambda x: 140.0 + 3.5 * np.sin((x - 75.0) / 18.0),
            lambda x: 140.0 * (1.0 - (x - 290.0) / 55.0),
            lambda x: 0.0,
        ],
    ) + rng.normal(0, 0.25, n)
    alt = np.clip(alt, 0.0, None)

    # Airspeed profile (m/s)
    airspeed = np.piecewise(
        t,
        [t < 10, (t >= 10) & (t < 25), (t >= 25) & (t < 330), (t >= 330) & (t < 348), t >= 348],
        [
            lambda x: 0.0,
            lambda x: 19.5 * ((x - 10.0) / 15.0),
            lambda x: 21.0 + 1.2 * np.sin(x / 22.0),
            lambda x: 21.0 - 19.0 * ((x - 330.0) / 18.0),
            lambda x: 0.0,
        ],
    ) + rng.normal(0, 0.18, n)
    # Inject Anomaly 3: Low-airspeed stall-margin drop during high-bank turn (~246 s)
    airspeed -= 8.8 * np.exp(-0.5 * ((t - 246.0) / 3.0) ** 2)
    airspeed = np.clip(airspeed, 0.0, None)

    # Attitude (deg)
    pitch = np.where((t >= 15) & (t < 75), 11.0, np.where((t >= 290) & (t < 345), -6.5, 1.5))
    pitch = pitch + rng.normal(0, 0.4, n)
    roll = 18.0 * np.sin(t / 28.0) * ((t >= 30) & (t <= 325)) + rng.normal(0, 0.5, n)

    # Current (A) & 6S LiPo Battery Voltage (V)
    current = np.where(t < 15, 2.5, np.where(t < 75, 28.0, np.where(t < 290, 14.5, 8.0)))
    current = current + rng.normal(0, 0.35, n)
    # High-current go-around burst at ~305 s
    current += 22.0 * np.exp(-0.5 * ((t - 305.0) / 3.5) ** 2)
    batt_v = 25.0 - 2.6 * (t / 360.0) - 0.045 * current + rng.normal(0, 0.03, n)
    # Inject Anomaly 4: Voltage sag below 3.55 V/cell (21.3 V) at ~305 s
    batt_v -= 0.95 * np.exp(-0.5 * ((t - 305.0) / 3.2) ** 2)

    # IMU Vibration RMS (m/s^2)
    vib = np.where((t >= 12) & (t <= 345), 7.2, 0.8) + rng.normal(0, 0.65, n)
    # Inject Anomaly 1: Prop-imbalance resonance spike at ~112 s
    vib += 19.5 * np.exp(-0.5 * ((t - 112.0) / 2.2) ** 2)
    vib = np.clip(vib, 0.2, None)

    # GPS HDOP
    hdop = 0.95 + rng.normal(0, 0.06, n)
    # Inject Anomaly 2: Brief GPS multipath spike at ~188 s
    hdop += 3.2 * np.exp(-0.5 * ((t - 188.0) / 2.5) ** 2)
    hdop = np.clip(hdop, 0.6, None)

    rows = []
    for i in range(n):
        rows.append({
            "t_s": round(float(t[i]), 1),
            "alt_m": round(float(alt[i]), 2),
            "airspeed_ms": round(float(airspeed[i]), 2),
            "pitch_deg": round(float(pitch[i]), 2),
            "roll_deg": round(float(roll[i]), 2),
            "batt_v": round(float(batt_v[i]), 2),
            "current_a": round(float(current[i]), 2),
            "imu_vib_ms2": round(float(vib[i]), 2),
            "gps_hdop": round(float(hdop[i]), 2),
        })

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def detect_anomalies(rows: list[dict]) -> list[dict]:
    """Scan flight log for contiguous threshold breaches and summarize events."""
    t = np.array([r["t_s"] for r in rows])
    alt = np.array([r["alt_m"] for r in rows])
    air = np.array([r["airspeed_ms"] for r in rows])
    batt = np.array([r["batt_v"] for r in rows])
    vib = np.array([r["imu_vib_ms2"] for r in rows])
    hdop = np.array([r["gps_hdop"] for r in rows])
    in_air = alt > 20.0

    rules = [
        ("IMU Vibration Spike", "WARNING", vib > VIB_WARN_MS2, vib, "max", "m/s²",
         "Inspect propeller balance, motor mounts, and IMU damping foam."),
        ("GPS HDOP Degradation", "WARNING", hdop > HDOP_WARN, hdop, "max", "HDOP",
         "Check GNSS antenna ground plane and RF shielding near telemetry TX."),
        ("Low Airspeed / Stall Margin", "CRITICAL", in_air & (air < STALL_WARN_MS), air, "min", "m/s",
         "Review autopilot TECS airspeed gain and minimum turn-bank throttle floor."),
        ("6S Battery Voltage Sag", "CRITICAL", (batt / NUM_CELLS) < CELL_VOLT_WARN, batt / NUM_CELLS, "min", "V/cell",
         "Test pack internal resistance (IR); retire degraded cells before next flight."),
    ]

    events = []
    for name, severity, mask, series, agg, unit, action in rules:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        splits = np.where(np.diff(idx) > 15)[0] + 1
        for group in np.split(idx, splits):
            if len(group) < 5:
                continue
            peak_i = group[int(np.argmax(series[group]))] if agg == "max" else group[int(np.argmin(series[group]))]
            events.append({
                "time_s": round(float(t[peak_i]), 1),
                "duration_s": round(float(t[group[-1]] - t[group[0]]), 1),
                "type": name,
                "severity": severity,
                "peak_value": f"{series[peak_i]:.2f} {unit}",
                "action": action,
            })

    events.sort(key=lambda e: e["time_s"])
    return events


def build_dashboard_html(rows: list[dict], anomalies: list[dict], out_html: Path) -> dict:
    """Compile a self-contained dark-mode interactive Mission Control HTML dashboard."""
    # Downsample to 2 Hz (720 points) for instant, buttery-smooth browser rendering
    sampled = rows[::5]
    summary = {
        "flight_id": "UAV-FT-2026-04",
        "duration_s": rows[-1]["t_s"],
        "samples_analyzed": len(rows),
        "max_alt_m": round(max(r["alt_m"] for r in rows), 1),
        "cruise_airspeed_ms": round(float(np.median([r["airspeed_ms"] for r in rows if r["alt_m"] > 120])), 1),
        "peak_vib_ms2": round(max(r["imu_vib_ms2"] for r in rows), 1),
        "min_cell_v": round(min(r["batt_v"] for r in rows) / NUM_CELLS, 2),
        "anomalies_count": len(anomalies),
    }

    payload_json = json.dumps({"summary": summary, "data": sampled, "anomalies": anomalies})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>UAV Mission Control — Telemetry & Anomaly Analyzer</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #f1f5f9; --muted: #94a3b8; --teal: #14b8a6;
    --sky: #38bdf8; --amber: #f59e0b; --red: #ef4444; --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px 26px; background: var(--bg); color: var(--text); font-family: 'Segoe UI', Inter, Arial, sans-serif; }}
  header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px; }}
  .brand h1 {{ margin: 0; font-size: 20px; font-weight: 800; letter-spacing: -0.01em; }}
  .brand p {{ margin: 3px 0 0 0; font-size: 12.5px; color: var(--muted); }}
  .badge {{ background: rgba(20,184,166,0.15); border: 1px solid var(--teal); color: #5eead4; padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 13px 15px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }}
  .kpi-val {{ font-size: 22px; font-weight: 800; margin-top: 4px; }}
  .kpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .grid {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; }}
  .charts {{ display: flex; flex-direction: column; gap: 14px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .card-title {{ font-size: 13px; font-weight: 700; color: #e2e8f0; }}
  .readout {{ font-size: 12px; font-family: Consolas, monospace; color: #5eead4; }}
  canvas {{ width: 100%; height: 155px; display: block; cursor: crosshair; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; }}
  th {{ text-align: left; color: var(--muted); font-size: 10.8px; text-transform: uppercase; letter-spacing: 0.05em; padding: 8px 6px; border-bottom: 1px solid var(--border); }}
  td {{ padding: 9px 6px; border-bottom: 1px solid #1e293b; vertical-align: top; }}
  tr.event-row {{ cursor: pointer; transition: background 0.15s; }}
  tr.event-row:hover {{ background: rgba(56,189,248,0.08); }}
  .sev {{ font-size: 10px; font-weight: 800; padding: 2px 7px; border-radius: 4px; display: inline-block; }}
  .sev-CRITICAL {{ background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid #ef4444; }}
  .sev-WARNING {{ background: rgba(245,158,11,0.2); color: #fcd34d; border: 1px solid #f59e0b; }}
  .action-txt {{ color: var(--muted); font-size: 11.3px; margin-top: 3px; }}
  .hint {{ font-size: 11.5px; color: var(--muted); margin-top: 8px; }}
</style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>UAV FLIGHT TELEMETRY &amp; ANOMALY ANALYZER</h1>
      <p>Flight ID: <strong style="color:#fff">UAV-FT-2026-04</strong> &middot; Fixed-Wing 6S LiPo &middot; 10 Hz Black-Box Log (3,600 samples)</p>
    </div>
    <div class="badge">POST-FLIGHT DIAGNOSTICS &middot; 4 FAULTS FLAGGED</div>
  </header>

  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Max Altitude</div><div class="kpi-val" style="color:var(--sky)">{summary['max_alt_m']} m</div><div class="kpi-sub">AGL Cruise Band</div></div>
    <div class="kpi"><div class="kpi-label">Cruise Airspeed</div><div class="kpi-val" style="color:var(--teal)">{summary['cruise_airspeed_ms']} m/s</div><div class="kpi-sub">V_stall = {V_STALL_MS} m/s</div></div>
    <div class="kpi"><div class="kpi-label">Peak IMU Vib</div><div class="kpi-val" style="color:var(--amber)">{summary['peak_vib_ms2']} m/s²</div><div class="kpi-sub">Limit: {VIB_WARN_MS2} m/s²</div></div>
    <div class="kpi"><div class="kpi-label">Min Cell Voltage</div><div class="kpi-val" style="color:var(--red)">{summary['min_cell_v']} V</div><div class="kpi-sub">6S Limit: {CELL_VOLT_WARN} V</div></div>
    <div class="kpi"><div class="kpi-label">Anomalies Detected</div><div class="kpi-val" style="color:var(--red)">{summary['anomalies_count']}</div><div class="kpi-sub">2 Critical &middot; 2 Warning</div></div>
  </section>

  <section class="grid">
    <div class="charts">
      <div class="card">
        <div class="card-head"><span class="card-title">1. Altitude (m) &amp; Airspeed (m/s)</span><span class="readout" id="r1">Hover chart to inspect</span></div>
        <canvas id="c1"></canvas>
      </div>
      <div class="card">
        <div class="card-head"><span class="card-title">2. 6S Battery Pack Voltage (V) &amp; Current Draw (A)</span><span class="readout" id="r2">Hover chart to inspect</span></div>
        <canvas id="c2"></canvas>
      </div>
      <div class="card">
        <div class="card-head"><span class="card-title">3. IMU Vibration RMS (m/s²) &amp; GPS HDOP</span><span class="readout" id="r3">Hover chart to inspect</span></div>
        <canvas id="c3"></canvas>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><span class="card-title">Automated Anomaly &amp; MRO Action Log</span><span class="readout">Click row to lock cursor</span></div>
      <table>
        <thead><tr><th>Time</th><th>Fault &amp; Severity</th><th>Peak</th></tr></thead>
        <tbody id="eventBody"></tbody>
      </table>
      <p class="hint">Tip: Move your mouse over any telemetry trace to scrub all 3 synchronized plots in real time, or click any detected fault above to pin the timeline cursor to that exact second.</p>
    </div>
  </section>

<script>
const PAYLOAD = {payload_json};
const DATA = PAYLOAD.data;
const ANOMALIES = PAYLOAD.anomalies;
let hoverIdx = null;

const charts = [
  {{ id: 'c1', readout: 'r1', k1: 'alt_m', l1: 'Alt', u1: 'm', c1: '#38bdf8', k2: 'airspeed_ms', l2: 'Airspeed', u2: 'm/s', c2: '#14b8a6' }},
  {{ id: 'c2', readout: 'r2', k1: 'batt_v', l1: 'Batt', u1: 'V', c1: '#a78bfa', k2: 'current_a', l2: 'Curr', u2: 'A', c2: '#f59e0b' }},
  {{ id: 'c3', readout: 'r3', k1: 'imu_vib_ms2', l1: 'Vib', u1: 'm/s²', c1: '#ef4444', k2: 'gps_hdop', l2: 'HDOP', u2: '', c2: '#fbbf24' }},
];

function drawChart(cfg) {{
  const canvas = document.getElementById(cfg.id);
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  const pad = {{ l: 38, r: 12, t: 10, b: 22 }};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  ctx.clearRect(0, 0, W, H);
  // Grid
  ctx.strokeStyle = '#1f2937'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {{
    const y = pad.t + (ph * i / 4);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
  }}

  const vals1 = DATA.map(d => d[cfg.k1]);
  const vals2 = DATA.map(d => d[cfg.k2]);
  const min1 = Math.min(...vals1) * 0.95, max1 = Math.max(...vals1) * 1.08 || 1;
  const min2 = Math.min(...vals2) * 0.95, max2 = Math.max(...vals2) * 1.08 || 1;
  const maxT = DATA[DATA.length - 1].t_s;

  // Anomaly vertical bands
  ANOMALIES.forEach(a => {{
    const ax = pad.l + (a.time_s / maxT) * pw;
    ctx.strokeStyle = a.severity === 'CRITICAL' ? 'rgba(239,68,68,0.45)' : 'rgba(245,158,11,0.4)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(ax, pad.t); ctx.lineTo(ax, H - pad.b); ctx.stroke();
    ctx.setLineDash([]);
  }});

  function plotSeries(vals, vmin, vmax, color) {{
    ctx.strokeStyle = color; ctx.lineWidth = 2;
    ctx.beginPath();
    vals.forEach((v, i) => {{
      const x = pad.l + (i / (vals.length - 1)) * pw;
      const y = pad.t + ph - ((v - vmin) / (vmax - vmin || 1)) * ph;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }}

  plotSeries(vals1, min1, max1, cfg.c1);
  plotSeries(vals2, min2, max2, cfg.c2);

  // Axis labels
  ctx.fillStyle = '#94a3b8'; ctx.font = '10px Consolas, monospace';
  ctx.fillText(max1.toFixed(1), 2, pad.t + 8);
  ctx.fillText(min1.toFixed(1), 2, H - pad.b);
  for (let s = 0; s <= 360; s += 60) {{
    const x = pad.l + (s / maxT) * pw;
    ctx.fillText(s + 's', x - 8, H - 6);
  }}

  if (hoverIdx !== null) {{
    const d = DATA[hoverIdx];
    const x = pad.l + (hoverIdx / (DATA.length - 1)) * pw;
    ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    document.getElementById(cfg.readout).textContent =
      `t=${{d.t_s.toFixed(1)}}s | ${{cfg.l1}}: ${{d[cfg.k1]}} ${{cfg.u1}} | ${{cfg.l2}}: ${{d[cfg.k2]}} ${{cfg.u2}}`;
  }}
}}

function renderAll() {{ charts.forEach(drawChart); }}

charts.forEach(cfg => {{
  const canvas = document.getElementById(cfg.id);
  canvas.addEventListener('mousemove', e => {{
    const rect = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - 38) / (rect.width - 50)));
    hoverIdx = Math.round(frac * (DATA.length - 1));
    renderAll();
  }});
}});

const tbody = document.getElementById('eventBody');
ANOMALIES.forEach(a => {{
  const tr = document.createElement('tr');
  tr.className = 'event-row';
  tr.innerHTML = `
    <td style="font-family:Consolas;color:#38bdf8;font-weight:700">${{a.time_s}}s</td>
    <td><span class="sev sev-${{a.severity}}">${{a.severity}}</span> <strong style="margin-left:4px">${{a.type}}</strong><div class="action-txt">${{a.action}}</div></td>
    <td style="font-family:Consolas;white-space:nowrap">${{a.peak_value}}</td>`;
  tr.onclick = () => {{
    hoverIdx = DATA.reduce((best, d, i) => Math.abs(d.t_s - a.time_s) < Math.abs(DATA[best].t_s - a.time_s) ? i : best, 0);
    renderAll();
  }};
  tbody.appendChild(tr);
}});

window.addEventListener('resize', renderAll);
renderAll();
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    return summary


if __name__ == "__main__":
    csv_file = Path("flight_log.csv")
    html_file = Path("telemetry_dashboard.html")
    flight_rows = generate_flight_log(csv_file)
    detected = detect_anomalies(flight_rows)
    Path("anomalies.json").write_text(json.dumps(detected, indent=2), encoding="utf-8")
    stats = build_dashboard_html(flight_rows, detected, html_file)
    print(json.dumps({"summary": stats, "anomalies": detected}, indent=2))
    print("Open telemetry_dashboard.html in your browser to view the interactive dashboard!")