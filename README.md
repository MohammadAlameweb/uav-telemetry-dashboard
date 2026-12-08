# UAV Flight Telemetry & Anomaly Detection Dashboard

A Python post-flight black-box analyzer and self-contained **dark-mode Mission Control web dashboard** for fixed-wing UAV flight testing. Parses 10 Hz flight-controller logs, automatically flags critical aerospace anomalies, and renders synchronized interactive telemetry traces.

## Automated Fault Detection Rules
- **Stall Margin Monitor:** Flags airborne low-airspeed events below $1.15 \times V_{\text{stall}}$
- **IMU Vibration Diagnostics:** Detects propeller/motor resonance spikes exceeding $18.0\text{ m/s}^2$ RMS
- **6S LiPo Voltage Sag Alert:** Flags under-load per-cell voltage drops below $3.55\text{ V/cell}$
- **GNSS Integrity Check:** Detects GPS multipath / HDOP degradation above `2.5`

## Interactive Dashboard Preview

<img src="dashboard_preview.png" alt="UAV Mission Control Telemetry Dashboard" width="800">

## Quick Start

```bash
python telemetry_analyzer.py
# Then open telemetry_dashboard.html in any browser
```
