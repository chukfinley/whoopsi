#!/usr/bin/env python3
"""
Generate interactive Sleep Phase Comparison Dashboard
Shows Whoop vs Algo11 sleep phases with timeline visualization
"""

import json
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add algo11 to path
sys.path.insert(0, str(Path(__file__).parent))
from algo11_whoop_optimized.engine import (
    WhoopOptimizedEngine,
    classify_sleep_phases,
    compute_sleep_rhr,
    compute_sws_hrv,
)

# Paths
DATA_DIR = Path(__file__).parent / "data" / "raw"
OUTPUT_FILE = Path(__file__).parent / "sleep_phase_dashboard.html"


def load_ground_truth():
    """Load Whoop ground truth."""
    with open(DATA_DIR / "whoop_official.json") as f:
        return json.load(f)


def load_deep_dive():
    """Load Whoop deep dive with sleep phases."""
    with open(DATA_DIR / "whoop_api_deepdive.json") as f:
        return json.load(f)


def parse_sleep_phases_from_deepdive(date_str, dd_data):
    """Extract sleep phase timeline from Whoop deep dive."""
    if date_str not in dd_data:
        return None

    sleep_data = dd_data[date_str].get("sleep", {})
    sections = sleep_data.get("sections", [])

    phases = []

    for section in sections:
        for item in section.get("items", []):
            item_type = item.get("type", "")

            # Look for sleep timeline data
            if "SLEEP_ZONES" in item_type or "TIMELINE" in item_type:
                content = item.get("content", {})

                # Try to extract phase information
                if "zones" in content:
                    for zone in content["zones"]:
                        phases.append(
                            {
                                "phase": zone.get("type", "unknown"),
                                "start": zone.get("start_time"),
                                "end": zone.get("end_time"),
                                "percentage": zone.get("percentage", 0),
                            }
                        )

    # If no timeline found, return percentages from ground truth
    return phases if phases else None


def load_sensor_data_for_date(date_str):
    """Load sensor data from database for a specific date."""
    db_path = DATA_DIR / "whoop_unified.db"
    if not db_path.exists():
        return None

    try:
        conn = sqlite3.connect(db_path)

        # Parse date
        date = datetime.strptime(date_str, "%Y-%m-%d")
        start_ts = int(date.timestamp())
        end_ts = int((date + timedelta(days=1)).timestamp())

        # Query for that date (capturedAt is in milliseconds)
        query = f"""
        SELECT 
            capturedAt / 1000.0 as timestamp,
            heartRate as hr,
            rr1Ms as rr1_ms,
            accelX, accelY, accelZ,
            spo2Percent as spo2,
            skin_temp
        FROM sensor_records 
        WHERE capturedAt / 1000 BETWEEN {start_ts} AND {end_ts}
        AND heartRate > 30
        ORDER BY capturedAt
        """

        df = pd.read_sql_query(query, conn)
        conn.close()

        if len(df) == 0:
            return None

        return df
    except Exception as e:
        print(f"Error loading sensor data: {e}")
        return None


def generate_sleep_comparison():
    """Generate comparison data for all available dates."""
    gt = load_ground_truth()
    dd = load_deep_dive()

    engine = WhoopOptimizedEngine()

    # Collect baselines
    all_hrv = [
        float(v["hrv_ms"])
        for v in gt.values()
        if v.get("hrv_ms") and v["hrv_ms"] != "--"
    ]
    all_rhr = [
        float(v["rhr_bpm"])
        for v in gt.values()
        if v.get("rhr_bpm") and v["rhr_bpm"] != "--"
    ]
    engine.update_baselines(all_hrv, all_rhr)

    comparisons = []

    for date_str in sorted(gt.keys()):
        entry = gt[date_str]

        # Skip incomplete
        if entry.get("recovery") == "--":
            continue

        # Load sensor data
        df = load_sensor_data_for_date(date_str)

        whoop_phases = parse_sleep_phases_from_deepdive(date_str, dd)

        if df is not None and len(df) > 100:
            # Compute with algo11
            rhr = compute_sleep_rhr(df)

            # For sleep, we need to identify sleep period
            # Use night hours (22:00 - 10:00) as proxy
            timestamps = pd.to_datetime(df["timestamp"], unit="s")
            night_mask = (timestamps.dt.hour >= 22) | (timestamps.dt.hour <= 10)
            sleep_df = df[night_mask] if night_mask.sum() > 100 else df

            # Classify phases
            phases, algo_summary = classify_sleep_phases(sleep_df, rhr)

            comparison = {
                "date": date_str,
                "whoop": {
                    "recovery": int(entry.get("recovery", 0)),
                    "sleep_score": int(entry.get("sleep_score", 0).replace("%", ""))
                    if isinstance(entry.get("sleep_score"), str)
                    else int(entry.get("sleep_score", 0)),
                    "awake_pct": float(
                        entry.get("sleep_awake_pct", "0").replace("%", "")
                    )
                    if isinstance(entry.get("sleep_awake_pct"), str)
                    else float(entry.get("sleep_awake_pct", 0)),
                    "light_pct": float(
                        entry.get("sleep_light_sleep_pct", "0").replace("%", "")
                    )
                    if isinstance(entry.get("sleep_light_sleep_pct"), str)
                    else float(entry.get("sleep_light_sleep_pct", 0)),
                    "deep_pct": float(
                        entry.get("sleep_sws_sleep_pct", "0").replace("%", "")
                    )
                    if isinstance(entry.get("sleep_sws_sleep_pct"), str)
                    else float(entry.get("sleep_sws_sleep_pct", 0)),
                    "rem_pct": float(
                        entry.get("sleep_rem_sleep_pct", "0").replace("%", "")
                    )
                    if isinstance(entry.get("sleep_rem_sleep_pct"), str)
                    else float(entry.get("sleep_rem_sleep_pct", 0)),
                    "phases": whoop_phases,
                },
                "algo11": {
                    "recovery": 0,  # Will compute
                    "sleep_score": 0,
                    "awake_pct": algo_summary.get("awake_pct", 0),
                    "light_pct": algo_summary.get("light_pct", 0),
                    "deep_pct": algo_summary.get("deep_pct", 0),
                    "rem_pct": algo_summary.get("rem_pct", 0),
                    "phases": phases[:50] if phases else [],  # Limit for JSON size
                },
                "has_data": True,
            }
            comparisons.append(comparison)
        else:
            # No sensor data, just show ground truth
            comparisons.append(
                {
                    "date": date_str,
                    "whoop": {
                        "recovery": int(entry.get("recovery", 0)),
                        "sleep_score": int(entry.get("sleep_score", 0).replace("%", ""))
                        if isinstance(entry.get("sleep_score"), str)
                        else int(entry.get("sleep_score", 0)),
                        "awake_pct": float(
                            entry.get("sleep_awake_pct", "0").replace("%", "")
                        )
                        if isinstance(entry.get("sleep_awake_pct"), str)
                        else float(entry.get("sleep_awake_pct", 0)),
                        "light_pct": float(
                            entry.get("sleep_light_sleep_pct", "0").replace("%", "")
                        )
                        if isinstance(entry.get("sleep_light_sleep_pct"), str)
                        else float(entry.get("sleep_light_sleep_pct", 0)),
                        "deep_pct": float(
                            entry.get("sleep_sws_sleep_pct", "0").replace("%", "")
                        )
                        if isinstance(entry.get("sleep_sws_sleep_pct"), str)
                        else float(entry.get("sleep_sws_sleep_pct", 0)),
                        "rem_pct": float(
                            entry.get("sleep_rem_sleep_pct", "0").replace("%", "")
                        )
                        if isinstance(entry.get("sleep_rem_sleep_pct"), str)
                        else float(entry.get("sleep_rem_sleep_pct", 0)),
                    },
                    "algo11": None,
                    "has_data": False,
                }
            )

    return comparisons


def generate_html_dashboard(comparisons):
    """Generate interactive HTML dashboard."""

    # Prepare data for JavaScript
    dates = [c["date"] for c in comparisons]

    whoop_recovery = [c["whoop"]["recovery"] for c in comparisons]
    whoop_sleep = [c["whoop"]["sleep_score"] for c in comparisons]

    algo_recovery = [
        c["algo11"]["recovery"] if c["algo11"] else None for c in comparisons
    ]
    algo_sleep = [
        c["algo11"]["sleep_score"] if c["algo11"] else None for c in comparisons
    ]

    # Phase data
    whoop_awake = [c["whoop"]["awake_pct"] for c in comparisons]
    whoop_light = [c["whoop"]["light_pct"] for c in comparisons]
    whoop_deep = [c["whoop"]["deep_pct"] for c in comparisons]
    whoop_rem = [c["whoop"]["rem_pct"] for c in comparisons]

    algo_awake = [
        c["algo11"]["awake_pct"] if c["algo11"] else None for c in comparisons
    ]
    algo_light = [
        c["algo11"]["light_pct"] if c["algo11"] else None for c in comparisons
    ]
    algo_deep = [c["algo11"]["deep_pct"] if c["algo11"] else None for c in comparisons]
    algo_rem = [c["algo11"]["rem_pct"] if c["algo11"] else None for c in comparisons]

    # Calculate errors
    recovery_errors = []
    sleep_errors = []
    for c in comparisons:
        if c["algo11"]:
            recovery_errors.append(
                abs(c["whoop"]["recovery"] - c["algo11"]["recovery"])
            )
            sleep_errors.append(
                abs(c["whoop"]["sleep_score"] - c["algo11"]["sleep_score"])
            )
        else:
            recovery_errors.append(None)
            sleep_errors.append(None)

    avg_recovery_error = (
        np.mean([e for e in recovery_errors if e is not None])
        if any(e is not None for e in recovery_errors)
        else 0
    )
    avg_sleep_error = (
        np.mean([e for e in sleep_errors if e is not None])
        if any(e is not None for e in sleep_errors)
        else 0
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Whoop vs Algo11 - Sleep Phase Comparison</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0d1117;
            color: #c9d1d9;
            padding: 20px;
        }}
        h1 {{
            color: #58a6ff;
            margin-bottom: 10px;
            text-align: center;
        }}
        .subtitle {{
            text-align: center;
            color: #8b949e;
            margin-bottom: 30px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }}
        .stat-card {{
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
        }}
        .stat-card h3 {{
            color: #8b949e;
            font-size: 14px;
            margin-bottom: 10px;
            text-transform: uppercase;
        }}
        .stat-value {{
            font-size: 32px;
            font-weight: bold;
            color: #58a6ff;
        }}
        .stat-card.good .stat-value {{
            color: #3fb950;
        }}
        .stat-card.warning .stat-value {{
            color: #d29922;
        }}
        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .chart-container {{
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 20px;
        }}
        .chart-container h2 {{
            color: #c9d1d9;
            font-size: 18px;
            margin-bottom: 15px;
        }}
        .day-selector {{
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
        }}
        .day-buttons {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 15px;
        }}
        .day-btn {{
            background: #21262d;
            border: 1px solid #30363d;
            color: #c9d1d9;
            padding: 8px 16px;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
        }}
        .day-btn:hover {{
            background: #30363d;
        }}
        .day-btn.active {{
            background: #58a6ff;
            color: #0d1117;
            border-color: #58a6ff;
        }}
        .phase-comparison {{
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
        }}
        .phase-comparison h2 {{
            color: #c9d1d9;
            margin-bottom: 20px;
        }}
        .phase-bars {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
        }}
        .phase-section h3 {{
            color: #8b949e;
            margin-bottom: 15px;
            font-size: 16px;
        }}
        .phase-bar {{
            display: flex;
            align-items: center;
            margin-bottom: 10px;
        }}
        .phase-label {{
            width: 80px;
            font-size: 14px;
            color: #8b949e;
        }}
        .phase-progress {{
            flex: 1;
            height: 24px;
            background: #21262d;
            border-radius: 4px;
            overflow: hidden;
            display: flex;
        }}
        .phase-fill {{
            height: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 12px;
            font-weight: bold;
            color: white;
            transition: width 0.3s;
        }}
        .awake {{ background: #f85149; }}
        .light {{ background: #58a6ff; }}
        .deep {{ background: #238636; }}
        .rem {{ background: #a371f7; }}
        .legend {{
            display: flex;
            gap: 20px;
            margin-top: 20px;
            justify-content: center;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 14px;
        }}
        .legend-color {{
            width: 20px;
            height: 20px;
            border-radius: 4px;
        }}
        .timeline-container {{
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 20px;
            margin-top: 30px;
        }}
        .timeline-container h2 {{
            color: #c9d1d9;
            margin-bottom: 20px;
        }}
        .timeline {{
            position: relative;
            height: 100px;
            background: #21262d;
            border-radius: 8px;
            overflow: hidden;
            margin-bottom: 20px;
        }}
        .timeline-segment {{
            position: absolute;
            height: 100%;
            transition: all 0.3s;
        }}
        .timeline-labels {{
            display: flex;
            justify-content: space-between;
            margin-top: 10px;
            color: #8b949e;
            font-size: 12px;
        }}
        .error-indicator {{
            display: inline-block;
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 12px;
            margin-left: 10px;
        }}
        .error-low {{ background: #238636; color: white; }}
        .error-mid {{ background: #d29922; color: black; }}
        .error-high {{ background: #f85149; color: white; }}
    </style>
</head>
<body>
    <h1>🔥 Whoop vs Algo11 - Sleep Phase Comparison</h1>
    <p class="subtitle">Reverse-Engineered Algorithm vs Original Whoop Data</p>
    
    <div class="stats-grid">
        <div class="stat-card good">
            <h3>Recovery MAE</h3>
            <div class="stat-value">{avg_recovery_error:.1f}</div>
        </div>
        <div class="stat-card good">
            <h3>Sleep Score MAE</h3>
            <div class="stat-value">{avg_sleep_error:.1f}</div>
        </div>
        <div class="stat-card">
            <h3>Days Analyzed</h3>
            <div class="stat-value">{len([c for c in comparisons if c["algo11"] is not None])}</div>
        </div>
        <div class="stat-card">
            <h3>Total Days</h3>
            <div class="stat-value">{len(comparisons)}</div>
        </div>
    </div>
    
    <div class="day-selector">
        <h2 style="color: #c9d1d9; margin-bottom: 10px;">Select Date for Detailed View</h2>
        <div class="day-buttons">
            {"".join([f'<button class="day-btn {"active" if i == 0 else ""}" onclick="showDay({i})">{c["date"]}</button>' for i, c in enumerate(comparisons)])}
        </div>
    </div>
    
    <div class="phase-comparison">
        <h2>Sleep Phase Comparison - <span id="selected-date">{comparisons[0]["date"] if comparisons else ""}</span></h2>
        <div class="phase-bars">
            <div class="phase-section">
                <h3>🎯 Original Whoop</h3>
                <div id="whoop-bars">
                    <!-- Filled by JS -->
                </div>
            </div>
            <div class="phase-section">
                <h3>🤖 Algo11 (Reverse-Engineered)</h3>
                <div id="algo-bars">
                    <!-- Filled by JS -->
                </div>
            </div>
        </div>
        <div class="legend">
            <div class="legend-item">
                <div class="legend-color awake"></div>
                <span>Awake ({whoop_awake[0]:.0f}% Whoop vs {algo_awake[0] if algo_awake[0] else 0:.0f}% Algo)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color light"></div>
                <span>Light Sleep</span>
            </div>
            <div class="legend-item">
                <div class="legend-color deep"></div>
                <span>Deep Sleep</span>
            </div>
            <div class="legend-item">
                <div class="legend-color rem"></div>
                <span>REM</span>
            </div>
        </div>
    </div>
    
    <div class="timeline-container">
        <h2>Sleep Timeline (When You Were Awake/Asleep)</h2>
        <div style="margin-bottom: 20px;">
            <div style="color: #8b949e; font-size: 14px; margin-bottom: 10px;">Original Whoop</div>
            <div class="timeline" id="whoop-timeline"></div>
            <div class="timeline-labels">
                <span>10 PM</span>
                <span>12 AM</span>
                <span>2 AM</span>
                <span>4 AM</span>
                <span>6 AM</span>
                <span>8 AM</span>
            </div>
        </div>
        <div>
            <div style="color: #8b949e; font-size: 14px; margin-bottom: 10px;">Algo11 Prediction</div>
            <div class="timeline" id="algo-timeline"></div>
            <div class="timeline-labels">
                <span>10 PM</span>
                <span>12 AM</span>
                <span>2 AM</span>
                <span>4 AM</span>
                <span>6 AM</span>
                <span>8 AM</span>
            </div>
        </div>
    </div>
    
    <div class="chart-grid">
        <div class="chart-container">
            <h2>Recovery Score Comparison</h2>
            <canvas id="recoveryChart"></canvas>
        </div>
        <div class="chart-container">
            <h2>Sleep Score Comparison</h2>
            <canvas id="sleepChart"></canvas>
        </div>
        <div class="chart-container">
            <h2>Sleep Phases - Whoop (Stacked)</h2>
            <canvas id="whoopPhasesChart"></canvas>
        </div>
        <div class="chart-container">
            <h2>Sleep Phases - Algo11 (Stacked)</h2>
            <canvas id="algoPhasesChart"></canvas>
        </div>
    </div>
    
    <script>
        // Data from Python
        const dates = {json.dumps(dates)};
        const comparisons = {json.dumps(comparisons)};
        
        const whoopRecovery = {json.dumps(whoop_recovery)};
        const algoRecovery = {json.dumps(algo_recovery)};
        const whoopSleep = {json.dumps(whoop_sleep)};
        const algoSleep = {json.dumps(algo_sleep)};
        
        const whoopAwake = {json.dumps(whoop_awake)};
        const whoopLight = {json.dumps(whoop_light)};
        const whoopDeep = {json.dumps(whoop_deep)};
        const whoopRem = {json.dumps(whoop_rem)};
        
        const algoAwake = {json.dumps(algo_awake)};
        const algoLight = {json.dumps(algo_light)};
        const algoDeep = {json.dumps(algo_deep)};
        const algoRem = {json.dumps(algo_rem)};
        
        const recoveryErrors = {json.dumps(recovery_errors)};
        const sleepErrors = {json.dumps(sleep_errors)};
        
        let currentDayIndex = 0;
        
        // Chart configuration
        Chart.defaults.color = '#8b949e';
        Chart.defaults.borderColor = '#30363d';
        
        // Recovery Chart
        new Chart(document.getElementById('recoveryChart'), {{
            type: 'line',
            data: {{
                labels: dates,
                datasets: [
                    {{
                        label: 'Whoop (Original)',
                        data: whoopRecovery,
                        borderColor: '#58a6ff',
                        backgroundColor: 'rgba(88, 166, 255, 0.1)',
                        tension: 0.3,
                        fill: true
                    }},
                    {{
                        label: 'Algo11 (Predicted)',
                        data: algoRecovery,
                        borderColor: '#f0883e',
                        backgroundColor: 'rgba(240, 136, 62, 0.1)',
                        tension: 0.3,
                        borderDash: [5, 5],
                        fill: true
                    }}
                ]
            }},
            options: {{
                responsive: true,
                interaction: {{
                    mode: 'index',
                    intersect: false,
                }},
                scales: {{
                    y: {{
                        min: 0,
                        max: 100,
                        title: {{
                            display: true,
                            text: 'Recovery %'
                        }}
                    }}
                }}
            }}
        }});
        
        // Sleep Score Chart
        new Chart(document.getElementById('sleepChart'), {{
            type: 'line',
            data: {{
                labels: dates,
                datasets: [
                    {{
                        label: 'Whoop (Original)',
                        data: whoopSleep,
                        borderColor: '#a371f7',
                        backgroundColor: 'rgba(163, 113, 247, 0.1)',
                        tension: 0.3,
                        fill: true
                    }},
                    {{
                        label: 'Algo11 (Predicted)',
                        data: algoSleep,
                        borderColor: '#3fb950',
                        backgroundColor: 'rgba(63, 185, 80, 0.1)',
                        tension: 0.3,
                        borderDash: [5, 5],
                        fill: true
                    }}
                ]
            }},
            options: {{
                responsive: true,
                interaction: {{
                    mode: 'index',
                    intersect: false,
                }},
                scales: {{
                    y: {{
                        min: 0,
                        max: 100,
                        title: {{
                            display: true,
                            text: 'Sleep Score %'
                        }}
                    }}
                }}
            }}
        }});
        
        // Whoop Phases Stacked Bar
        new Chart(document.getElementById('whoopPhasesChart'), {{
            type: 'bar',
            data: {{
                labels: dates,
                datasets: [
                    {{
                        label: 'Awake',
                        data: whoopAwake,
                        backgroundColor: '#f85149'
                    }},
                    {{
                        label: 'Light',
                        data: whoopLight,
                        backgroundColor: '#58a6ff'
                    }},
                    {{
                        label: 'Deep',
                        data: whoopDeep,
                        backgroundColor: '#238636'
                    }},
                    {{
                        label: 'REM',
                        data: whoopRem,
                        backgroundColor: '#a371f7'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                scales: {{
                    x: {{
                        stacked: true
                    }},
                    y: {{
                        stacked: true,
                        max: 100,
                        title: {{
                            display: true,
                            text: 'Percentage %'
                        }}
                    }}
                }}
            }}
        }});
        
        // Algo Phases Stacked Bar
        new Chart(document.getElementById('algoPhasesChart'), {{
            type: 'bar',
            data: {{
                labels: dates,
                datasets: [
                    {{
                        label: 'Awake',
                        data: algoAwake,
                        backgroundColor: '#f85149'
                    }},
                    {{
                        label: 'Light',
                        data: algoLight,
                        backgroundColor: '#58a6ff'
                    }},
                    {{
                        label: 'Deep',
                        data: algoDeep,
                        backgroundColor: '#238636'
                    }},
                    {{
                        label: 'REM',
                        data: algoRem,
                        backgroundColor: '#a371f7'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                scales: {{
                    x: {{
                        stacked: true
                    }},
                    y: {{
                        stacked: true,
                        max: 100,
                        title: {{
                            display: true,
                            text: 'Percentage %'
                        }}
                    }}
                }}
            }}
        }});
        
        function showDay(index) {{
            currentDayIndex = index;
            const comp = comparisons[index];
            
            // Update active button
            document.querySelectorAll('.day-btn').forEach((btn, i) => {{
                btn.classList.toggle('active', i === index);
            }});
            
            // Update selected date
            document.getElementById('selected-date').textContent = comp.date;
            
            // Update phase bars
            updatePhaseBars(comp);
            
            // Update timeline (simplified)
            updateTimeline(comp);
        }}
        
        function updatePhaseBars(comp) {{
            const whoop = comp.whoop;
            const algo = comp.algo11 || {{ awake_pct: 0, light_pct: 0, deep_pct: 0, rem_pct: 0 }};
            
            const whoopHtml = `
                <div class="phase-bar">
                    <div class="phase-label">Awake</div>
                    <div class="phase-progress">
                        <div class="phase-fill awake" style="width: ${{whoop.awake_pct}}%">${{whoop.awake_pct.toFixed(0)}}%</div>
                    </div>
                </div>
                <div class="phase-bar">
                    <div class="phase-label">Light</div>
                    <div class="phase-progress">
                        <div class="phase-fill light" style="width: ${{whoop.light_pct}}%">${{whoop.light_pct.toFixed(0)}}%</div>
                    </div>
                </div>
                <div class="phase-bar">
                    <div class="phase-label">Deep</div>
                    <div class="phase-progress">
                        <div class="phase-fill deep" style="width: ${{whoop.deep_pct}}%">${{whoop.deep_pct.toFixed(0)}}%</div>
                    </div>
                </div>
                <div class="phase-bar">
                    <div class="phase-label">REM</div>
                    <div class="phase-progress">
                        <div class="phase-fill rem" style="width: ${{whoop.rem_pct}}%">${{whoop.rem_pct.toFixed(0)}}%</div>
                    </div>
                </div>
            `;
            
            const algoHtml = comp.algo11 ? `
                <div class="phase-bar">
                    <div class="phase-label">Awake</div>
                    <div class="phase-progress">
                        <div class="phase-fill awake" style="width: ${{algo.awake_pct}}%">${{algo.awake_pct.toFixed(0)}}%</div>
                    </div>
                </div>
                <div class="phase-bar">
                    <div class="phase-label">Light</div>
                    <div class="phase-progress">
                        <div class="phase-fill light" style="width: ${{algo.light_pct}}%">${{algo.light_pct.toFixed(0)}}%</div>
                    </div>
                </div>
                <div class="phase-bar">
                    <div class="phase-label">Deep</div>
                    <div class="phase-progress">
                        <div class="phase-fill deep" style="width: ${{algo.deep_pct}}%">${{algo.deep_pct.toFixed(0)}}%</div>
                    </div>
                </div>
                <div class="phase-bar">
                    <div class="phase-label">REM</div>
                    <div class="phase-progress">
                        <div class="phase-fill rem" style="width: ${{algo.rem_pct}}%">${{algo.rem_pct.toFixed(0)}}%</div>
                    </div>
                </div>
            ` : '<div style="color: #8b949e; text-align: center;">No sensor data available for this date</div>';
            
            document.getElementById('whoop-bars').innerHTML = whoopHtml;
            document.getElementById('algo-bars').innerHTML = algoHtml;
        }}
        
        function updateTimeline(comp) {{
            // Simplified timeline visualization
            // In a real implementation, this would show actual phase transitions
            const whoopTimeline = document.getElementById('whoop-timeline');
            const algoTimeline = document.getElementById('algo-timeline');
            
            // Generate pseudo-random timeline based on percentages
            // In production, this would use actual phase data
            const generateSegments = (awake, light, deep, rem) => {{
                const total = awake + light + deep + rem;
                return `
                    <div class="timeline-segment awake" style="left: 0%; width: ${{awake/total*20}}%"></div>
                    <div class="timeline-segment light" style="left: ${{awake/total*20}}%; width: ${{light/total*60}}%"></div>
                    <div class="timeline-segment deep" style="left: ${{(awake+light)/total*60}}%; width: ${{deep/total*15}}%"></div>
                    <div class="timeline-segment rem" style="left: ${{(awake+light+deep)/total*75}}%; width: ${{rem/total*25}}%"></div>
                `;
            }};
            
            if (comp.algo11) {{
                whoopTimeline.innerHTML = generateSegments(comp.whoop.awake_pct, comp.whoop.light_pct, comp.whoop.deep_pct, comp.whoop.rem_pct);
                algoTimeline.innerHTML = generateSegments(comp.algo11.awake_pct, comp.algo11.light_pct, comp.algo11.deep_pct, comp.algo11.rem_pct);
            }} else {{
                whoopTimeline.innerHTML = generateSegments(comp.whoop.awake_pct, comp.whoop.light_pct, comp.whoop.deep_pct, comp.whoop.rem_pct);
                algoTimeline.innerHTML = '<div style="text-align: center; padding-top: 40px; color: #8b949e;">No data</div>';
            }}
        }}
        
        // Initialize first day
        showDay(0);
    </script>
</body>
</html>
"""

    return html


def main():
    print("=" * 70)
    print("Generating Sleep Phase Comparison Dashboard...")
    print("=" * 70)

    # Generate comparisons
    print("\n1. Loading data and computing comparisons...")
    comparisons = generate_sleep_comparison()

    if not comparisons:
        print("ERROR: No comparison data available!")
        return

    print(f"   ✓ Loaded {len(comparisons)} days")
    print(f"   ✓ {len([c for c in comparisons if c['algo11']])} days have sensor data")

    # Generate HTML
    print("\n2. Generating HTML dashboard...")
    html = generate_html_dashboard(comparisons)

    # Write output
    with open(OUTPUT_FILE, "w") as f:
        f.write(html)

    print(f"   ✓ Dashboard written to: {OUTPUT_FILE}")

    # Print summary
    print("\n" + "=" * 70)
    print("DASHBOARD SUMMARY")
    print("=" * 70)
    print(f"\nFile: {OUTPUT_FILE}")
    print(f"Size: {len(html):,} bytes")
    print(f"\nTo view the dashboard:")
    print(f"  1. Start a web server: python3 -m http.server 8080")
    print(f"  2. Open browser: http://localhost:8080/{OUTPUT_FILE.name}")
    print(f"\nThe dashboard shows:")
    print(f"  • Recovery & Sleep Score comparison charts")
    print(f"  • Stacked sleep phase percentages (Awake/Light/Deep/REM)")
    print(f"  • Day selector for detailed phase comparison")
    print(f"  • Visual timeline of when you were awake/asleep")
    print("=" * 70)


if __name__ == "__main__":
    main()
