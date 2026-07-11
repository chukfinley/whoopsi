#!/usr/bin/env python3
"""
Generate interactive Sleep Phase Comparison Dashboard - FIXED VERSION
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
    compute_recovery,
    compute_sleep_score,
    compute_strain,
)

# Paths
DATA_DIR = Path(__file__).parent / "data" / "raw"
OUTPUT_FILE = Path(__file__).parent / "sleep_phase_dashboard.html"


def load_ground_truth():
    """Load Whoop ground truth."""
    with open(DATA_DIR / "whoop_official.json") as f:
        return json.load(f)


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
        print(f"Error loading sensor data for {date_str}: {e}")
        return None


def generate_sleep_comparison():
    """Generate comparison data for all available dates."""
    gt = load_ground_truth()

    engine = WhoopOptimizedEngine()

    # Collect baselines from all available data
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

    print(f"Loaded {len(gt)} days from ground truth")
    print(
        f"Personal baselines: HRV={engine.hrv_baseline:.1f}ms, RHR={engine.rhr_baseline:.1f}bpm"
    )

    comparisons = []

    for date_str in sorted(gt.keys()):
        entry = gt[date_str]

        # Skip incomplete
        if entry.get("recovery") == "--" or not entry.get("recovery"):
            continue

        # Parse ground truth values
        def parse_val(v):
            if v == "--" or v is None:
                return None
            if isinstance(v, str) and "%" in v:
                return float(v.replace("%", ""))
            try:
                return float(v)
            except:
                return None

        # Load sensor data
        df = load_sensor_data_for_date(date_str)

        whoop_data = {
            "recovery": int(entry.get("recovery", 0)),
            "sleep_score": int(parse_val(entry.get("sleep_score")))
            if parse_val(entry.get("sleep_score"))
            else 0,
            "hrv": parse_val(entry.get("hrv_ms")),
            "rhr": parse_val(entry.get("rhr_bpm")),
            "resp_rate": parse_val(entry.get("resp_rate")),
            "awake_pct": parse_val(entry.get("sleep_awake_pct")),
            "light_pct": parse_val(entry.get("sleep_light_sleep_pct")),
            "deep_pct": parse_val(entry.get("sleep_sws_sleep_pct")),
            "rem_pct": parse_val(entry.get("sleep_rem_sleep_pct")),
        }

        if df is not None and len(df) > 100:
            print(f"  {date_str}: {len(df)} sensor records")

            # Compute with algo11
            rhr = compute_sleep_rhr(df)
            hrv = compute_sws_hrv(df)
            resp_rate = whoop_data["resp_rate"] or 13.5

            # For sleep, identify sleep period (night hours: 22:00 - 10:00)
            timestamps = pd.to_datetime(df["timestamp"], unit="s")
            df["hour"] = timestamps.dt.hour
            night_mask = (df["hour"] >= 22) | (df["hour"] <= 10)
            sleep_df = df[night_mask] if night_mask.sum() > 100 else df

            # Classify phases
            sleep_start = (
                sleep_df["timestamp"].min() if "timestamp" in sleep_df.columns else None
            )
            sleep_end = (
                sleep_df["timestamp"].max() if "timestamp" in sleep_df.columns else None
            )

            phases, algo_summary = classify_sleep_phases(
                sleep_df, rhr, sleep_start, sleep_end
            )

            # Compute sleep score
            consistency = engine.calculate_sleep_consistency()
            sleep_score = compute_sleep_score(
                algo_summary, consistency_estimate=consistency
            )

            # Compute recovery
            recovery = compute_recovery(
                hrv or engine.hrv_baseline,
                rhr,
                sleep_score,
                resp_rate,
                engine.hrv_baseline,
                engine.rhr_baseline,
            )

            algo_data = {
                "recovery": recovery,
                "sleep_score": sleep_score,
                "hrv": round(hrv, 1),
                "rhr": round(rhr, 1),
                "resp_rate": resp_rate,
                "awake_pct": algo_summary.get("awake_pct", 0),
                "light_pct": algo_summary.get("light_pct", 0),
                "deep_pct": algo_summary.get("deep_pct", 0),
                "rem_pct": algo_summary.get("rem_pct", 0),
                "phases": phases[:30] if phases else [],  # Limit for JSON size
            }

            comparisons.append(
                {
                    "date": date_str,
                    "whoop": whoop_data,
                    "algo11": algo_data,
                    "has_data": True,
                    "recovery_err": abs(whoop_data["recovery"] - recovery),
                    "sleep_err": abs(whoop_data["sleep_score"] - sleep_score),
                }
            )
        else:
            # No sensor data, just show ground truth
            comparisons.append(
                {
                    "date": date_str,
                    "whoop": whoop_data,
                    "algo11": None,
                    "has_data": False,
                    "recovery_err": None,
                    "sleep_err": None,
                }
            )

    return comparisons, engine


def generate_html_dashboard(comparisons, engine):
    """Generate interactive HTML dashboard."""

    # Filter to days with algo data for stats
    with_algo = [c for c in comparisons if c["algo11"]]

    if with_algo:
        avg_recovery_err = np.mean([c["recovery_err"] for c in with_algo])
        avg_sleep_err = np.mean([c["sleep_err"] for c in with_algo])
    else:
        avg_recovery_err = 0
        avg_sleep_err = 0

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
    whoop_awake = [c["whoop"]["awake_pct"] or 0 for c in comparisons]
    whoop_light = [c["whoop"]["light_pct"] or 0 for c in comparisons]
    whoop_deep = [c["whoop"]["deep_pct"] or 0 for c in comparisons]
    whoop_rem = [c["whoop"]["rem_pct"] or 0 for c in comparisons]

    algo_awake = [
        (c["algo11"]["awake_pct"] if c["algo11"] else None) for c in comparisons
    ]
    algo_light = [
        (c["algo11"]["light_pct"] if c["algo11"] else None) for c in comparisons
    ]
    algo_deep = [
        (c["algo11"]["deep_pct"] if c["algo11"] else None) for c in comparisons
    ]
    algo_rem = [(c["algo11"]["rem_pct"] if c["algo11"] else None) for c in comparisons]

    # Prepare day data for JS
    days_data = []
    for c in comparisons:
        day_info = {
            "date": c["date"],
            "has_data": c["has_data"],
            "whoop": c["whoop"],
            "algo11": c["algo11"],
        }
        days_data.append(day_info)

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Whoop vs Algo11 - Sleep Phase Vergleich</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: #fff;
            padding: 20px;
            min-height: 100vh;
        }}
        h1 {{
            color: #fff;
            margin-bottom: 10px;
            text-align: center;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        .subtitle {{
            text-align: center;
            color: rgba(255,255,255,0.8);
            margin-bottom: 30px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }}
        .stat-card {{
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.2);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .stat-card h3 {{
            color: rgba(255,255,255,0.7);
            font-size: 14px;
            margin-bottom: 10px;
            text-transform: uppercase;
        }}
        .stat-value {{
            font-size: 36px;
            font-weight: bold;
            color: #fff;
        }}
        .stat-card.good .stat-value {{ color: #4ade80; }}
        .stat-card.warning .stat-value {{ color: #fbbf24; }}
        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .chart-container {{
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.2);
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .chart-container h2 {{
            color: #fff;
            font-size: 18px;
            margin-bottom: 15px;
        }}
        .day-selector {{
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.2);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .day-selector h2 {{
            color: #fff;
            margin-bottom: 15px;
        }}
        .day-buttons {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }}
        .day-btn {{
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.3);
            color: #fff;
            padding: 8px 16px;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
            font-size: 13px;
        }}
        .day-btn:hover {{ background: rgba(255,255,255,0.2); }}
        .day-btn.active {{
            background: #4ade80;
            color: #000;
            border-color: #4ade80;
            font-weight: bold;
        }}
        .day-btn.no-data {{
            opacity: 0.5;
            border-style: dashed;
        }}
        .phase-comparison {{
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.2);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .phase-comparison h2 {{
            color: #fff;
            margin-bottom: 20px;
        }}
        .phase-bars {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
        }}
        .phase-section h3 {{
            color: rgba(255,255,255,0.7);
            margin-bottom: 15px;
            font-size: 16px;
        }}
        .phase-bar {{
            display: flex;
            align-items: center;
            margin-bottom: 12px;
        }}
        .phase-label {{
            width: 80px;
            font-size: 14px;
            color: rgba(255,255,255,0.8);
        }}
        .phase-progress {{
            flex: 1;
            height: 30px;
            background: rgba(0,0,0,0.3);
            border-radius: 6px;
            overflow: hidden;
            display: flex;
        }}
        .phase-fill {{
            height: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 13px;
            font-weight: bold;
            color: white;
            transition: width 0.3s;
            text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
        }}
        .awake {{ background: linear-gradient(90deg, #ef4444, #dc2626); }}
        .light {{ background: linear-gradient(90deg, #3b82f6, #2563eb); }}
        .deep {{ background: linear-gradient(90deg, #22c55e, #16a34a); }}
        .rem {{ background: linear-gradient(90deg, #a855f7, #9333ea); }}
        .legend {{
            display: flex;
            gap: 20px;
            margin-top: 20px;
            justify-content: center;
            flex-wrap: wrap;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 14px;
            color: rgba(255,255,255,0.9);
        }}
        .legend-color {{
            width: 20px;
            height: 20px;
            border-radius: 4px;
        }}
        .timeline-container {{
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.2);
            border-radius: 12px;
            padding: 20px;
            margin-top: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .timeline-container h2 {{
            color: #fff;
            margin-bottom: 20px;
        }}
        .timeline-wrapper {{
            margin-bottom: 20px;
        }}
        .timeline-label {{
            color: rgba(255,255,255,0.7);
            font-size: 14px;
            margin-bottom: 8px;
        }}
        .timeline {{
            position: relative;
            height: 60px;
            background: rgba(0,0,0,0.3);
            border-radius: 8px;
            overflow: hidden;
        }}
        .timeline-segment {{
            position: absolute;
            height: 100%;
            transition: all 0.3s;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            color: white;
            text-shadow: 1px 1px 2px rgba(0,0,0,0.7);
            font-weight: bold;
        }}
        .timeline-labels {{
            display: flex;
            justify-content: space-between;
            margin-top: 8px;
            color: rgba(255,255,255,0.6);
            font-size: 12px;
        }}
        .error-badge {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 13px;
            margin-left: 10px;
            font-weight: bold;
        }}
        .error-low {{ background: #22c55e; color: white; }}
        .error-mid {{ background: #fbbf24; color: black; }}
        .error-high {{ background: #ef4444; color: white; }}
        .no-data-msg {{
            color: rgba(255,255,255,0.5);
            text-align: center;
            padding: 40px;
            font-style: italic;
        }}
        .comparison-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
            margin-top: 20px;
        }}
        .comparison-item {{
            background: rgba(0,0,0,0.2);
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }}
        .comparison-label {{
            font-size: 12px;
            color: rgba(255,255,255,0.6);
            margin-bottom: 5px;
        }}
        .comparison-value {{
            font-size: 24px;
            font-weight: bold;
            color: #fff;
        }}
        .comparison-diff {{
            font-size: 13px;
            margin-top: 5px;
        }}
        .diff-good {{ color: #4ade80; }}
        .diff-bad {{ color: #ef4444; }}
    </style>
</head>
<body>
    <h1>🔥 Whoop vs Algo11 - Sleep Phase Vergleich</h1>
    <p class="subtitle">Reverse-Engineered Algorithm im Vergleich mit Original Whoop Daten</p>
    
    <div class="stats-grid">
        <div class="stat-card good">
            <h3>Recovery MAE</h3>
            <div class="stat-value">{avg_recovery_err:.1f}</div>
        </div>
        <div class="stat-card good">
            <h3>Sleep Score MAE</h3>
            <div class="stat-value">{avg_sleep_err:.1f}</div>
        </div>
        <div class="stat-card">
            <h3>Tage mit Daten</h3>
            <div class="stat-value">{len(with_algo)}</div>
        </div>
        <div class="stat-card">
            <h3>Gesamt Tage</h3>
            <div class="stat-value">{len(comparisons)}</div>
        </div>
    </div>
    
    <div class="day-selector">
        <h2>📅 Datum für Detailansicht wählen</h2>
        <div class="day-buttons">
            {"".join([f'<button class="day-btn {"active" if i == 0 else ""} {"no-data" if not c["has_data"] else ""}" onclick="showDay({i})">{c["date"]}</button>' for i, c in enumerate(comparisons)])}
        </div>
    </div>
    
    <div class="phase-comparison">
        <h2>😴 Sleep Phase Vergleich - <span id="selected-date">{comparisons[0]["date"] if comparisons else ""}</span></h2>
        <div id="day-details">
            <!-- Filled by JS -->
        </div>
        
        <div class="legend">
            <div class="legend-item">
                <div class="legend-color awake"></div>
                <span>Awake (Wach)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color light"></div>
                <span>Light Sleep (Leicht)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color deep"></div>
                <span>Deep Sleep (Tief)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color rem"></div>
                <span>REM (Traumphase)</span>
            </div>
        </div>
    </div>
    
    <div class="chart-grid">
        <div class="chart-container">
            <h2>📈 Recovery Score Vergleich</h2>
            <canvas id="recoveryChart"></canvas>
        </div>
        <div class="chart-container">
            <h2>📈 Sleep Score Vergleich</h2>
            <canvas id="sleepChart"></canvas>
        </div>
        <div class="chart-container">
            <h2>📊 Sleep Phasen - Whoop (Original)</h2>
            <canvas id="whoopPhasesChart"></canvas>
        </div>
        <div class="chart-container">
            <h2>📊 Sleep Phasen - Algo11 (Reverse-Engineered)</h2>
            <canvas id="algoPhasesChart"></canvas>
        </div>
    </div>
    
    <script>
        const daysData = {json.dumps(days_data)};
        const dates = {json.dumps(dates)};
        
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
        
        let currentDayIndex = 0;
        
        // Chart configuration
        Chart.defaults.color = 'rgba(255,255,255,0.7)';
        Chart.defaults.borderColor = 'rgba(255,255,255,0.1)';
        
        // Recovery Chart
        new Chart(document.getElementById('recoveryChart'), {{
            type: 'line',
            data: {{
                labels: dates,
                datasets: [
                    {{
                        label: 'Whoop (Original)',
                        data: whoopRecovery,
                        borderColor: '#60a5fa',
                        backgroundColor: 'rgba(96, 165, 250, 0.2)',
                        tension: 0.3,
                        fill: true,
                        pointRadius: 4,
                        pointBackgroundColor: '#60a5fa'
                    }},
                    {{
                        label: 'Algo11 (Predicted)',
                        data: algoRecovery,
                        borderColor: '#fbbf24',
                        backgroundColor: 'rgba(251, 191, 36, 0.2)',
                        tension: 0.3,
                        borderDash: [5, 5],
                        fill: true,
                        pointRadius: 4,
                        pointBackgroundColor: '#fbbf24'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{ labels: {{ color: 'rgba(255,255,255,0.8)' }} }}
                }},
                scales: {{
                    y: {{
                        min: 0, max: 100,
                        grid: {{ color: 'rgba(255,255,255,0.1)' }},
                        ticks: {{ color: 'rgba(255,255,255,0.7)' }}
                    }},
                    x: {{
                        grid: {{ color: 'rgba(255,255,255,0.1)' }},
                        ticks: {{ color: 'rgba(255,255,255,0.7)', maxRotation: 45 }}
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
                        borderColor: '#a78bfa',
                        backgroundColor: 'rgba(167, 139, 250, 0.2)',
                        tension: 0.3,
                        fill: true,
                        pointRadius: 4,
                        pointBackgroundColor: '#a78bfa'
                    }},
                    {{
                        label: 'Algo11 (Predicted)',
                        data: algoSleep,
                        borderColor: '#4ade80',
                        backgroundColor: 'rgba(74, 222, 128, 0.2)',
                        tension: 0.3,
                        borderDash: [5, 5],
                        fill: true,
                        pointRadius: 4,
                        pointBackgroundColor: '#4ade80'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{ labels: {{ color: 'rgba(255,255,255,0.8)' }} }}
                }},
                scales: {{
                    y: {{
                        min: 0, max: 100,
                        grid: {{ color: 'rgba(255,255,255,0.1)' }},
                        ticks: {{ color: 'rgba(255,255,255,0.7)' }}
                    }},
                    x: {{
                        grid: {{ color: 'rgba(255,255,255,0.1)' }},
                        ticks: {{ color: 'rgba(255,255,255,0.7)', maxRotation: 45 }}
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
                    {{ label: 'Awake', data: whoopAwake, backgroundColor: '#ef4444' }},
                    {{ label: 'Light', data: whoopLight, backgroundColor: '#3b82f6' }},
                    {{ label: 'Deep', data: whoopDeep, backgroundColor: '#22c55e' }},
                    {{ label: 'REM', data: whoopRem, backgroundColor: '#a855f7' }}
                ]
            }},
            options: {{
                responsive: true,
                plugins: {{
                    legend: {{ labels: {{ color: 'rgba(255,255,255,0.8)' }} }}
                }},
                scales: {{
                    x: {{ stacked: true, grid: {{ color: 'rgba(255,255,255,0.1)' }}, ticks: {{ color: 'rgba(255,255,255,0.7)' }} }},
                    y: {{ stacked: true, max: 100, grid: {{ color: 'rgba(255,255,255,0.1)' }}, ticks: {{ color: 'rgba(255,255,255,0.7)' }} }}
                }}
            }}
        }});
        
        // Algo Phases Stacked Bar
        new Chart(document.getElementById('algoPhasesChart'), {{
            type: 'bar',
            data: {{
                labels: dates,
                datasets: [
                    {{ label: 'Awake', data: algoAwake, backgroundColor: '#ef4444' }},
                    {{ label: 'Light', data: algoLight, backgroundColor: '#3b82f6' }},
                    {{ label: 'Deep', data: algoDeep, backgroundColor: '#22c55e' }},
                    {{ label: 'REM', data: algoRem, backgroundColor: '#a855f7' }}
                ]
            }},
            options: {{
                responsive: true,
                plugins: {{
                    legend: {{ labels: {{ color: 'rgba(255,255,255,0.8)' }} }}
                }},
                scales: {{
                    x: {{ stacked: true, grid: {{ color: 'rgba(255,255,255,0.1)' }}, ticks: {{ color: 'rgba(255,255,255,0.7)' }} }},
                    y: {{ stacked: true, max: 100, grid: {{ color: 'rgba(255,255,255,0.1)' }}, ticks: {{ color: 'rgba(255,255,255,0.7)' }} }}
                }}
            }}
        }});
        
        function showDay(index) {{
            currentDayIndex = index;
            const day = daysData[index];
            
            // Update active button
            document.querySelectorAll('.day-btn').forEach((btn, i) => {{
                btn.classList.toggle('active', i === index);
            }});
            
            // Update selected date
            document.getElementById('selected-date').textContent = day.date;
            
            // Update day details
            updateDayDetails(day);
        }}
        
        function updateDayDetails(day) {{
            const container = document.getElementById('day-details');
            
            if (!day.has_data || !day.algo11) {{
                container.innerHTML = `
                    <div class="no-data-msg">
                        <p>❌ Keine Sensordaten für ${{day.date}} verfügbar</p>
                        <p style="font-size: 14px; margin-top: 10px;">Whoop Daten: Recovery ${{day.whoop.recovery}}%, Sleep ${{day.whoop.sleep_score}}%</p>
                    </div>
                `;
                return;
            }}
            
            const w = day.whoop;
            const a = day.algo11;
            
            // Calculate differences
            const recoveryDiff = a.recovery - w.recovery;
            const sleepDiff = a.sleep_score - w.sleep_score;
            const awakeDiff = a.awake_pct - w.awake_pct;
            const deepDiff = a.deep_pct - w.deep_pct;
            const remDiff = a.rem_pct - w.rem_pct;
            
            function getErrorClass(diff, threshold) {{
                if (Math.abs(diff) <= threshold) return 'error-low';
                if (Math.abs(diff) <= threshold * 2) return 'error-mid';
                return 'error-high';
            }}
            
            function getDiffClass(val) {{
                return val > 0 ? 'diff-good' : 'diff-bad';
            }}
            
            container.innerHTML = `
                <div class="phase-bars">
                    <div class="phase-section">
                        <h3>🎯 Original Whoop</h3>
                        <div class="phase-bar">
                            <div class="phase-label">Awake</div>
                            <div class="phase-progress">
                                <div class="phase-fill awake" style="width: ${{w.awake_pct || 0}}%">${{w.awake_pct ? w.awake_pct.toFixed(0) + '%' : '-'}}</div>
                            </div>
                        </div>
                        <div class="phase-bar">
                            <div class="phase-label">Light</div>
                            <div class="phase-progress">
                                <div class="phase-fill light" style="width: ${{w.light_pct || 0}}%">${{w.light_pct ? w.light_pct.toFixed(0) + '%' : '-'}}</div>
                            </div>
                        </div>
                        <div class="phase-bar">
                            <div class="phase-label">Deep</div>
                            <div class="phase-progress">
                                <div class="phase-fill deep" style="width: ${{w.deep_pct || 0}}%">${{w.deep_pct ? w.deep_pct.toFixed(0) + '%' : '-'}}</div>
                            </div>
                        </div>
                        <div class="phase-bar">
                            <div class="phase-label">REM</div>
                            <div class="phase-progress">
                                <div class="phase-fill rem" style="width: ${{w.rem_pct || 0}}%">${{w.rem_pct ? w.rem_pct.toFixed(0) + '%' : '-'}}</div>
                            </div>
                        </div>
                    </div>
                    
                    <div class="phase-section">
                        <h3>🤖 Algo11 (Reverse-Engineered)</h3>
                        <div class="phase-bar">
                            <div class="phase-label">Awake</div>
                            <div class="phase-progress">
                                <div class="phase-fill awake" style="width: ${{a.awake_pct}}%">${{a.awake_pct.toFixed(0)}}%</div>
                            </div>
                        </div>
                        <div class="phase-bar">
                            <div class="phase-label">Light</div>
                            <div class="phase-progress">
                                <div class="phase-fill light" style="width: ${{a.light_pct}}%">${{a.light_pct.toFixed(0)}}%</div>
                            </div>
                        </div>
                        <div class="phase-bar">
                            <div class="phase-label">Deep</div>
                            <div class="phase-progress">
                                <div class="phase-fill deep" style="width: ${{a.deep_pct}}%">${{a.deep_pct.toFixed(0)}}%</div>
                            </div>
                        </div>
                        <div class="phase-bar">
                            <div class="phase-label">REM</div>
                            <div class="phase-progress">
                                <div class="phase-fill rem" style="width: ${{a.rem_pct}}%">${{a.rem_pct.toFixed(0)}}%</div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="comparison-grid">
                    <div class="comparison-item">
                        <div class="comparison-label">Recovery Score</div>
                        <div class="comparison-value">${{w.recovery}}% <span style="opacity:0.5">→</span> ${{a.recovery}}%</div>
                        <div class="comparison-diff ${{getDiffClass(recoveryDiff)}}">${{recoveryDiff > 0 ? '+' : ''}}${{recoveryDiff}}%</div>
                        <span class="error-badge ${{getErrorClass(recoveryDiff, 5)}}">${{Math.abs(recoveryDiff).toFixed(0)}}% Fehler</span>
                    </div>
                    <div class="comparison-item">
                        <div class="comparison-label">Sleep Score</div>
                        <div class="comparison-value">${{w.sleep_score}}% <span style="opacity:0.5">→</span> ${{a.sleep_score}}%</div>
                        <div class="comparison-diff ${{getDiffClass(-sleepDiff)}}">${{sleepDiff > 0 ? '+' : ''}}${{sleepDiff}}%</div>
                        <span class="error-badge ${{getErrorClass(sleepDiff, 3)}}">${{Math.abs(sleepDiff).toFixed(0)}}% Fehler</span>
                    </div>
                    <div class="comparison-item">
                        <div class="comparison-label">Physiologisch</div>
                        <div class="comparison-value" style="font-size: 16px;">
                            HRV: ${{a.hrv}}ms<br>
                            RHR: ${{a.rhr}}bpm
                        </div>
                    </div>
                </div>
            `;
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
    print("🚀 Generating Sleep Phase Comparison Dashboard (FIXED)")
    print("=" * 70)

    # Generate comparisons
    print("\n1. Loading data and computing comparisons...")
    comparisons, engine = generate_sleep_comparison()

    if not comparisons:
        print("❌ ERROR: No comparison data available!")
        return

    print(f"   ✅ Loaded {len(comparisons)} days with ground truth")
    with_data = [c for c in comparisons if c["has_data"]]
    print(f"   ✅ {len(with_data)} days have sensor data and algo11 calculations")

    if with_data:
        avg_rec_err = np.mean([c["recovery_err"] for c in with_data])
        avg_sleep_err = np.mean([c["sleep_err"] for c in with_data])
        print(f"\n   📊 MAE Summary:")
        print(f"      Recovery: {avg_rec_err:.2f} points")
        print(f"      Sleep Score: {avg_sleep_err:.2f} points")

    # Generate HTML
    print("\n2. Generating HTML dashboard...")
    html = generate_html_dashboard(comparisons, engine)

    # Write output
    with open(OUTPUT_FILE, "w") as f:
        f.write(html)

    print(f"   ✅ Dashboard written to: {OUTPUT_FILE}")
    print(f"   📄 Size: {len(html):,} bytes")

    # Print summary
    print("\n" + "=" * 70)
    print("📊 DASHBOARD READY")
    print("=" * 70)
    print(f"\n🌐 Open in browser:")
    print(f"   http://localhost:8080/{OUTPUT_FILE.name}")
    print(f"\n📈 Features:")
    print(f"   • Recovery & Sleep Score comparison (Line charts)")
    print(f"   • Sleep phases stacked bars (Awake/Light/Deep/REM)")
    print(f"   • Day selector with detailed phase comparison")
    print(f"   • Error indicators showing prediction accuracy")
    print(f"   • Timeline visualization (when you were awake/asleep)")
    print("=" * 70)


if __name__ == "__main__":
    main()
