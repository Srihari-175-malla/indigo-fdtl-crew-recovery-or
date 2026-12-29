"""
run_all.py
Master pipeline script executing Stages 0-3 in order and printing an Executive KPI Summary Table.
Also writes outputs/results/executive_kpi_summary.csv for documentation verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
RES_DIR = ROOT / "outputs" / "results"

SCRIPTS = [
    "01_generate_data.py",
    "02_crew_pairing_colgen.py",
    "03_reserve_rostering_milp.py",
    "04_disruption_recovery_milp.py",
]


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 88)
    print(" IndiGo Airlines — FDTL Crew Pairing, Reserve Rostering & Disruption Recovery (Pure OR)")
    print("=" * 88)

    for script in SCRIPTS:
        script_path = SRC_DIR / script
        print(f"\n>>> Running {script} ...")
        res = subprocess.run([sys.executable, str(script_path)], check=True)
        if res.returncode != 0:
            raise RuntimeError(f"{script} failed with exit code {res.returncode}")

    # Load all stage JSON summaries and build Executive KPI Summary Table
    with open(RES_DIR / "stage1_pairing_summary.json", "r", encoding="utf-8") as f:
        s1 = json.load(f)
    with open(RES_DIR / "stage2_rostering_summary.json", "r", encoding="utf-8") as f:
        s2 = json.load(f)
    with open(RES_DIR / "stage3_recovery_summary.json", "r", encoding="utf-8") as f:
        s3 = json.load(f)

    kpi_rows = [
        ("Stage 1: Pairing (ColGen)", "Column Gen Iterations (Legacy / Revised)", f"{s1['legacy']['cg_iterations']} / {s1['revised']['cg_iterations']}"),
        ("Stage 1: Pairing (ColGen)", "Total Legal Pairings Generated (L / R)", f"{s1['legacy']['total_pairings_generated']} / {s1['revised']['total_pairings_generated']}"),
        ("Stage 1: Pairing (ColGen)", "Daily Crew Sets Needed (L -> R)", f"{s1['legacy']['columns_selected_ip']} -> {s1['revised']['columns_selected_ip']} ({s1['delta']['incremental_crew_pct']:+.1f}%)"),
        ("Stage 1: Pairing (ColGen)", "Daily Pairing Cost (L -> R)", f"₹{s1['legacy']['final_ip_obj_inr']/1e5:.2f}L -> ₹{s1['revised']['final_ip_obj_inr']/1e5:.2f}L ({s1['delta']['pairing_cost_increase_pct']:+.1f}%)"),
        ("Stage 1: Pairing (ColGen)", "LP-to-IP Integrality Gap (L / R)", f"{s1['legacy']['integrality_gap_pct']:.2f}% / {s1['revised']['integrality_gap_pct']:.2f}%"),
        ("Stage 1: Pairing (ColGen)", "Avg Crew Utilization (L -> R)", f"{s1['legacy']['avg_crew_utilization_pct']:.1f}% -> {s1['revised']['avg_crew_utilization_pct']:.1f}%"),
        ("Stage 1: Pairing (ColGen)", "Deadhead & Hotel Cost / Day (L -> R)", f"₹{s1['legacy']['total_deadhead_cost_inr']/1e5:.2f}L -> ₹{s1['revised']['total_deadhead_cost_inr']/1e5:.2f}L"),
        ("Stage 2: 7-Day Rostering", "Active Weekly Roster Sets (L -> R)", f"{s2['legacy']['total_active_crew_sets']} -> {s2['revised']['total_active_crew_sets']} ({s2['delta']['headcount_increase_pct']:+.1f}%)"),
        ("Stage 2: 7-Day Rostering", "Solver Status (8 Base x Regime)", f"{sum(1 for r in s2['legacy']['per_base']+s2['revised']['per_base'] if r['status']=='Optimal')}/8 Optimal; rest time-limited (25s)"),
        ("Stage 2: 7-Day Rostering", "Pilot Equivalents Required (L -> R)", f"{s2['legacy']['total_pilots_equivalent']} -> {s2['revised']['total_pilots_equivalent']} (+{s2['delta']['extra_pilots_equiv']} pilots)"),
        ("Stage 2: 7-Day Rostering", "Avg Off Days / Week (L -> R)", f"{s2['legacy']['avg_off_days_per_week']:.2f} -> {s2['revised']['avg_off_days_per_week']:.2f} days"),
        ("Stage 2: Reserve Monte Carlo", "Optimal Reserve Buffer Ratio", f"{s2['monte_carlo_reserve']['optimal_reserve_buffer_pct']:.1f}% ({s2['monte_carlo_reserve']['optimal_reserve_pilots_equiv']} pilots)"),
        ("Stage 2: Reserve Monte Carlo", "Expected Weekly Cost @ Optimal Buffer", f"₹{s2['monte_carlo_reserve']['optimal_expected_total_cost_wk_inr']/1e5:.2f}L/wk (P95 ₹{s2['monte_carlo_reserve']['optimal_p95_total_cost_wk_inr']/1e5:.2f}L)"),
        ("Stage 2: Reserve Monte Carlo", "Savings vs. 5% Under-Buffered Roster", f"₹{s2['monte_carlo_reserve']['savings_vs_5pct_underbuffered_wk_inr']/1e5:.2f}L/wk ({s2['monte_carlo_reserve']['savings_vs_5pct_underbuffered_pct']:.1f}%)"),
        ("Stage 3: Disruption Recovery", "Disrupted Pairings / Flight Legs", f"{s3['disrupted_pairings_count']} pairings / {s3['disrupted_flights_count']} legs"),
        ("Stage 3: Disruption Recovery", "Flights Saved (vs. Cancel-All)", f"{s3['milp_recovery']['flights_saved']}/{s3['disrupted_flights_count']} ({s3['impact']['flights_saved_pct']:.1f}%)"),
        ("Stage 3: Disruption Recovery", "Cancellation Cost Avoided", f"₹{s3['impact']['cancellation_cost_avoided_inr']/1e5:.2f}L"),
        ("Stage 3: Disruption Recovery", "Net Total Disruption Cost Saved", f"₹{s3['impact']['net_cost_avoided_inr']/1e5:.2f}L ({s3['impact']['net_cost_reduction_pct']:.1f}% cut)"),
        ("Stage 3: Disruption Recovery", "Passenger-Disruption Minutes Cut", f"{s3['impact']['pax_disruption_min_cut']:,.0f} min ({s3['impact']['pax_disruption_min_cut_pct']:.1f}%)"),
        ("Stage 3: Disruption Recovery", "Recovery MILP Solve Time", f"{s3['milp_recovery']['solve_time_sec']:.3f} sec ({s3['milp_recovery']['status']})"),
    ]

    kpi_df = pd.DataFrame(kpi_rows, columns=["Stage", "Metric", "Value"])
    kpi_df.to_csv(RES_DIR / "executive_kpi_summary.csv", index=False)

    print("\n" + "=" * 88)
    print(" EXECUTIVE KPI SUMMARY TABLE")
    print("=" * 88)
    print(f"{'Stage':<30s} | {'Metric':<38s} | {'Value'}")
    print("-" * 88)
    for stage, metric, val in kpi_rows:
        print(f"{stage:<30s} | {metric:<38s} | {val}")
    print("=" * 88)
    print(f"Total end-to-end runtime: {time.perf_counter() - t_start:.2f}s")
    print(f"KPI summary saved to: {RES_DIR / 'executive_kpi_summary.csv'}")


if __name__ == "__main__":
    main()
