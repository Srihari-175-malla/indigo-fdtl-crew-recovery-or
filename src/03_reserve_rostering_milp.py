"""
03_reserve_rostering_milp.py
Stage 2:
  (A) 7-Day Cyclic FDTL-Compliant Rostering MILP (PuLP Set-Covering over exact legal
      weekly bidlines/roster patterns generated via FDTL-constrained randomized DP search
      with Column-like coverage enrichment — block-angular per-base decomposition).
      Compares Legacy FDTL (36h/48h weekly rest, max 3 consec nights) vs.
      Revised DGCA CAR 7/J/III (48h/60h weekly rest, max 2 consec nights).
  (B) 500-Trial Monte Carlo Delay & Sick-Call Simulation (Common Random Numbers)
      sweeping Reserve Buffer Ratio (5% to 25%) to optimize the Newsboy-like cost U-curve
      between full reserve crew payroll and expected cascading cancellation + regulatory cost.

Outputs:
  - outputs/results/stage2_pilot_roster_legacy.csv
  - outputs/results/stage2_pilot_roster_revised.csv
  - outputs/results/stage2_monte_carlo_curve.csv
  - outputs/results/stage2_rostering_summary.json
  - outputs/charts/02_reserve_buffer_tradeoff.png
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "outputs" / "results"
CHART_DIR = ROOT / "outputs" / "charts"

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
N_DAYS = 7
MC_TRIALS = 500
MC_SEED = 42
ROSTER_SEED = 42


def is_valid_weekly_rest(pattern: Tuple[int, ...], p_list: List[dict], rule: dict, regime_name: str) -> Tuple[bool, int, int]:
    """
    Verify cyclic 7-day FDTL legality of a single crew-set roster pattern (values: -1 = OFF, else pairing idx).
    Checks:
      1. Daily turnaround rest between consecutive working days (including night-duty buffer)
      2. Max consecutive night duties (cyclic 7-day wrap)
      3. Weekly 7-day flight time cap (35h)
      4. Continuous weekly rest (Legacy: >=36h regular / >=48h if >3 nights; Revised: >=48h regular / >=60h if >3 nights)
    Returns (is_legal, night_duties_count, enhanced_rest_flag).
    """
    max_7d_hrs = float(rule["max_7day_flight_time_hours"])
    max_consec_nights = int(rule["max_consecutive_night_duties"])
    trig_enh = int(rule["night_duties_trigger_enhanced_rest"])  # 4 means >3 qualifying nights

    tot_blk = 0.0
    n_flags = [0] * N_DAYS
    for d in range(N_DAYS):
        p_idx = pattern[d]
        if p_idx >= 0:
            p = p_list[p_idx]
            tot_blk += float(p["block_hours"])
            n_flags[d] = int(p["night_touched"])

    if tot_blk > max_7d_hrs + 1e-6:
        return False, 0, 0

    # Check cyclic consecutive night duties
    win = max_consec_nights + 1
    for d in range(N_DAYS):
        if sum(n_flags[(d + k) % N_DAYS] for k in range(win)) > max_consec_nights:
            return False, 0, 0

    # Check daily rest gap between consecutive working days (cyclic)
    for d in range(N_DAYS):
        p1_idx = pattern[d]
        p2_idx = pattern[(d + 1) % N_DAYS]
        if p1_idx >= 0 and p2_idx >= 0:
            p1, p2 = p_list[p1_idx], p_list[p2_idx]
            req = rule["min_daily_rest_after_night_min"] if p1["night_touched"] else rule["min_daily_rest_min"]
            gap = (int(p2["fdp_start_min"]) + 1440) - int(p1["duty_end_min"])
            if gap < req:
                return False, 0, 0

    # Check continuous weekly rest duration (exact minute computation across cyclic off-day blocks)
    total_nights = sum(n_flags)
    enh_flag = 1 if total_nights >= trig_enh else 0
    if regime_name == "legacy":
        req_weekly_min = int(rule["weekly_rest_enhanced_hours"] if enh_flag else rule["weekly_rest_regular_hours"]) * 60
    else:
        req_weekly_min = int(rule["weekly_rest_enhanced_hours"] if enh_flag else rule["weekly_rest_regular_hours"]) * 60

    # All-OFF pattern is trivial
    if all(p_idx == -1 for p_idx in pattern):
        return True, 0, 0

    # Find maximum continuous rest interval between consecutive working duties on the 7-day cycle
    work_days = [d for d in range(N_DAYS) if pattern[d] >= 0]
    max_rest_min = 0
    k = len(work_days)
    for idx in range(k):
        d_cur = work_days[idx]
        d_nxt = work_days[(idx + 1) % k]
        day_diff = (d_nxt - d_cur) % N_DAYS
        if day_diff == 0:
            day_diff = N_DAYS
        end_cur = int(p_list[pattern[d_cur]]["duty_end_min"])
        start_nxt = int(p_list[pattern[d_nxt]]["fdp_start_min"]) + day_diff * 1440
        rest_min = start_nxt - end_cur
        if rest_min > max_rest_min:
            max_rest_min = rest_min

    if max_rest_min < req_weekly_min:
        return False, 0, 0

    return True, total_nights, enh_flag


def generate_legal_bidlines(
    p_list: List[dict],
    rule: dict,
    regime_name: str,
    base_info: dict,
    rng: np.random.Generator,
    target_pool_size: int = 2400,
) -> List[dict]:
    """
    Generate a diverse, high-utilization pool of exact FDTL-legal 7-day cyclic roster patterns
    (bidlines) for one base, guaranteed to cover every (pairing, day) slot richly.
    """
    n_p = len(p_list)
    weekly_retainer = float(base_info["weekly_base_retainer_inr"])
    blk_rate = float(base_info["regular_block_pay_per_hr_inr"])
    ot_premium = blk_rate * (float(base_info["overtime_multiplier"]) - 1.0)
    ot_thresh = float(base_info["overtime_threshold_hrs_week"])
    max_7d_hrs = float(rule["max_7day_flight_time_hours"])

    # Precompute daily compatibility matrix
    compat = np.zeros((n_p, n_p), dtype=bool)
    for i in range(n_p):
        req = rule["min_daily_rest_after_night_min"] if p_list[i]["night_touched"] else rule["min_daily_rest_min"]
        e1 = int(p_list[i]["duty_end_min"])
        for j in range(n_p):
            s2 = int(p_list[j]["fdp_start_min"]) + 1440
            compat[i, j] = (s2 - e1) >= req

    seen = set()
    bidlines: List[dict] = []

    def add_pattern(pat: Tuple[int, ...]) -> bool:
        if pat in seen or all(v == -1 for v in pat):
            return False
        ok, n_nights, enh = is_valid_weekly_rest(pat, p_list, rule, regime_name)
        if not ok:
            return False
        seen.add(pat)
        blk_hrs = sum(float(p_list[v]["block_hours"]) for v in pat if v >= 0)
        ot_hrs = max(0.0, blk_hrs - ot_thresh)
        off_days = sum(1 for v in pat if v == -1)
        cost = weekly_retainer + blk_hrs * blk_rate + ot_hrs * ot_premium
        cov = tuple((v, d) for d, v in enumerate(pat) if v >= 0)
        bidlines.append({
            "pattern": pat,
            "coverage": cov,
            "weekly_block_hours": round(blk_hrs, 2),
            "overtime_hours": round(ot_hrs, 2),
            "off_days": off_days,
            "night_duties": n_nights,
            "enhanced_rest": enh,
            "cost_inr": round(cost, 2),
        })
        return True

    # 1. Seed single-duty patterns (guarantees 100% Set-Covering feasibility for every (p, d))
    for p_idx in range(n_p):
        for d in range(N_DAYS):
            pat = [-1] * N_DAYS
            pat[d] = p_idx
            add_pattern(tuple(pat))

    # 2. Structured high-utilization consecutive-block templates
    #    - Legacy regular: 1-day rest (work 5-6 days/wk -> huge productivity!)
    #    - Revised regular: 2-day rest block (work 4-5 days/wk)
    #    - Revised enhanced (>3 nights): 3-day rest block (work 4 days/wk)
    attempts = 0
    max_attempts = target_pool_size * 18
    off_choices = [1, 2, 2, 3] if regime_name == "legacy" else [2, 2, 2, 3]
    off_probs = [0.45, 0.35, 0.15, 0.05] if regime_name == "legacy" else [0.45, 0.25, 0.10, 0.20]

    while len(bidlines) < target_pool_size and attempts < max_attempts:
        attempts += 1
        # Choose a contiguous rest block of length 1, 2, or 3 starting at random day
        rest_len = int(rng.choice(off_choices, p=off_probs))
        rest_start = int(rng.integers(0, N_DAYS))
        pat = [-1] * N_DAYS
        work_seq = [(rest_start + rest_len + k) % N_DAYS for k in range(N_DAYS - rest_len)]

        # Optional 1 extra scattered off-day (creates staggered 4-day high-density schedules!)
        if len(work_seq) >= 5 and rng.random() < 0.22:
            drop_pos = int(rng.integers(1, len(work_seq) - 1))
            work_seq.pop(drop_pos)

        blk_so_far = 0.0
        prev_day = None
        prev_p = None
        # Half the time bias toward same/homogenous pairings (realistic airline lines!), half diverse mixed
        prefer_same = rng.random() < 0.35
        anchor_p = int(rng.integers(0, n_p))
        for d in work_seq:
            cands = []
            for p_idx in range(n_p):
                bh = float(p_list[p_idx]["block_hours"])
                if blk_so_far + bh > max_7d_hrs + 1e-6:
                    continue
                if prev_day is not None and ((d - prev_day) % N_DAYS == 1) and not compat[prev_p, p_idx]:
                    continue
                cands.append(p_idx)
            if not cands:
                break
            if prefer_same and anchor_p in cands and rng.random() < 0.72:
                chosen = anchor_p
            else:
                chosen = int(rng.choice(cands))
            pat[d] = chosen
            blk_so_far += float(p_list[chosen]["block_hours"])
            prev_day = d
            prev_p = chosen

        add_pattern(tuple(pat))

    return bidlines


def solve_base_roster(
    base: str,
    base_info: dict,
    pairings_df: pd.DataFrame,
    rule: dict,
    regime_name: str,
    seed: int = ROSTER_SEED,
) -> Tuple[dict, pd.DataFrame]:
    """
    Solve the 7-day cyclic FDTL-compliant rostering Set-Partitioning/Covering MILP
    over exact legal weekly bidlines for one crew base.
    """
    t0 = time.perf_counter()
    p_list = pairings_df.to_dict("records")
    n_p = len(p_list)
    if n_p == 0:
        return {
            "base": base, "status": "Optimal", "daily_pairings": 0,
            "crew_sets_active": 0, "pilot_equivalents": 0, "weekly_cost_inr": 0.0,
            "total_overtime_hours": 0.0, "enhanced_rest_crew_sets": 0,
            "uncovered_pairing_days": 0.0, "bidlines_pool": 0, "solve_time_sec": 0.0,
        }, pd.DataFrame()

    rng = np.random.default_rng(seed + sum(ord(c) for c in base) + (0 if regime_name == "legacy" else 1000))
    pool_target = 2600 if n_p >= 6 else 1600
    bidlines = generate_legal_bidlines(p_list, rule, regime_name, base_info, rng, target_pool_size=pool_target)

    # Exact Set-Partitioning MILP: every (pairing, day) covered by EXACTLY 1 legal crew roster
    prob = pulp.LpProblem(f"Roster_{regime_name}_{base}", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y_{i}", cat=pulp.LpBinary) for i in range(len(bidlines))]
    prob += pulp.lpSum(bidlines[i]["cost_inr"] * y[i] for i in range(len(bidlines)))

    slot_to_cols: Dict[Tuple[int, int], List[int]] = {(p, d): [] for p in range(n_p) for d in range(N_DAYS)}
    for i, b in enumerate(bidlines):
        for slot in b["coverage"]:
            slot_to_cols[slot].append(i)

    for (p, d), cols in slot_to_cols.items():
        prob += pulp.lpSum(y[i] for i in cols) == 1, f"cov_{p}_{d}"

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".log", delete=False) as tf:
        log_path = Path(tf.name)
    try:
        solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=25, logPath=str(log_path))
        prob.solve(solver)
        cbc_log = log_path.read_text(encoding="utf-8", errors="replace")
    finally:
        log_path.unlink(missing_ok=True)

    raw_status = pulp.LpStatus[prob.status]
    time_limit_hit = "Stopped on time limit" in cbc_log
    m_obj = re.search(r"Objective value:\s*([0-9eE.+\-]+)", cbc_log)
    m_lb = re.search(r"Lower bound:\s*([0-9eE.+\-]+)", cbc_log)
    m_gap = re.search(r"Gap:\s*([0-9eE.+\-]+)", cbc_log)
    proven_opt = (
        ("Optimal solution found" in cbc_log)
        or ("Optimal - objective value" in cbc_log)
    ) and not time_limit_hit

    lower_bound = float(m_lb.group(1)) if m_lb else None
    incumbent = float(m_obj.group(1)) if m_obj else None
    if proven_opt:
        status = "Optimal"
        gap_pct = 0.0
    elif time_limit_hit:
        status = "Time-limited"
        if incumbent and lower_bound is not None and abs(incumbent) > 1e-9:
            gap_pct = round(abs(incumbent - lower_bound) / abs(incumbent) * 100.0, 2)
        elif m_gap:
            gap_pct = round(float(m_gap.group(1)) * 100.0, 2)
        else:
            gap_pct = None
    else:
        status = raw_status
        gap_pct = 0.0 if raw_status == "Optimal" else None

    chosen_idx = [i for i in range(len(bidlines)) if (pulp.value(y[i]) or 0.0) > 0.5]
    chosen = [bidlines[i] for i in chosen_idx]
    tot_cost = sum(b["cost_inr"] for b in chosen)
    max_7d_hrs = float(rule["max_7day_flight_time_hours"])

    # Double-check exact coverage & FDTL legality
    cov_check = {(p, d): 0 for p in range(n_p) for d in range(N_DAYS)}
    roster_rows = []
    tot_ot = 0.0
    tot_enh = 0
    for rank, b in enumerate(chosen, start=1):
        for slot in b["coverage"]:
            cov_check[slot] += 1
        row = {"regime": regime_name, "base": base, "crew_set_id": f"{base}_CS{rank:02d}"}
        for d in range(N_DAYS):
            val = b["pattern"][d]
            row[DAYS[d]] = p_list[val]["pairing_id"] if val >= 0 else "OFF"
        row["weekly_block_hours"] = b["weekly_block_hours"]
        row["overtime_hours"] = b["overtime_hours"]
        row["utilization_vs_35h_pct"] = round(b["weekly_block_hours"] / max_7d_hrs * 100.0, 1)
        row["night_duties"] = b["night_duties"]
        row["off_days"] = b["off_days"]
        row["enhanced_rest_triggered"] = b["enhanced_rest"]
        tot_ot += b["overtime_hours"]
        tot_enh += b["enhanced_rest"]
        roster_rows.append(row)

    uncovered = sum(1 for v in cov_check.values() if v != 1)
    res = {
        "base": base,
        "status": status,
        "proven_optimal": bool(proven_opt),
        "time_limit_hit": bool(time_limit_hit),
        "mip_gap_pct": gap_pct,
        "lower_bound_inr": round(lower_bound, 2) if lower_bound is not None else None,
        "daily_pairings": n_p,
        "crew_sets_active": len(chosen),
        "pilot_equivalents": len(chosen) * 2,
        "weekly_cost_inr": round(tot_cost, 2),
        "total_overtime_hours": round(tot_ot, 2),
        "enhanced_rest_crew_sets": tot_enh,
        "uncovered_pairing_days": float(uncovered),
        "bidlines_pool": len(bidlines),
        "solve_time_sec": round(time.perf_counter() - t0, 2),
    }
    return res, pd.DataFrame(roster_rows)


def run_monte_carlo_reserve_optimization(
    pairings_rev_df: pd.DataFrame,
    flights_df: pd.DataFrame,
    bases_df: pd.DataFrame,
    active_roster_sets: int,
    rev_rule: dict,
) -> Tuple[pd.DataFrame, dict]:
    """
    500-trial Monte Carlo simulation over a 7-day rolling week (seed=42, common random numbers)
    evaluating Reserve Buffer Ratios from 5% to 25% of active rostered crew sets.

    Balances (Newsboy-style trade-off):
      - Fixed weekly payroll for dedicated reserve crew sets (weekly base retainer + standby stipend)
      - Expected cascading cancellation + passenger refund + re-accommodation cost
      - Expected DGCA regulatory non-compliance penalty risk (calibrated to ₹30L/day public anchor)
    """
    rng = np.random.default_rng(MC_SEED)
    bases_map = {r["base"]: r for r in bases_df.to_dict("records")}

    avg_leg_cancel_cost = float(flights_df["cancel_refund_risk_inr"].mean())
    avg_legs_per_pairing = float(pairings_rev_df["num_legs"].mean())
    # Breached pairing without reserve cascades ~1.85 remaining legs on average
    est_cancel_cost_per_unabsorbed_pairing = avg_leg_cancel_cost * min(avg_legs_per_pairing, 1.85)

    # Calibrated regulatory exposure when chronic unabsorbed breaches occur (anchored to public ₹30L/day fine)
    subnetwork_daily_reg_fine_inr = 3000000.0 * 0.15   # ₹4.5L/day chronic breach exposure at sub-network scale
    per_unabsorbed_breach_reg_risk_inr = 150000.0      # incremental SLA / enforcement risk per unabsorbed breach

    pairings = pairings_rev_df.to_dict("records")
    n_p = len(pairings)

    fdp_slacks = np.zeros(n_p)
    fog_risks = np.zeros(n_p)
    p_bases = []
    for idx, p in enumerate(pairings):
        p_bases.append(p["base"])
        fdp_min = p["fdp_hours"] * 60.0
        if p["night_touched"] == 1:
            max_fdp = rev_rule["max_daily_fdp_night_min"]
        elif p["num_legs"] <= 2:
            max_fdp = rev_rule["max_daily_fdp_day_min"]
        else:
            max_fdp = rev_rule["max_daily_fdp_3_4_landings_min"]
        fdp_slacks[idx] = max(45.0, max_fdp - fdp_min)
        fog_risks[idx] = float(bases_map[p["base"]]["winter_fog_risk_index"])

    # Fully-loaded weekly cost of holding a dedicated reserve crew set on annual payroll
    # (base retainer x 1.35 benefits/recurrent-sim/training load + 5-day standby allowance)
    avg_weekly_retainer = float(bases_df["weekly_base_retainer_inr"].mean()) * 1.35
    avg_daily_standby = float(bases_df["reserve_standby_cost_per_day_inr"].mean())
    avg_callout_fee = float(bases_df["reserve_callout_fee_inr"].mean())
    weekly_fixed_cost_per_reserve_set = avg_weekly_retainer + 5.0 * avg_daily_standby

    # --- Pre-generate Common Random Numbers matrix (500 trials x 7 days x 4 hubs) ---
    # Blended annual-average operating week (winter fog + monsoon convective waves + ATC/sick calls)
    breaches_per_trial_day = np.zeros((MC_TRIALS, N_DAYS), dtype=int)
    breaches_by_hub = np.zeros((MC_TRIALS, N_DAYS, 4), dtype=int)
    hub_idx = {"DEL": 0, "BOM": 1, "BLR": 2, "HYD": 3}

    for t in range(MC_TRIALS):
        for d in range(N_DAYS):
            # Severe weather wave (dense DEL winter fog / monsoon bank) ~8% of days (~29 days/year)
            fog_wave_today = rng.random() < 0.08
            for idx in range(n_p):
                if fog_wave_today and fog_risks[idx] > 0.7:
                    delay_min = rng.lognormal(mean=4.40, sigma=0.46)  # median ~82 min, heavy tail
                elif rng.random() < 0.035 + 0.03 * fog_risks[idx]:
                    delay_min = rng.lognormal(mean=3.50, sigma=0.55)  # occasional ATC/weather hold
                else:
                    delay_min = max(0.0, rng.normal(loc=8.0, scale=10.0))

                fdp_breach = delay_min > fdp_slacks[idx]
                sick_call = rng.random() < 0.009  # 0.9% daily sick/fatigue call probability
                if fdp_breach or sick_call:
                    breaches_per_trial_day[t, d] += 1
                    breaches_by_hub[t, d, hub_idx[p_bases[idx]]] += 1

    ratios = np.array([0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25])
    # Hub allocation weighted to DEL (winter fog hub) + BOM/BLR/HYD matching daily pairing share
    hub_weights = np.array([0.40, 0.24, 0.24, 0.12])

    curve_rows = []
    for rho in ratios:
        reserve_sets_rostered = rho * active_roster_sets
        # Under Revised 48h weekly rest, each reserve crew set yields ~5 standby duty days / 7
        eff_daily_reserve_total = reserve_sets_rostered * (5.0 / 7.0)
        hub_slots_float = eff_daily_reserve_total * hub_weights

        fixed_cost_wk = reserve_sets_rostered * weekly_fixed_cost_per_reserve_set
        trial_total_costs = np.zeros(MC_TRIALS)
        trial_disrupt_costs = np.zeros(MC_TRIALS)
        trial_reg_penalties = np.zeros(MC_TRIALS)
        trial_unabsorbed = np.zeros(MC_TRIALS)
        trial_callout_costs = np.zeros(MC_TRIALS)

        for t in range(MC_TRIALS):
            unabs_tot = 0
            abs_tot = 0
            reg_pen_tot = 0.0
            for d in range(N_DAYS):
                day_unabs = 0
                for h in range(4):
                    base_cap = int(math.floor(hub_slots_float[h]))
                    frac = hub_slots_float[h] - base_cap
                    cap = base_cap + (1 if ((d + h) % 5) / 5.0 < frac else 0)
                    b = breaches_by_hub[t, d, h]
                    absorbed = min(b, cap)
                    unabs = max(0, b - cap)
                    abs_tot += absorbed
                    day_unabs += unabs
                unabs_tot += day_unabs
                if day_unabs > 0:
                    reg_pen_tot += day_unabs * per_unabsorbed_breach_reg_risk_inr
                    if day_unabs >= 2:
                        reg_pen_tot += subnetwork_daily_reg_fine_inr

            cancel_cost = unabs_tot * est_cancel_cost_per_unabsorbed_pairing
            callout_cost = abs_tot * avg_callout_fee
            disrupt_cost = cancel_cost + reg_pen_tot + callout_cost

            trial_unabsorbed[t] = unabs_tot
            trial_callout_costs[t] = callout_cost
            trial_reg_penalties[t] = reg_pen_tot
            trial_disrupt_costs[t] = disrupt_cost
            trial_total_costs[t] = fixed_cost_wk + disrupt_cost

        mean_total = float(trial_total_costs.mean())
        p95_total = float(np.percentile(trial_total_costs, 95))
        mean_disrupt = float(trial_disrupt_costs.mean())
        mean_reg = float(trial_reg_penalties.mean())
        mean_callout = float(trial_callout_costs.mean())
        mean_unabs = float(trial_unabsorbed.mean())
        mean_breaches = float(breaches_per_trial_day.sum(axis=1).mean())
        service_level_pct = (1.0 - mean_unabs / max(1e-6, mean_breaches)) * 100.0

        curve_rows.append({
            "reserve_buffer_pct": round(float(rho * 100.0), 1),
            "reserve_crew_sets_rostered": round(float(reserve_sets_rostered), 2),
            "reserve_pilots_equivalent": int(round(reserve_sets_rostered * 2)),
            "eff_daily_reserve_slots": round(float(eff_daily_reserve_total), 2),
            "fixed_reserve_wage_wk_inr": round(fixed_cost_wk, 2),
            "expected_callout_cost_wk_inr": round(mean_callout, 2),
            "expected_cancel_refund_wk_inr": round(mean_disrupt - mean_reg - mean_callout, 2),
            "expected_reg_penalty_wk_inr": round(mean_reg, 2),
            "expected_disruption_total_wk_inr": round(mean_disrupt, 2),
            "expected_total_cost_wk_inr": round(mean_total, 2),
            "p95_total_cost_wk_inr": round(p95_total, 2),
            "mean_weekly_breaches": round(mean_breaches, 2),
            "mean_unabsorbed_breaches": round(mean_unabs, 2),
            "disruption_absorption_rate_pct": round(service_level_pct, 2),
        })

    curve_df = pd.DataFrame(curve_rows)
    opt_idx = int(curve_df["expected_total_cost_wk_inr"].idxmin())
    p95_opt_idx = int(curve_df["p95_total_cost_wk_inr"].idxmin())
    opt_row = curve_df.iloc[opt_idx]
    p95_opt_row = curve_df.iloc[p95_opt_idx]
    base_5_row = curve_df.iloc[0]

    mc_summary = {
        "trials": MC_TRIALS,
        "seed": MC_SEED,
        "variance_reduction": "Common Random Numbers (CRN) across all reserve ratios",
        "weekly_fixed_cost_per_reserve_set_inr": round(weekly_fixed_cost_per_reserve_set, 2),
        "est_cancel_cost_per_unabsorbed_pairing_inr": round(est_cancel_cost_per_unabsorbed_pairing, 2),
        "mean_weekly_breaches": float(opt_row["mean_weekly_breaches"]),
        "optimal_reserve_buffer_pct": float(opt_row["reserve_buffer_pct"]),
        "optimal_reserve_crew_sets": float(opt_row["reserve_crew_sets_rostered"]),
        "optimal_reserve_pilots_equiv": int(opt_row["reserve_pilots_equivalent"]),
        "optimal_expected_total_cost_wk_inr": float(opt_row["expected_total_cost_wk_inr"]),
        "optimal_p95_total_cost_wk_inr": float(opt_row["p95_total_cost_wk_inr"]),
        "optimal_absorption_rate_pct": float(opt_row["disruption_absorption_rate_pct"]),
        "p95_risk_averse_buffer_pct": float(p95_opt_row["reserve_buffer_pct"]),
        "p95_risk_averse_total_cost_wk_inr": float(p95_opt_row["expected_total_cost_wk_inr"]),
        "savings_vs_5pct_underbuffered_wk_inr": round(float(base_5_row["expected_total_cost_wk_inr"] - opt_row["expected_total_cost_wk_inr"]), 2),
        "savings_vs_5pct_underbuffered_pct": round(float((1.0 - opt_row["expected_total_cost_wk_inr"] / base_5_row["expected_total_cost_wk_inr"]) * 100.0), 2),
    }
    return curve_df, mc_summary


def plot_stage2(
    roster_leg: pd.DataFrame,
    roster_rev: pd.DataFrame,
    mc_df: pd.DataFrame,
    mc_sum: dict,
    out_path: Path,
) -> None:
    """Create 2-panel 300 DPI chart: Roster utilization heatmap + Reserve Buffer U-curve."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.9), gridspec_kw={"width_ratios": [0.95, 1.22]})
    fig.patch.set_facecolor("white")

    # Panel A: Legacy vs Revised Weekly Crew-Set Utilization & Rest Heatmap (by Base)
    bases = ["DEL", "BOM", "BLR", "HYD"]
    metrics = ["Active Sets\n(Legacy)", "Active Sets\n(Revised)", "Avg Hrs/Wk\n(Legacy)", "Avg Hrs/Wk\n(Revised)", "Off Days/Wk\n(Legacy)", "Off Days/Wk\n(Revised)"]
    mat = np.zeros((len(bases), len(metrics)))
    for bi, b in enumerate(bases):
        rl = roster_leg[roster_leg["base"] == b]
        rr = roster_rev[roster_rev["base"] == b]
        mat[bi, 0] = len(rl)
        mat[bi, 1] = len(rr)
        mat[bi, 2] = rl["weekly_block_hours"].mean() if len(rl) else 0
        mat[bi, 3] = rr["weekly_block_hours"].mean() if len(rr) else 0
        mat[bi, 4] = rl["off_days"].mean() if len(rl) else 0
        mat[bi, 5] = rr["off_days"].mean() if len(rr) else 0

    mat_norm = np.zeros_like(mat)
    for col_pair in [(0, 1), (2, 3), (4, 5)]:
        vals = mat[:, col_pair]
        vmin, vmax = vals.min(), vals.max()
        span = max(1e-6, vmax - vmin)
        mat_norm[:, col_pair] = (vals - vmin) / span

    ax1.imshow(mat_norm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.05)
    for r in range(len(bases)):
        for c in range(len(metrics)):
            val = mat[r, c]
            txt = f"{int(round(val))}" if c < 2 else f"{val:.1f}"
            color = "white" if mat_norm[r, c] > 0.62 else "#0F172A"
            ax1.text(c, r, txt, ha="center", va="center", fontsize=10, fontweight="bold", color=color)

    ax1.axvline(1.5, color="white", lw=3.0)
    ax1.axvline(3.5, color="white", lw=3.0)
    ax1.set_xticks(range(len(metrics)))
    ax1.set_xticklabels(metrics, fontsize=8.3)
    ax1.set_yticks(range(len(bases)))
    ax1.set_yticklabels(bases, fontsize=10, fontweight="bold")
    ax1.set_title("A. 7-Day Roster Metrics Heatmap (Legacy vs. Revised)", fontsize=11.4, fontweight="bold", pad=12, color="#1B263B")

    pct_hc = (len(roster_rev) - len(roster_leg)) / len(roster_leg) * 100.0
    ax1.text(
        0.5, -0.20,
        f"Active Weekly Roster: Legacy = {len(roster_leg)} sets ({len(roster_leg)*2} pilots)  →  "
        f"Revised = {len(roster_rev)} sets ({len(roster_rev)*2} pilots, {pct_hc:+.1f}%)",
        transform=ax1.transAxes, ha="center", fontsize=8.2, color="#334155", fontweight="bold",
    )

    # Panel B: Total Expected Weekly Cost U-Curve vs Reserve Buffer %
    x = mc_df["reserve_buffer_pct"].values
    c_fixed = mc_df["fixed_reserve_wage_wk_inr"].values / 1e5
    c_disrupt = mc_df["expected_disruption_total_wk_inr"].values / 1e5
    c_total = mc_df["expected_total_cost_wk_inr"].values / 1e5
    c_p95 = mc_df["p95_total_cost_wk_inr"].values / 1e5

    ax2.plot(x, c_total, color="#0F172A", lw=2.8, marker="o", ms=5.5, label="Expected Total Weekly Cost (Mean)", zorder=4)
    ax2.plot(x, c_p95, color="#B91C1C", lw=1.8, ls="--", marker="^", ms=4.5, alpha=0.85, label="P95 Tail Total Cost (Severe Fog Week)", zorder=3)
    ax2.fill_between(x, c_total, c_p95, color="#FCA5A5", alpha=0.18, label="Tail-Risk Band (Mean → P95)")
    ax2.plot(x, c_fixed, color="#1F4E79", lw=2.0, ls="-.", marker="s", ms=4.0, label="Fixed Reserve Payroll (Retainer + Standby)")
    ax2.plot(x, c_disrupt, color="#E06D1F", lw=2.0, ls=":", marker="d", ms=4.0, label="Expected Cancellation + Reg. Penalty")

    opt_x = mc_sum["optimal_reserve_buffer_pct"]
    opt_y = mc_sum["optimal_expected_total_cost_wk_inr"] / 1e5
    ax2.axvline(opt_x, color="#2A9D8F", lw=1.8, ls="--", alpha=0.9)
    ax2.scatter([opt_x], [opt_y], s=140, color="#2A9D8F", edgecolor="white", linewidth=1.8, zorder=6)

    # Smart annotation placement inside whitespace below P95 curve / clear of lines
    txt_x = opt_x - 1.5 if opt_x >= 15 else opt_x + 1.5
    txt_y = max(c_total) * 0.88
    ax2.annotate(
        f"Optimal Buffer: {opt_x:.1f}%\nMean: ₹{opt_y:.1f}L/wk\n({mc_sum['optimal_absorption_rate_pct']:.1f}% absorbed)",
        xy=(opt_x, opt_y),
        xytext=(txt_x, txt_y),
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=1.6, connectionstyle="arc3,rad=0.12"),
        fontsize=8.3, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#2A9D8F", alpha=0.96),
    )

    ax2.set_title("B. Reserve-Buffer Cost U-Curve (500-Trial Monte Carlo)", fontsize=11.4, fontweight="bold", pad=12, color="#1B263B")
    ax2.set_xlabel("Reserve Standby Buffer Ratio (% of Active Rostered Crew)", fontsize=10)
    ax2.set_ylabel("Weekly Cost (₹ Lakhs)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{v:.1f}%" for v in x], fontsize=8.3)
    ax2.set_ylim(0, max(c_p95) * 1.12)
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.0, loc="upper right")

    fig.suptitle(
        "Stage 2: 7-Day FDTL-Compliant Rostering & Reserve-Buffer Sizing Optimization",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.text(
        0.5, 0.012,
        "Bidline Set-Partitioning MILP enforces cyclic weekly rest (36h/48h Legacy vs 48h/60h Revised) & max consecutive night duties. "
        "Regulatory risk calibrated to public ₹30L/day DGCA anchor.",
        ha="center", fontsize=8.0, color="#64748B", style="italic",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    flights_df = pd.read_csv(DATA_DIR / "flights_schedule.csv", dtype={"flight_id": str})
    bases_df = pd.read_csv(DATA_DIR / "crew_bases.csv")
    pair_leg = pd.read_csv(RES_DIR / "stage1_selected_pairings_legacy.csv")
    pair_rev = pd.read_csv(RES_DIR / "stage1_selected_pairings_revised.csv")
    with open(DATA_DIR / "fdtl_rules.json", "r", encoding="utf-8") as f:
        rules_all = json.load(f)

    bases_map = {r["base"]: r for r in bases_df.to_dict("records")}

    res_leg_list, df_leg_list = [], []
    res_rev_list, df_rev_list = [], []
    for base in ["DEL", "BOM", "BLR", "HYD"]:
        rl, dfl = solve_base_roster(base, bases_map[base], pair_leg[pair_leg["base"] == base], rules_all["legacy"], "legacy")
        rr, dfr = solve_base_roster(base, bases_map[base], pair_rev[pair_rev["base"] == base], rules_all["revised"], "revised")
        res_leg_list.append(rl)
        df_leg_list.append(dfl)
        res_rev_list.append(rr)
        df_rev_list.append(dfr)

    roster_leg_df = pd.concat(df_leg_list, ignore_index=True)
    roster_rev_df = pd.concat(df_rev_list, ignore_index=True)

    tot_sets_leg = sum(r["crew_sets_active"] for r in res_leg_list)
    tot_sets_rev = sum(r["crew_sets_active"] for r in res_rev_list)
    tot_cost_leg = sum(r["weekly_cost_inr"] for r in res_leg_list)
    tot_cost_rev = sum(r["weekly_cost_inr"] for r in res_rev_list)

    mc_df, mc_sum = run_monte_carlo_reserve_optimization(pair_rev, flights_df, bases_df, tot_sets_rev, rules_all["revised"])

    summary = {
        "legacy": {
            "total_active_crew_sets": tot_sets_leg,
            "total_pilots_equivalent": tot_sets_leg * 2,
            "total_weekly_cost_inr": round(tot_cost_leg, 2),
            "avg_weekly_block_hours": round(float(roster_leg_df["weekly_block_hours"].mean()), 2),
            "avg_off_days_per_week": round(float(roster_leg_df["off_days"].mean()), 2),
            "total_overtime_hours": round(float(roster_leg_df["overtime_hours"].sum()), 2),
            "enhanced_rest_crew_sets": int(roster_leg_df["enhanced_rest_triggered"].sum()),
            "all_optimal": all(r["status"] == "Optimal" for r in res_leg_list),
            "total_uncovered": round(sum(r["uncovered_pairing_days"] for r in res_leg_list), 4),
            "per_base": res_leg_list,
        },
        "revised": {
            "total_active_crew_sets": tot_sets_rev,
            "total_pilots_equivalent": tot_sets_rev * 2,
            "total_weekly_cost_inr": round(tot_cost_rev, 2),
            "avg_weekly_block_hours": round(float(roster_rev_df["weekly_block_hours"].mean()), 2),
            "avg_off_days_per_week": round(float(roster_rev_df["off_days"].mean()), 2),
            "total_overtime_hours": round(float(roster_rev_df["overtime_hours"].sum()), 2),
            "enhanced_rest_crew_sets": int(roster_rev_df["enhanced_rest_triggered"].sum()),
            "all_optimal": all(r["status"] == "Optimal" for r in res_rev_list),
            "total_uncovered": round(sum(r["uncovered_pairing_days"] for r in res_rev_list), 4),
            "per_base": res_rev_list,
        },
        "delta": {
            "extra_crew_sets": tot_sets_rev - tot_sets_leg,
            "extra_pilots_equiv": (tot_sets_rev - tot_sets_leg) * 2,
            "headcount_increase_pct": round((tot_sets_rev - tot_sets_leg) / tot_sets_leg * 100.0, 2),
            "weekly_cost_diff_inr": round(tot_cost_rev - tot_cost_leg, 2),
            "weekly_cost_increase_pct": round((tot_cost_rev - tot_cost_leg) / tot_cost_leg * 100.0, 2),
        },
        "monte_carlo_reserve": mc_sum,
    }

    roster_leg_df.to_csv(RES_DIR / "stage2_pilot_roster_legacy.csv", index=False)
    roster_rev_df.to_csv(RES_DIR / "stage2_pilot_roster_revised.csv", index=False)
    mc_df.to_csv(RES_DIR / "stage2_monte_carlo_curve.csv", index=False)
    with open(RES_DIR / "stage2_rostering_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_stage2(roster_leg_df, roster_rev_df, mc_df, mc_sum, CHART_DIR / "02_reserve_buffer_tradeoff.png")

    print("[03_reserve_rostering_milp] Completed 7-Day Bidline Rostering MILP + 500-Trial Monte Carlo.")
    print(f"  - Legacy FDTL        : {tot_sets_leg} crew sets ({tot_sets_leg*2} pilots) | ₹{tot_cost_leg:,.0f}/wk | avg {summary['legacy']['avg_weekly_block_hours']:.1f}h blk | {summary['legacy']['avg_off_days_per_week']:.2f} off days | all_opt={summary['legacy']['all_optimal']} | uncov={summary['legacy']['total_uncovered']}")
    print(f"  - Revised CAR 7/J/III: {tot_sets_rev} crew sets ({tot_sets_rev*2} pilots) | ₹{tot_cost_rev:,.0f}/wk | avg {summary['revised']['avg_weekly_block_hours']:.1f}h blk | {summary['revised']['avg_off_days_per_week']:.2f} off days | all_opt={summary['revised']['all_optimal']} | uncov={summary['revised']['total_uncovered']}")
    for reg_k, rlist in [("Legacy", res_leg_list), ("Revised", res_rev_list)]:
        for br in rlist:
            g_str = f"{br['mip_gap_pct']:.2f}%" if br.get("mip_gap_pct") is not None else "N/A"
            print(f"      [{reg_k} {br['base']}] status={br['status']} | gap={g_str} | time={br['solve_time_sec']:.2f}s")
    print(f"  - Roster Delta       : +{summary['delta']['extra_crew_sets']} crew sets ({summary['delta']['headcount_increase_pct']:+.1f}%) | +₹{summary['delta']['weekly_cost_diff_inr']:,.0f}/wk ({summary['delta']['weekly_cost_increase_pct']:+.1f}%)")
    print(f"  - Optimal Reserve    : {mc_sum['optimal_reserve_buffer_pct']:.1f}% ({mc_sum['optimal_reserve_pilots_equiv']} pilots) | Mean ₹{mc_sum['optimal_expected_total_cost_wk_inr']:,.0f}/wk | P95 ₹{mc_sum['optimal_p95_total_cost_wk_inr']:,.0f}/wk | {mc_sum['optimal_absorption_rate_pct']:.1f}% absorbed")


if __name__ == "__main__":
    main()
