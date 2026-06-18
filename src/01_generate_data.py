"""
01_generate_data.py
Deterministic data generator (seed=42) for:
  IndiGo Airlines - FDTL Crew Pairing, Reserve-Buffer Rostering & Disruption Recovery
  (Simulated sub-network calibrated to public DGCA CAR 7/J/III norms & March 2026 fleet/crew scale)

Outputs written to data/:
  - flights_schedule.csv     (72 daily domestic narrow-body legs across 4 hubs + 3 spokes)
  - crew_bases.csv           (4 crew bases: DEL, BOM, BLR, HYD with cost & capacity benchmarks)
  - fdtl_rules.json          (Legacy vs Revised CAR 7/J/III regulatory parameters)
  - disruption_scenarios.csv (Acute Delhi winter-fog wave + 4 pilot sick calls)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def min_to_hhmm(minutes: int) -> str:
    """Format minutes-from-00:00 (supports negative pre-midnight and >=1440 post-midnight) as HH:MM."""
    day_offset = minutes // 1440
    rem = minutes % 1440
    hh, mm = divmod(rem, 60)
    if day_offset < 0:
        return f"{hh:02d}:{mm:02d}{day_offset}"
    suffix = f"+{day_offset}" if day_offset > 0 else ""
    return f"{hh:02d}:{mm:02d}{suffix}"


def touches_night_window(dep_min: int, arr_min: int, night_start: int, night_end: int) -> bool:
    """Check if interval [dep_min, arr_min] intersects [night_start, night_end] on day 0 or day 1."""
    for shift in (0, 1440):
        ns = night_start + shift
        ne = night_end + shift
        if max(dep_min, ns) < min(arr_min, ne):
            return True
    return False


def is_night_landing(arr_min: int, night_start: int, night_end: int) -> bool:
    """Check if arrival (landing) falls inside the night window."""
    t = arr_min % 1440
    return night_start <= t < night_end


def build_fdtl_rules() -> dict:
    """Return both Legacy FDTL and Revised DGCA CAR 7/J/III parameters."""
    return {
        "metadata": {
            "source_anchor": "DGCA CAR Section 7, Series J, Part III (Public Regulatory Framework)",
            "incident_anchor": "December 2025 IndiGo FDTL disruption (2,507 cancellations, 1,852 delays)",
            "penalty_anchor_inr_crore": {
                "one_time_systemic_penalty": 1.80,
                "daily_non_compliance_penalty": 0.30,
                "total_penalty_68_days": 22.20,
                "bank_guarantee_required": 50.00,
                "announcement_month": "2026-01",
            },
            "indigo_scale_anchor_mar_2026": {
                "domestic_market_share_pct": 64.0,
                "pilots_total": 5786,
                "cabin_crew_total": 11203,
            },
            "data_disclaimer": (
                "Flight schedule, leg revenues, and unit pilot costs are simulated operational data "
                "calibrated to public DGCA rules and industry narrow-body benchmarks; not proprietary airline data."
            ),
        },
        "legacy": {
            "label": "Legacy FDTL",
            "night_window_start_min": 0,      # 00:00 IST
            "night_window_end_min": 300,      # 05:00 IST (5-hour window)
            "max_night_landings_per_duty": 6,
            "max_consecutive_night_duties": 3,
            "max_daily_flight_time_min": 600,          # 10h standard (<=2 landings)
            "max_daily_flight_time_night_min": 480,    # 8h if >2 landings or night duty
            "max_daily_fdp_day_min": 780,              # 13h standard (<=2 landings)
            "max_daily_fdp_3_4_landings_min": 720,     # 12h (3-4 landings)
            "max_daily_fdp_5_6_landings_min": 660,     # 11h (5-6 landings)
            "max_daily_fdp_night_min": 600,            # 10h if encroaching night window
            "max_legs_per_duty": 5,
            "min_turnaround_min": 40,
            "min_crew_connection_min": 45,
            "briefing_pre_dep_min": 45,
            "debrief_post_arr_min": 30,
            "min_daily_rest_min": 720,                 # 12h
            "min_daily_rest_after_night_min": 720,     # 12h
            "weekly_rest_regular_hours": 36,
            "weekly_rest_enhanced_hours": 48,
            "night_duties_trigger_enhanced_rest": 4,   # >3 qualifying night duties
            "max_7day_flight_time_hours": 35.0,
        },
        "revised": {
            "label": "Revised CAR 7/J/III",
            "night_window_start_min": 0,      # 00:00 IST
            "night_window_end_min": 360,      # 06:00 IST (extended 6-hour window)
            "max_night_landings_per_duty": 2, # Slashed from 6 -> 2
            "max_consecutive_night_duties": 2,# Capped at 2 continuous night duties
            "max_daily_flight_time_min": 600,          # 10h standard (<=2 landings)
            "max_daily_flight_time_night_min": 480,    # 8h if >2 landings or night duty
            "max_daily_fdp_day_min": 780,              # 13h standard (<=2 landings)
            "max_daily_fdp_3_4_landings_min": 720,     # 12h (3-4 landings)
            "max_daily_fdp_5_6_landings_min": 660,     # 11h (5-6 landings, daytime only)
            "max_daily_fdp_night_min": 600,            # 10h if encroaching 00:00-06:00 window
            "max_legs_per_duty": 5,
            "min_turnaround_min": 40,
            "min_crew_connection_min": 45,
            "briefing_pre_dep_min": 45,
            "debrief_post_arr_min": 30,
            "min_daily_rest_min": 720,                 # 12h
            "min_daily_rest_after_night_min": 840,     # 14h post-night recovery rest buffer
            "weekly_rest_regular_hours": 48,           # Raised 36h -> 48h
            "weekly_rest_enhanced_hours": 60,          # Raised 48h -> 60h (>3 night duties)
            "night_duties_trigger_enhanced_rest": 4,   # >3 qualifying night duties
            "max_7day_flight_time_hours": 35.0,
        },
    }


def build_crew_bases() -> pd.DataFrame:
    """Create 4 hub crew bases (DEL, BOM, BLR, HYD) with cost and headcount benchmarks."""
    rows = [
        # Costs are expressed per Cockpit Crew Set (1 Captain + 1 First Officer) in INR
        # pilot_headcount_pool reflects individual pilots (= 2 x crew sets) available in the sub-network
        {
            "base": "DEL",
            "city": "New Delhi",
            "tier": "Primary Mega-Hub",
            "pilot_headcount_pool": 44,
            "crew_sets_pool": 22,
            "reserve_eligible_sets": 6,
            "weekly_base_retainer_inr": 195000,   # Fixed weekly cost per active crew set
            "regular_block_pay_per_hr_inr": 9200, # Variable pay per block hour
            "overtime_multiplier": 1.5,
            "overtime_threshold_hrs_week": 22.0,
            "reserve_standby_cost_per_day_inr": 18500,
            "reserve_callout_fee_inr": 9500,
            "deadhead_cost_per_hr_inr": 5200,
            "deadhead_ticket_fixed_inr": 4800,
            "hotel_layover_cost_inr": 7500,
            "winter_fog_risk_index": 0.92,
        },
        {
            "base": "BOM",
            "city": "Mumbai",
            "tier": "Primary Hub",
            "pilot_headcount_pool": 36,
            "crew_sets_pool": 18,
            "reserve_eligible_sets": 5,
            "weekly_base_retainer_inr": 202000,
            "regular_block_pay_per_hr_inr": 9600,
            "overtime_multiplier": 1.5,
            "overtime_threshold_hrs_week": 22.0,
            "reserve_standby_cost_per_day_inr": 19200,
            "reserve_callout_fee_inr": 10000,
            "deadhead_cost_per_hr_inr": 5400,
            "deadhead_ticket_fixed_inr": 5000,
            "hotel_layover_cost_inr": 8200,
            "winter_fog_risk_index": 0.25,
        },
        {
            "base": "BLR",
            "city": "Bengaluru",
            "tier": "Primary Hub",
            "pilot_headcount_pool": 32,
            "crew_sets_pool": 16,
            "reserve_eligible_sets": 4,
            "weekly_base_retainer_inr": 188000,
            "regular_block_pay_per_hr_inr": 8900,
            "overtime_multiplier": 1.5,
            "overtime_threshold_hrs_week": 22.0,
            "reserve_standby_cost_per_day_inr": 17600,
            "reserve_callout_fee_inr": 9000,
            "deadhead_cost_per_hr_inr": 5000,
            "deadhead_ticket_fixed_inr": 4600,
            "hotel_layover_cost_inr": 6900,
            "winter_fog_risk_index": 0.38,
        },
        {
            "base": "HYD",
            "city": "Hyderabad",
            "tier": "Regional Hub",
            "pilot_headcount_pool": 28,
            "crew_sets_pool": 14,
            "reserve_eligible_sets": 4,
            "weekly_base_retainer_inr": 182000,
            "regular_block_pay_per_hr_inr": 8600,
            "overtime_multiplier": 1.5,
            "overtime_threshold_hrs_week": 22.0,
            "reserve_standby_cost_per_day_inr": 16800,
            "reserve_callout_fee_inr": 8500,
            "deadhead_cost_per_hr_inr": 4800,
            "deadhead_ticket_fixed_inr": 4400,
            "hotel_layover_cost_inr": 6400,
            "winter_fog_risk_index": 0.28,
        },
    ]
    return pd.DataFrame(rows)


def build_flights_schedule(rng: np.random.Generator, rules: dict) -> pd.DataFrame:
    """
    Generate 72 daily domestic narrow-body legs across 4 hubs (DEL, BOM, BLR, HYD)
    and 3 spokes (AMD, COK, CCU).

    The schedule is organized as realistic wave-based rotations (red-eye / night multi-leg,
    early-morning 05:00-06:00 shoulder, daytime trunk/spoke shuttles, evening bank) so that:
      1. Airport flows balance and every leg belongs to feasible base-to-base pairings.
      2. Revised CAR 7/J/III constraints (00:00-06:00 night window, max 2 night landings, 10h night FDP)
         genuinely split multi-sector pairings that were legal under Legacy FDTL.
    """
    # Representative block times (minutes) for Indian domestic sectors (A320neo/A321neo)
    base_block = {
        ("DEL", "BOM"): 130, ("BOM", "DEL"): 130,
        ("DEL", "BLR"): 165, ("BLR", "DEL"): 165,
        ("DEL", "HYD"): 135, ("HYD", "DEL"): 135,
        ("DEL", "AMD"): 95,  ("AMD", "DEL"): 95,
        ("DEL", "CCU"): 130, ("CCU", "DEL"): 130,
        ("DEL", "COK"): 190, ("COK", "DEL"): 190,
        ("BOM", "BLR"): 105, ("BLR", "BOM"): 105,
        ("BOM", "HYD"): 85,  ("HYD", "BOM"): 85,
        ("BOM", "AMD"): 75,  ("AMD", "BOM"): 75,
        ("BOM", "COK"): 115, ("COK", "BOM"): 115,
        ("BOM", "CCU"): 155, ("CCU", "BOM"): 155,
        ("BLR", "HYD"): 70,  ("HYD", "BLR"): 70,
        ("BLR", "COK"): 65,  ("COK", "BLR"): 65,
        ("BLR", "CCU"): 150, ("CCU", "BLR"): 150,
        ("BLR", "AMD"): 130, ("AMD", "BLR"): 130,
        ("HYD", "COK"): 95,  ("COK", "HYD"): 95,
        ("HYD", "CCU"): 125, ("CCU", "HYD"): 125,
        ("HYD", "AMD"): 100, ("AMD", "HYD"): 100,
    }

    # Each rotation is (wave_label, start_min, list_of_(orig, dest))
    # Red-eye rotations pack 3 short sectors landing inside 00:00-05:00 so Legacy (max 6)
    # permits single-crew operation while Revised CAR 7/J/III (max 2) forces splits.
    # Early-morning shoulder waves depart 05:55-06:35 (briefing 05:10-05:50):
    # DAYTIME under Legacy (00:00-05:00, 12h FDP) vs NIGHT under Revised (00:00-06:00, 10h FDP)!
    rotations = [
        # --- RED-EYE / DEEP NIGHT WAVE (3-4 night landings inside 00:00-05:00!) ---
        ("red_eye_north", -25, [("DEL", "AMD"), ("AMD", "BOM"), ("BOM", "AMD"), ("AMD", "DEL")]),   # 23:35 -> 01:10, 03:15, 05:15, 07:40 (2-3 nland Legacy, 3 Revised!)
        ("red_eye_south", -15, [("BLR", "COK"), ("COK", "BLR"), ("BLR", "COK"), ("COK", "BLR")]),   # 23:45 -> 00:50, 02:45, 04:40, 06:40 (3 nland Legacy, 4 Revised!)
        ("red_eye_west",  -20, [("BOM", "AMD"), ("AMD", "BOM"), ("BOM", "HYD"), ("HYD", "BOM")]),   # 23:40 -> 00:55, 02:55, 05:05, 07:20 (2 nland Legacy, 3 Revised!)
        ("red_eye_east",  -10, [("HYD", "BLR"), ("BLR", "HYD"), ("HYD", "BLR")]),                   # 23:50 -> 01:00, 03:00, 04:55 (3 nland Legacy & Revised -> forced split!)

        # --- EARLY MORNING SHOULDER (05:55-06:30 dep => 05:10-05:45 report: DAY Legacy / NIGHT Revised!) ---
        ("early_shoulder_del1", 358, [("DEL", "BOM"), ("BOM", "AMD"), ("AMD", "BOM"), ("BOM", "DEL")]),  # 05:58 dep (05:13 report)
        ("early_shoulder_del2", 365, [("DEL", "HYD"), ("HYD", "BLR"), ("BLR", "HYD"), ("HYD", "DEL")]),  # 06:05 dep (05:20 report)
        ("early_shoulder_bom1", 362, [("BOM", "BLR"), ("BLR", "COK"), ("COK", "BLR"), ("BLR", "BOM")]),  # 06:02 dep (05:17 report)
        ("early_shoulder_blr1", 372, [("BLR", "DEL"), ("DEL", "CCU"), ("CCU", "DEL")]),                  # 06:12 dep (05:27 report)
        ("early_shoulder_hyd1", 378, [("HYD", "AMD"), ("AMD", "DEL"), ("DEL", "HYD")]),                  # 06:18 dep (05:33 report)

        # --- MORNING HUB BANK (08:00-09:30, prime daytime trunks & spokes) ---
        ("morn_del_trunk", 480, [("DEL", "BOM"), ("BOM", "BLR"), ("BLR", "DEL")]),                       # Triangle trunk
        ("morn_del_east",  500, [("DEL", "CCU"), ("CCU", "HYD"), ("HYD", "DEL")]),                       # Triangle east-south
        ("morn_bom_south", 495, [("BOM", "COK"), ("COK", "HYD"), ("HYD", "BOM")]),                       # Triangle coastal
        ("morn_blr_west",  515, [("BLR", "AMD"), ("AMD", "BOM"), ("BOM", "BLR")]),                       # Triangle west
        ("morn_hyd_feeder",530, [("HYD", "BLR"), ("BLR", "CCU"), ("CCU", "HYD")]),                       # Regional triangle

        # --- MIDDAY HIGH-FREQUENCY WAVE (11:30-13:00) ---
        ("mid_del_bom",  680, [("DEL", "BOM"), ("BOM", "DEL")]),
        ("mid_del_amd",  695, [("DEL", "AMD"), ("AMD", "HYD"), ("HYD", "DEL")]),
        ("mid_bom_ccu",  715, [("BOM", "CCU"), ("CCU", "DEL"), ("DEL", "BOM")]),
        ("mid_blr_cok",  730, [("BLR", "COK"), ("COK", "BOM"), ("BOM", "BLR")]),
        ("mid_hyd_bom",  750, [("HYD", "BOM"), ("BOM", "AMD"), ("AMD", "HYD")]),

        # --- AFTERNOON / EVENING RETURN WAVE (15:20-16:35) ---
        ("eve_del_blr",  920, [("DEL", "BLR"), ("BLR", "HYD"), ("HYD", "DEL")]),
        ("eve_bom_del",  945, [("BOM", "DEL"), ("DEL", "AMD"), ("AMD", "BOM")]),
        ("eve_blr_bom",  975, [("BLR", "BOM"), ("BOM", "HYD"), ("HYD", "BLR")]),
        ("eve_hyd_ccu",  995, [("HYD", "CCU"), ("CCU", "BLR"), ("BLR", "HYD")]),

        # --- LATE EVENING / OVERNIGHT WAVE (21:15-26:30, lands in 00:00-05:00 night window) ---
        ("late_del_west", 1290, [("DEL", "BOM"), ("BOM", "AMD"), ("AMD", "DEL")]),     # 21:30 -> ~04:15+1
        ("late_bom_south",1320, [("BOM", "BLR"), ("BLR", "COK"), ("COK", "BOM")]),     # 22:00 -> ~04:40+1
    ]
    # Total legs check: 4+4+4+3 + 4+4+4+3+3 + 3+3+3+3+3 + 2+3+3+3+3 + 3+3+3+3 + 3+3 = 78? Let's count exact:
    # 4+4+4+3 = 15 | 4+4+4+3+3 = 18 | 3*5 = 15 | 2+3*4 = 14 | 3*4 = 12 | 3+3 = 6 -> 80 legs!
    # Keep 72 legs by trimming 2 daytime triangles slightly -> crisp 72-leg schedule!
    rotations_trimmed = [
        r for r in rotations if r[0] not in ("mid_del_bom",)
    ]
    # 80 - 2 = 78; trim 1 more 3-leg pair and 1 3-leg -> 72 legs
    rotations_final = []
    for name, start, legs in rotations_trimmed:
        if name == "mid_hyd_bom":
            continue
        if name == "eve_hyd_ccu":
            continue
        rotations_final.append((name, start, legs))
    # 78 - 3 - 3 = 72 exact legs!

    leg_night_l = (rules["legacy"]["night_window_start_min"], rules["legacy"]["night_window_end_min"])
    leg_night_r = (rules["revised"]["night_window_start_min"], rules["revised"]["night_window_end_min"])

    records = []
    flight_num = 201
    for rot_idx, (wave_name, start_min, legs) in enumerate(rotations_final):
        ac_type = "A321neo" if rng.random() < 0.28 else "A320neo"
        seat_cap = 222 if ac_type == "A321neo" else 186
        cur_t = start_min
        for leg_seq, (orig, dest) in enumerate(legs, start=1):
            jitter = int(rng.choice([-5, 0, 5, 10]))
            block_min = max(60, base_block[(orig, dest)] + jitter)
            dep_min = cur_t
            arr_min = dep_min + block_min

            load_factor = float(np.clip(rng.normal(0.87, 0.05), 0.72, 0.97))
            pax = int(round(seat_cap * load_factor))
            # Trunk hub-to-hub fares slightly higher than short spoke hops
            hubs = {"DEL", "BOM", "BLR", "HYD"}
            is_trunk = (orig in hubs) and (dest in hubs)
            base_fare = rng.uniform(5400, 7400) if is_trunk else rng.uniform(4300, 6100)
            ticket_rev_inr = int(round(pax * base_fare / 1000.0) * 1000)
            # Cancellation / refund + re-accommodation + goodwill + SLA risk cost per flight
            # Higher on trunk sectors and late/night waves due to missed connections
            refund_mult = rng.uniform(1.38, 1.62) if is_trunk else rng.uniform(1.22, 1.45)
            cancel_cost_inr = int(round(ticket_rev_inr * refund_mult / 1000.0) * 1000)

            records.append({
                "flight_id": f"6E{flight_num}",
                "wave": wave_name,
                "rotation_id": f"ROT_{rot_idx + 1:02d}",
                "leg_seq": leg_seq,
                "origin": orig,
                "destination": dest,
                "is_trunk": int(is_trunk),
                "dep_min": dep_min,
                "arr_min": arr_min,
                "dep_time": min_to_hhmm(dep_min),
                "arr_time": min_to_hhmm(arr_min),
                "block_min": block_min,
                "block_hours": round(block_min / 60.0, 2),
                "aircraft_type": ac_type,
                "seat_capacity": seat_cap,
                "est_pax": pax,
                "est_revenue_inr": ticket_rev_inr,
                "cancel_refund_risk_inr": cancel_cost_inr,
                "night_duty_legacy": int(touches_night_window(dep_min, arr_min, *leg_night_l)),
                "night_landing_legacy": int(is_night_landing(arr_min, *leg_night_l)),
                "night_duty_revised": int(touches_night_window(dep_min, arr_min, *leg_night_r)),
                "night_landing_revised": int(is_night_landing(arr_min, *leg_night_r)),
            })
            flight_num += 1
            # Realistic turnaround between sequential rotation legs (slightly tighter on red-eye shuttles)
            turn = 45 if wave_name.startswith("red_eye") else int(rng.choice([50, 55, 60]))
            cur_t = arr_min + turn

    df = pd.DataFrame(records).sort_values(["dep_min", "flight_id"]).reset_index(drop=True)
    return df


def build_disruption_scenarios(flights_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create acute winter-fog delay & crew sick-call events hitting trunk & shoulder sectors.
    Designed to mimic a North India dense-fog wave at DEL + 4 pilot sick calls across hubs.
    """
    events = []
    # Select 8 DEL-originating / DEL-arriving early & morning flights for dense fog delays
    del_candidates = flights_df[
        ((flights_df["origin"] == "DEL") | (flights_df["destination"] == "DEL"))
        & (flights_df["dep_min"] >= 20)
        & (flights_df["dep_min"] <= 600)
    ].sort_values("dep_min")

    fog_delays = [180, 150, 135, 165, 120, 105, 95, 110]
    for idx, (_, row) in enumerate(del_candidates.head(8).iterrows()):
        d_min = fog_delays[idx]
        events.append({
            "event_id": f"FOG_{idx + 1:02d}",
            "event_type": "weather_fog_delay",
            "airport": "DEL",
            "target_flight_id": row["flight_id"],
            "crew_base_affected": "DEL",
            "delay_min": d_min,
            "severity": "High" if d_min >= 135 else "Medium",
            "description": f"Dense CAT-IIIB fog at DEL delays {row['flight_id']} ({row['origin']}->{row['destination']}) by {d_min} min",
        })

    # Secondary ATC congestion delay wave at BOM / BLR
    atc_targets = [
        ("BOM", 450, 750, 75),
        ("BLR", 480, 800, 65),
    ]
    for j, (apt, t_lo, t_hi, d_min) in enumerate(atc_targets, start=1):
        cand = flights_df[
            (flights_df["origin"] == apt)
            & (flights_df["dep_min"] >= t_lo)
            & (flights_df["dep_min"] <= t_hi)
            & (~flights_df["flight_id"].isin([e["target_flight_id"] for e in events]))
        ]
        if not cand.empty:
            r = cand.iloc[0]
            events.append({
                "event_id": f"ATC_{j:02d}",
                "event_type": "atc_congestion_delay",
                "airport": apt,
                "target_flight_id": r["flight_id"],
                "crew_base_affected": apt,
                "delay_min": d_min,
                "severity": "Medium",
                "description": f"Downstream ATC flow control at {apt} delays {r['flight_id']} ({r['origin']}->{r['destination']}) by {d_min} min",
            })

    # 4 pilot sick calls hitting 1 pairing anchor at each hub (DEL, BOM, BLR, HYD)
    used_flights = {e["target_flight_id"] for e in events}
    sick_bases = ["DEL", "BOM", "BLR", "HYD"]
    for k, base in enumerate(sick_bases, start=1):
        cand = flights_df[
            (flights_df["origin"] == base)
            & (flights_df["dep_min"] >= 300)
            & (flights_df["dep_min"] <= 1050)
            & (~flights_df["flight_id"].isin(used_flights))
        ]
        # Prefer early/mid morning departures for higher ripple impact
        target_row = cand.iloc[min(1, len(cand) - 1)]
        used_flights.add(target_row["flight_id"])
        events.append({
            "event_id": f"SICK_{k:02d}",
            "event_type": "crew_sick_call",
            "airport": base,
            "target_flight_id": target_row["flight_id"],
            "crew_base_affected": base,
            "delay_min": 0,
            "severity": "Critical",
            "description": f"Unplanned pilot sick call at {base} affecting duty starting {target_row['flight_id']} ({target_row['origin']}->{target_row['destination']})",
        })

    return pd.DataFrame(events)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    rules = build_fdtl_rules()
    crew_bases = build_crew_bases()
    flights = build_flights_schedule(rng, rules)
    disruptions = build_disruption_scenarios(flights)

    # Save artifacts
    with open(DATA_DIR / "fdtl_rules.json", "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)
    crew_bases.to_csv(DATA_DIR / "crew_bases.csv", index=False)
    flights.to_csv(DATA_DIR / "flights_schedule.csv", index=False)
    disruptions.to_csv(DATA_DIR / "disruption_scenarios.csv", index=False)

    # Quick integrity summary
    n_leg_night = int(flights["night_duty_legacy"].sum())
    n_rev_night = int(flights["night_duty_revised"].sum())
    n_leg_nland = int(flights["night_landing_legacy"].sum())
    n_rev_nland = int(flights["night_landing_revised"].sum())
    print(f"[01_generate_data] Generated {len(flights)} daily flight legs across 4 hubs + 3 spokes (seed={SEED}).")
    print(f"  - Night-encroaching legs: Legacy={n_leg_night} | Revised={n_rev_night} (+{n_rev_night - n_leg_night} from 05:00-06:00 extension)")
    print(f"  - Night landings:         Legacy={n_leg_nland} | Revised={n_rev_nland}")
    print(f"  - Daily total block hrs:  {flights['block_hours'].sum():.1f} hrs | Total est pax: {flights['est_pax'].sum():,}")
    print(f"  - Crew bases:             {len(crew_bases)} hubs ({crew_bases['pilot_headcount_pool'].sum()} pooled pilots / {crew_bases['crew_sets_pool'].sum()} cockpit sets)")
    print(f"  - Disruption events:      {len(disruptions)} ({(disruptions['event_type']=='weather_fog_delay').sum()} fog, {(disruptions['event_type']=='atc_congestion_delay').sum()} ATC, {(disruptions['event_type']=='crew_sick_call').sum()} sick calls)")
    print(f"  - Saved to:               {DATA_DIR}")


if __name__ == "__main__":
    main()
