"""
04_disruption_recovery_milp.py
Stage 3: Integrated Crew Disruption Recovery MILP (PuLP)
Simulates an acute winter-fog / ATC / sick-call wave hitting the Revised CAR 7/J/III schedule.

Compares:
  - Baseline: Naive FIFO Cancellation (cancel all legs attached to any disrupted pairing)
  - Optimized: Crew Disruption Recovery MILP selecting simultaneously between:
      (a) Hub reserve standby callout
      (b) Legal crew swap across flights
      (c) Deadhead standby crew positioning from another hub
      (d) Bounded departure delay (0/30/60/90/120 min slack)
      (e) Selective flight cancellation

Outputs:
  - outputs/results/stage3_recovery_actions.csv
  - outputs/results/stage3_recovery_summary.json
  - outputs/charts/03_disruption_recovery_comparison.png
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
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

PAX_DELAY_COST_PER_MIN_INR = 12.0   # ₹12/pax-min (₹720/pax-hr: vouchers, misconnects, goodwill)
REACCOM_CANCEL_EQ_MIN = 360.0       # Assumed 6-hour avg passenger disruption per cancelled flight
SWAP_ADMIN_FRICTION_INR = 4500.0    # OCC coordination/briefing cost per cross-pairing crew swap
RESERVE_CALLOUT_DISPATCH_MIN = 60   # Reserve pilot report/callout lead time offset
MAX_CHAIN_LEGS = 3                  # Bounded branching depth per recovery chain (fast + practical)
DELAY_OPTIONS_MIN = (0, 30, 60, 90, 120)

AIRPORT_DH_MIN = {
    ("DEL", "BOM"): 130, ("DEL", "BLR"): 165, ("DEL", "HYD"): 135,
    ("DEL", "AMD"): 95,  ("DEL", "CCU"): 130, ("DEL", "COK"): 190,
    ("BOM", "BLR"): 105, ("BOM", "HYD"): 85,  ("BOM", "AMD"): 75,
    ("BOM", "CCU"): 155, ("BOM", "COK"): 115,
    ("BLR", "HYD"): 70,  ("BLR", "AMD"): 130, ("BLR", "CCU"): 150, ("BLR", "COK"): 65,
    ("HYD", "AMD"): 100, ("HYD", "CCU"): 125, ("HYD", "COK"): 95,
    ("AMD", "CCU"): 155, ("AMD", "COK"): 145, ("CCU", "COK"): 185,
}


def get_dh_min(a: str, b: str) -> int:
    if a == b:
        return 0
    return AIRPORT_DH_MIN.get((a, b)) or AIRPORT_DH_MIN.get((b, a), 130)


def touches_night(dep_min: int, arr_min: int, ns: int, ne: int) -> bool:
    for shift in (0, 1440):
        if max(dep_min, ns + shift) < min(arr_min, ne + shift):
            return True
    return False


def is_night_landing(arr_min: int, ns: int, ne: int) -> bool:
    t = arr_min % 1440
    return ns <= t < ne


def compute_duty_limits(num_legs: int, night_touched: int, rule: dict) -> Tuple[int, int]:
    if night_touched:
        return rule["max_daily_fdp_night_min"], rule["max_daily_flight_time_night_min"]
    if num_legs <= 2:
        return rule["max_daily_fdp_day_min"], rule["max_daily_flight_time_min"]
    if num_legs <= 4:
        return rule["max_daily_fdp_3_4_landings_min"], rule["max_daily_flight_time_night_min"]
    return rule["max_daily_fdp_5_6_landings_min"], rule["max_daily_flight_time_night_min"]


@dataclass
class RecoveryResource:
    res_id: str
    res_type: str             # "original_crew" | "reserve"
    base: str
    available_from_min: int   # Earliest time crew can begin briefing/positioning
    original_pairing_id: str  # "" for reserve
    original_flights: Tuple[str, ...]


@dataclass
class RecoveryChain:
    chain_id: str
    res_id: str
    flights: Tuple[str, ...]
    dep_delays: Tuple[int, ...]     # total delay above ORIGINAL scheduled dep_min
    is_deadhead_start: bool
    dh_cost_inr: float
    callout_cost_inr: float
    swap_cost_inr: float
    delay_cost_inr: float
    block_pay_cost_inr: float
    total_cost_inr: float
    pax_delay_min: float


def identify_disrupted_pairings(
    pairings_df: pd.DataFrame,
    flights_map: Dict[str, dict],
    disruptions_df: pd.DataFrame,
    rev_rule: dict,
) -> Tuple[List[dict], Dict[str, int], set]:
    """
    Propagate fog/ATC delays and pilot sick calls onto Revised FDTL pairings.
    Returns (disrupted_pairings_list, direct_delay_by_flight, sick_pairing_ids).
    """
    ns, ne = rev_rule["night_window_start_min"], rev_rule["night_window_end_min"]
    min_turn = rev_rule["min_turnaround_min"]
    brief = rev_rule["briefing_pre_dep_min"]

    direct_delays: Dict[str, int] = {}
    sick_flights: set = set()
    for _, e in disruptions_df.iterrows():
        fid = e["target_flight_id"]
        if e["event_type"] in ("weather_fog_delay", "atc_congestion_delay"):
            direct_delays[fid] = max(direct_delays.get(fid, 0), int(e["delay_min"]))
        elif e["event_type"] == "crew_sick_call":
            sick_flights.add(fid)

    # Also build flight -> pairing lookup so we can check all 26+ pairings
    disrupted = []
    sick_pairing_ids = set()

    for _, p in pairings_df.iterrows():
        fids = p["flight_ids"].split("-")
        has_sick = any(fid in sick_flights for fid in fids)
        has_direct_delay = any(fid in direct_delays for fid in fids)

        # Propagate delay sequentially through the pairing legs
        prev_arr = None
        max_leg_delay = 0
        new_fdp_start = None
        new_last_arr = None
        new_n_land = 0
        leg_earliest_dep = {}
        for k, fid in enumerate(fids):
            f = flights_map[fid]
            base_dep = int(f["dep_min"]) + direct_delays.get(fid, 0)
            if prev_arr is not None:
                base_dep = max(base_dep, prev_arr + min_turn)
            delay_actual = base_dep - int(f["dep_min"])
            max_leg_delay = max(max_leg_delay, delay_actual)
            new_arr = base_dep + int(f["block_min"])
            leg_earliest_dep[fid] = base_dep
            if k == 0:
                new_fdp_start = base_dep - brief
            new_last_arr = new_arr
            new_n_land += int(is_night_landing(new_arr, ns, ne))
            prev_arr = new_arr

        # Check Revised FDTL legality after propagated delay
        new_nt = int(touches_night(new_fdp_start, new_last_arr, ns, ne))
        new_fdp = new_last_arr - new_fdp_start
        max_fdp, _ = compute_duty_limits(len(fids), new_nt, rev_rule)
        fdp_violated = new_fdp > max_fdp
        night_land_violated = new_n_land > rev_rule["max_night_landings_per_duty"]

        # Check downstream wave contagion: severe fog delay >= 90 min OR FDTL breach OR sick call
        if has_sick:
            reason = "sick_call"
            sick_pairing_ids.add(p["pairing_id"])
            is_dis = True
        elif fdp_violated or night_land_violated:
            reason = "fdtl_timeout"
            is_dis = True
        elif has_direct_delay and max_leg_delay >= 60:
            reason = "fog_delay_cascade"
            is_dis = True
        else:
            reason = "unaffected"
            is_dis = False

        if is_dis:
            disrupted.append({
                "pairing_id": p["pairing_id"],
                "base": p["base"],
                "flight_ids": fids,
                "reason": reason,
                "max_propagated_delay_min": max_leg_delay,
                "post_delay_fdp_min": new_fdp,
                "allowed_fdp_min": max_fdp,
                "fdp_violated": fdp_violated,
                "leg_earliest_dep": leg_earliest_dep,
                "orig_fdp_start": int(p["fdp_start_min"]),
            })

    return disrupted, direct_delays, sick_pairing_ids


def generate_recovery_chains(
    resources: List[RecoveryResource],
    dis_flights: List[dict],
    bases_map: Dict[str, dict],
    rev_rule: dict,
    earliest_dep_map: Dict[str, int],
) -> List[RecoveryChain]:
    """
    Generate feasible FDTL-legal recovery chains (1 to 3 consecutive flights) for each crew resource,
    allowing discrete slack delay tiers, crew swaps, reserve callouts, and inter-hub deadheading.
    """
    ns, ne = rev_rule["night_window_start_min"], rev_rule["night_window_end_min"]
    brief = rev_rule["briefing_pre_dep_min"]
    min_conn = rev_rule["min_crew_connection_min"]
    max_nland = rev_rule["max_night_landings_per_duty"]

    dis_flights_sorted = sorted(dis_flights, key=lambda x: (earliest_dep_map[x["flight_id"]], x["flight_id"]))
    f_map = {f["flight_id"]: f for f in dis_flights_sorted}
    f_ids = [f["flight_id"] for f in dis_flights_sorted]

    chains: List[RecoveryChain] = []
    chain_counter = 0

    for res in resources:
        binfo = bases_map[res.base]
        blk_rate = float(binfo["regular_block_pay_per_hr_inr"])
        callout_fee = float(binfo["reserve_callout_fee_inr"]) if res.res_type == "reserve" else 0.0
        orig_set = set(res.original_flights)

        # Keep chains compact & practical via recursive bounded DFS
        # Track best chain per (flight_tuple) to prevent redundant delay-tier bloat
        best_by_seq: Dict[Tuple[str, ...], RecoveryChain] = {}

        def consider_chain(
            seq: Tuple[str, ...],
            delays: Tuple[int, ...],
            is_dh: bool,
            dh_cost: float,
            blk_min: int,
            pax_dmin: float,
        ) -> None:
            nonlocal chain_counter
            # Determine swap admin friction if original crew operates flights outside its original pairing
            n_swapped_legs = sum(1 for fid in seq if (res.res_type == "original_crew" and fid not in orig_set))
            swap_cost = n_swapped_legs * SWAP_ADMIN_FRICTION_INR
            delay_cost = pax_dmin * PAX_DELAY_COST_PER_MIN_INR

            # Incremental block pay: reserve gets full block pay; original crew already budgeted for original legs
            if res.res_type == "reserve":
                blk_pay = max(2.0, blk_min / 60.0) * blk_rate
            else:
                extra_blk_hrs = sum(f_map[fid]["block_min"] for fid in seq if fid not in orig_set) / 60.0
                blk_pay = extra_blk_hrs * blk_rate * 0.5  # differential swap incentive/duty pay

            tot = callout_fee + dh_cost + swap_cost + delay_cost + blk_pay
            prev = best_by_seq.get(seq)
            if prev is None or tot < prev.total_cost_inr:
                chain_counter += 1
                best_by_seq[seq] = RecoveryChain(
                    chain_id=f"CH_{chain_counter:05d}",
                    res_id=res.res_id,
                    flights=seq,
                    dep_delays=delays,
                    is_deadhead_start=is_dh,
                    dh_cost_inr=round(dh_cost, 2),
                    callout_cost_inr=round(callout_fee, 2),
                    swap_cost_inr=round(swap_cost, 2),
                    delay_cost_inr=round(delay_cost, 2),
                    block_pay_cost_inr=round(blk_pay, 2),
                    total_cost_inr=round(tot, 2),
                    pax_delay_min=round(pax_dmin, 1),
                )

        def dfs(
            seq: List[str],
            delays: List[int],
            cur_apt: str,
            cur_arr: int,
            fdp_start: int,
            blk_min: int,
            n_land: int,
            n_touched: int,
            is_dh: bool,
            dh_cost: float,
            pax_dmin: float,
        ) -> None:
            consider_chain(tuple(seq), tuple(delays), is_dh, dh_cost, blk_min, pax_dmin)
            if len(seq) >= MAX_CHAIN_LEGS:
                return
            for fid in f_ids:
                if fid in seq:
                    continue
                fj = f_map[fid]
                if fj["origin"] != cur_apt:
                    continue
                e_dep = earliest_dep_map[fid]
                # Try earliest legal departure >= cur_arr + min_conn (within bounded 120m slack above e_dep)
                min_dep = max(e_dep, cur_arr + min_conn)
                if min_dep > e_dep + 120:
                    continue
                # Snap slack to discrete grid {0,30,60,90,120} if helpful
                slack_needed = min_dep - e_dep
                chosen_dep = min_dep
                if slack_needed == 0:
                    chosen_dep = e_dep
                # Total delay above ORIGINAL scheduled departure
                tot_delay = chosen_dep - int(fj["dep_min"])
                new_arr = chosen_dep + int(fj["block_min"])
                new_legs = len(seq) + 1
                new_blk = blk_min + int(fj["block_min"])
                new_nland = n_land + int(is_night_landing(new_arr, ns, ne))
                if new_nland > max_nland:
                    continue
                new_nt = int(n_touched or touches_night(fdp_start, new_arr, ns, ne))
                new_fdp = new_arr - fdp_start
                max_fdp, max_blk = compute_duty_limits(new_legs, new_nt, rev_rule)
                if new_fdp > max_fdp or new_blk > max_blk:
                    continue

                new_pdmin = pax_dmin + float(fj["est_pax"]) * float(tot_delay)
                dfs(
                    seq + [fid],
                    delays + [tot_delay],
                    fj["destination"],
                    new_arr,
                    fdp_start,
                    new_blk,
                    new_nland,
                    new_nt,
                    is_dh,
                    dh_cost,
                    new_pdmin,
                )

        # Start chains at every disrupted flight (either local departure or deadhead start from res.base)
        for f0 in dis_flights_sorted:
            fid0 = f0["flight_id"]
            is_dh = (f0["origin"] != res.base)
            # Only reserves deadhead inter-hub to keep swap space realistic & tractable
            if is_dh and res.res_type != "reserve":
                continue

            dh_min = get_dh_min(res.base, f0["origin"]) if is_dh else 0
            dh_cost = (
                (binfo["deadhead_ticket_fixed_inr"] + (dh_min / 60.0) * binfo["deadhead_cost_per_hr_inr"])
                if is_dh else 0.0
            )
            dh_lead = (dh_min + 45) if is_dh else 0
            earliest_crew_ready = res.available_from_min + dh_lead

            e_dep0 = earliest_dep_map[fid0]
            # Check discrete slack options only where needed
            dep0 = max(e_dep0, earliest_crew_ready)
            if dep0 > e_dep0 + 120:
                continue

            # For original crew, only allow direct departure near original window or moderate shift
            if res.res_type == "original_crew" and (fid0 not in orig_set):
                if abs(dep0 - res.available_from_min) > 240:
                    continue

            tot_delay0 = dep0 - int(f0["dep_min"])
            arr0 = dep0 + int(f0["block_min"])
            fdp_start0 = (res.available_from_min - brief) if is_dh else (dep0 - brief)
            fdp0 = arr0 - fdp_start0
            blk0 = int(f0["block_min"])
            nt0 = int(touches_night(fdp_start0, arr0, ns, ne))
            nl0 = int(is_night_landing(arr0, ns, ne))
            max_fdp0, max_blk0 = compute_duty_limits(1, nt0, rev_rule)
            if fdp0 > max_fdp0 or blk0 > max_blk0 or nl0 > max_nland:
                continue

            pdmin0 = float(f0["est_pax"]) * float(tot_delay0)
            dfs(
                [fid0],
                [tot_delay0],
                f0["destination"],
                arr0,
                fdp_start0,
                blk0,
                nl0,
                nt0,
                is_dh,
                float(dh_cost),
                pdmin0,
            )

        chains.extend(best_by_seq.values())

    return chains


def solve_recovery_milp(
    dis_flights: List[dict],
    resources: List[RecoveryResource],
    chains: List[RecoveryChain],
) -> Tuple[str, float, List[RecoveryChain], List[str], float]:
    """Solve Integrated Crew Disruption Recovery Set-Partitioning MILP in PuLP."""
    t0 = time.perf_counter()
    prob = pulp.LpProblem("CrewDisruptionRecovery_MILP", pulp.LpMinimize)

    f_ids = [f["flight_id"] for f in dis_flights]
    cancel_cost_map = {f["flight_id"]: float(f["cancel_refund_risk_inr"]) for f in dis_flights}

    z = [pulp.LpVariable(f"z_{i}", cat=pulp.LpBinary) for i in range(len(chains))]
    cancel = {fid: pulp.LpVariable(f"cancel_{fid}", cat=pulp.LpBinary) for fid in f_ids}

    prob += (
        pulp.lpSum(chains[i].total_cost_inr * z[i] for i in range(len(chains)))
        + pulp.lpSum(cancel_cost_map[fid] * cancel[fid] for fid in f_ids)
    )

    # Flight coverage: every disrupted flight covered by exactly 1 chain OR cancelled
    f_to_chains: Dict[str, List[int]] = {fid: [] for fid in f_ids}
    r_to_chains: Dict[str, List[int]] = {r.res_id: [] for r in resources}
    for i, c in enumerate(chains):
        r_to_chains[c.res_id].append(i)
        for fid in c.flights:
            f_to_chains[fid].append(i)

    for fid in f_ids:
        prob += pulp.lpSum(z[i] for i in f_to_chains[fid]) + cancel[fid] == 1, f"cov_{fid}"

    # Crew resource capacity: each crew executes at most 1 chain
    for r in resources:
        if r_to_chains[r.res_id]:
            prob += pulp.lpSum(z[i] for i in r_to_chains[r.res_id]) <= 1, f"res_{r.res_id}"

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=30)
    prob.solve(solver)

    status = pulp.LpStatus[prob.status]
    obj = float(pulp.value(prob.objective))
    chosen_chains = [chains[i] for i in range(len(chains)) if (pulp.value(z[i]) or 0.0) > 0.5]
    cancelled_flights = [fid for fid in f_ids if (pulp.value(cancel[fid]) or 0.0) > 0.5]
    elapsed_s = time.perf_counter() - t0
    return status, obj, chosen_chains, cancelled_flights, elapsed_s


def plot_stage3(actions_df: pd.DataFrame, summary: dict, out_path: Path) -> None:
    """Create 2-panel 300 DPI chart: Flight Outcome Breakdown + Total Cost Breakdown (INR Lakhs)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.patch.set_facecolor("white")

    # Panel A: Disrupted Flights Outcome Breakdown (Baseline vs MILP Recovery)
    n_tot = summary["disrupted_flights_count"]
    counts = actions_df["recovery_action"].value_counts().to_dict()
    cats_order = [
        ("Delayed & Recovered (Original Crew)", "#1F4E79"),
        ("Reserve Callout", "#2A9D8F"),
        ("Crew Swap", "#3B82F6"),
        ("Deadhead + Operate", "#E9C46A"),
        ("Cancelled", "#DC2626"),
    ]

    x_labels = ["Baseline: Cancel All\nDisrupted Flights", "Optimized\nRecovery MILP"]
    left_bar = [0, 0, 0, 0, n_tot]  # baseline cancels 100% of disrupted flights
    right_bar = [counts.get(k, 0) for k, _ in cats_order]

    bottoms = np.zeros(2)
    for idx, (cat_name, color) in enumerate(cats_order):
        vals = np.array([left_bar[idx], right_bar[idx]])
        bars = ax1.bar(x_labels, vals, bottom=bottoms, width=0.52, color=color, edgecolor="white", lw=0.8, label=cat_name)
        for bi, v in enumerate(vals):
            if v >= 2:
                txt_col = "#0F172A" if color == "#E9C46A" else "white"
                ax1.text(bi, bottoms[bi] + v / 2, f"{int(v)}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_col)
            elif v == 1 and cat_name == "Cancelled":
                ax1.text(bi, bottoms[bi] + v + 0.8, "1 cancelled", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#DC2626")
        bottoms += vals

    ax1.set_ylim(0, n_tot * 1.18)
    ax1.set_ylabel("Number of Disrupted Flight Legs", fontsize=10)
    ax1.set_title(
        f"A. Outcome Across {n_tot} Disrupted Legs ({summary['impact']['flights_saved_pct']:.1f}% Saved)",
        fontsize=11.3, fontweight="bold", pad=10, color="#1B263B",
    )
    ax1.grid(axis="y", alpha=0.22, ls=":")
    ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.0, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.17))

    # Panel B: Total Recovery Cost Breakdown in INR Lakhs
    b_cost = summary["baseline_naive_fifo"]["total_cost_inr"] / 1e5
    m_brk = summary["milp_recovery"]["cost_breakdown_inr"]
    stack_items = [
        ("Cancellation & Refunds", [b_cost, m_brk["cancellation_refund_inr"] / 1e5], "#DC2626"),
        ("Passenger Delay Cost", [0.0, m_brk["pax_delay_cost_inr"] / 1e5], "#E06D1F"),
        ("Reserve Callout + Block", [0.0, (m_brk["reserve_callout_inr"] + m_brk["incremental_block_pay_inr"]) / 1e5], "#2A9D8F"),
        ("Deadhead & Swap Admin", [0.0, (m_brk["deadhead_cost_inr"] + m_brk["swap_admin_inr"]) / 1e5], "#1F4E79"),
    ]

    bottoms_c = np.zeros(2)
    for label, vals, color in stack_items:
        arr = np.array(vals)
        ax2.bar(x_labels, arr, bottom=bottoms_c, width=0.52, color=color, edgecolor="white", lw=0.8, label=label)
        bottoms_c += arr

    for bi, tot in enumerate(bottoms_c):
        ax2.text(bi, tot + max(bottoms_c) * 0.025, f"₹{tot:.1f}L", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")

    # Annotate savings arrow pointing cleanly ABOVE the ₹71.4L text label
    m_tot = bottoms_c[1]
    sav_l = (summary["impact"]["net_cost_avoided_inr"]) / 1e5
    ax2.annotate(
        f"−₹{sav_l:.1f}L saved\n({summary['impact']['net_cost_reduction_pct']:.1f}% cut)",
        xy=(1, m_tot + 46), xytext=(0.50, (b_cost + m_tot) * 0.62),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.8),
        ha="center", fontsize=8.8, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#2A9D8F"),
    )

    ax2.set_ylim(0, max(bottoms_c) * 1.18)
    ax2.set_ylabel("Total Disruption Cost (₹ Lakhs)", fontsize=10)
    ax2.set_title(
        f"B. Cost Breakdown (MILP Solved in {summary['milp_recovery']['solve_time_sec']:.2f}s)",
        fontsize=11.3, fontweight="bold", pad=10, color="#1B263B",
    )
    ax2.grid(axis="y", alpha=0.22, ls=":")
    ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.0, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.17))

    fig.suptitle(
        "Stage 3: Acute Winter-Fog & Sick-Call Disruption Recovery — Cancel-All Baseline vs. MILP",
        fontsize=13.2, fontweight="bold", color="#0F172A", y=0.99,
    )
    plt.tight_layout(rect=[0, 0.10, 1, 0.94])
    fig.text(
        0.5, 0.01,
        f"Scenario: DEL dense fog delays + 4 hub pilot sick calls hitting {summary['disrupted_pairings_count']} pairings ({n_tot} flight legs). Delay cost = ₹12/pax-min; cancel re-accom eq. = 360 min.",
        ha="center", fontsize=8, color="#64748B", style="italic",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    flights_df = pd.read_csv(DATA_DIR / "flights_schedule.csv", dtype={"flight_id": str})
    bases_df = pd.read_csv(DATA_DIR / "crew_bases.csv")
    disruptions_df = pd.read_csv(DATA_DIR / "disruption_scenarios.csv", dtype={"target_flight_id": str})
    pairings_rev_df = pd.read_csv(RES_DIR / "stage1_selected_pairings_revised.csv")
    with open(DATA_DIR / "fdtl_rules.json", "r", encoding="utf-8") as f:
        rev_rule = json.load(f)["revised"]

    flights_map = {r["flight_id"]: r for r in flights_df.to_dict("records")}
    bases_map = {r["base"]: r for r in bases_df.to_dict("records")}

    dis_pairings, direct_delays, sick_pids = identify_disrupted_pairings(
        pairings_rev_df, flights_map, disruptions_df, rev_rule
    )

    # Collect unique disrupted flight legs and their earliest legal departure times
    earliest_dep_map: Dict[str, int] = {}
    flight_orig_pairing: Dict[str, dict] = {}
    for dp in dis_pairings:
        for fid in dp["flight_ids"]:
            flight_orig_pairing[fid] = dp
            earliest_dep_map[fid] = max(
                earliest_dep_map.get(fid, 0),
                dp["leg_earliest_dep"][fid],
            )

    dis_flight_ids = sorted(flight_orig_pairing.keys(), key=lambda x: (earliest_dep_map[x], x))
    dis_flights = [flights_map[fid] for fid in dis_flight_ids]

    # Build Recovery Resource Pool:
    #  1. Healthy original crews from delay-disrupted pairings (freed up to operate/swap/trim!)
    #  2. Hub standby reserve crew sets (sized from Stage 2 optimal ~15% buffer across 4 hubs)
    resources: List[RecoveryResource] = []
    for dp in dis_pairings:
        if dp["pairing_id"] in sick_pids:
            continue
        f_first = flights_map[dp["flight_ids"][0]]
        avail = int(f_first["dep_min"])
        resources.append(RecoveryResource(
            res_id=f"ORIG_{dp['pairing_id']}",
            res_type="original_crew",
            base=dp["base"],
            available_from_min=avail,
            original_pairing_id=dp["pairing_id"],
            original_flights=tuple(dp["flight_ids"]),
        ))

    # Reserve standby pool (available from early morning / wave banks, with staggered callout)
    # Calibrated to ~10 daily standby crew sets across 4 hubs (DEL weighted highest for winter fog)
    reserve_slots = {"DEL": 4, "BOM": 2, "BLR": 2, "HYD": 2}
    for base, count in reserve_slots.items():
        for k in range(1, count + 1):
            # Half on AM standby (ready 03:30), half on midday/late standby (ready 09:30)
            ready_min = 210 if k <= (count + 1) // 2 else 570
            resources.append(RecoveryResource(
                res_id=f"RSV_{base}_{k:02d}",
                res_type="reserve",
                base=base,
                available_from_min=ready_min,
                original_pairing_id="",
                original_flights=(),
            ))

    # Generate legal recovery chains and solve MILP
    chains = generate_recovery_chains(resources, dis_flights, bases_map, rev_rule, earliest_dep_map)
    status, milp_obj, chosen_chains, cancelled_ids, solve_sec = solve_recovery_milp(dis_flights, resources, chains)

    # --- Compute Baseline (Naive FIFO Cancellation) ---
    base_cancel_cost = sum(float(f["cancel_refund_risk_inr"]) for f in dis_flights)
    base_pax_dis_min = sum(float(f["est_pax"]) * REACCOM_CANCEL_EQ_MIN for f in dis_flights)

    # --- Build Auditable Action Log per Disrupted Flight ---
    res_map = {r.res_id: r for r in resources}
    flight_action_rows = []
    tot_callout = tot_dh = tot_swap = tot_delay_cost = tot_blk_pay = tot_cancel_cost = 0.0
    tot_pax_dis_min = 0.0

    assigned_flights = set()
    for ch in chosen_chains:
        r = res_map[ch.res_id]
        tot_callout += ch.callout_cost_inr
        tot_dh += ch.dh_cost_inr
        tot_swap += ch.swap_cost_inr
        tot_delay_cost += ch.delay_cost_inr
        tot_blk_pay += ch.block_pay_cost_inr
        tot_pax_dis_min += ch.pax_delay_min

        for k, fid in enumerate(ch.flights):
            assigned_flights.add(fid)
            f = flights_map[fid]
            d_min = ch.dep_delays[k]
            dp = flight_orig_pairing[fid]

            if ch.is_deadhead_start and k == 0:
                action = "Deadhead + Operate"
            elif ch.is_deadhead_start and r.res_type == "reserve":
                action = "Deadhead + Operate"
            elif r.res_type == "reserve":
                action = "Reserve Callout"
            elif fid in r.original_flights:
                action = "Delayed & Recovered (Original Crew)"
            else:
                action = "Crew Swap"

            flight_action_rows.append({
                "flight_id": fid,
                "origin": f["origin"],
                "destination": f["destination"],
                "orig_pairing": dp["pairing_id"],
                "disruption_reason": dp["reason"],
                "est_pax": int(f["est_pax"]),
                "recovery_action": action,
                "assigned_resource": r.res_id,
                "resource_type": r.res_type,
                "resource_base": r.base,
                "delay_min": int(d_min),
                "pax_disruption_min": int(round(float(f["est_pax"]) * d_min)),
                "cancel_cost_avoided_inr": int(f["cancel_refund_risk_inr"]),
            })

    for fid in cancelled_ids:
        f = flights_map[fid]
        dp = flight_orig_pairing[fid]
        tot_cancel_cost += float(f["cancel_refund_risk_inr"])
        pax_dm = float(f["est_pax"]) * REACCOM_CANCEL_EQ_MIN
        tot_pax_dis_min += pax_dm
        flight_action_rows.append({
            "flight_id": fid,
            "origin": f["origin"],
            "destination": f["destination"],
            "orig_pairing": dp["pairing_id"],
            "disruption_reason": dp["reason"],
            "est_pax": int(f["est_pax"]),
            "recovery_action": "Cancelled",
            "assigned_resource": "NONE",
            "resource_type": "cancelled",
            "resource_base": "-",
            "delay_min": 0,
            "pax_disruption_min": int(round(pax_dm)),
            "cancel_cost_avoided_inr": 0,
        })

    actions_df = pd.DataFrame(flight_action_rows).sort_values(["orig_pairing", "flight_id"]).reset_index(drop=True)
    n_dis_flights = len(dis_flights)
    n_saved = n_dis_flights - len(cancelled_ids)
    cancel_cost_avoided = base_cancel_cost - tot_cancel_cost
    net_cost_avoided = base_cancel_cost - milp_obj
    pax_dmin_cut = base_pax_dis_min - tot_pax_dis_min

    action_counts = actions_df["recovery_action"].value_counts().to_dict()

    summary = {
        "scenario": "DEL Winter Fog Wave + 2 ATC Delays + 4 Hub Pilot Sick Calls",
        "disrupted_pairings_count": len(dis_pairings),
        "sick_call_pairings_count": len(sick_pids),
        "fdtl_timeout_pairings_count": sum(1 for p in dis_pairings if p["fdp_violated"]),
        "disrupted_flights_count": n_dis_flights,
        "recovery_resources_total": len(resources),
        "reserve_standby_available": sum(reserve_slots.values()),
        "recovery_chains_generated": len(chains),
        "baseline_naive_fifo": {
            "flights_cancelled": n_dis_flights,
            "flights_saved": 0,
            "total_cost_inr": round(base_cancel_cost, 2),
            "pax_disruption_minutes": round(base_pax_dis_min, 0),
        },
        "milp_recovery": {
            "status": status,
            "solve_time_sec": round(solve_sec, 3),
            "flights_cancelled": len(cancelled_ids),
            "flights_saved": n_saved,
            "action_breakdown": {k: int(v) for k, v in action_counts.items()},
            "total_cost_inr": round(milp_obj, 2),
            "cost_breakdown_inr": {
                "cancellation_refund_inr": round(tot_cancel_cost, 2),
                "pax_delay_cost_inr": round(tot_delay_cost, 2),
                "reserve_callout_inr": round(tot_callout, 2),
                "incremental_block_pay_inr": round(tot_blk_pay, 2),
                "deadhead_cost_inr": round(tot_dh, 2),
                "swap_admin_inr": round(tot_swap, 2),
            },
            "pax_disruption_minutes": round(tot_pax_dis_min, 0),
        },
        "impact": {
            "flights_saved_pct": round(n_saved / n_dis_flights * 100.0, 2),
            "cancellation_cost_avoided_inr": round(cancel_cost_avoided, 2),
            "net_cost_avoided_inr": round(net_cost_avoided, 2),
            "net_cost_reduction_pct": round(net_cost_avoided / base_cancel_cost * 100.0, 2),
            "pax_disruption_min_cut": round(pax_dmin_cut, 0),
            "pax_disruption_min_cut_pct": round(pax_dmin_cut / base_pax_dis_min * 100.0, 2),
        },
    }

    actions_df.to_csv(RES_DIR / "stage3_recovery_actions.csv", index=False)
    with open(RES_DIR / "stage3_recovery_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_stage3(actions_df, summary, CHART_DIR / "03_disruption_recovery_comparison.png")

    print("[04_disruption_recovery_milp] Completed Integrated Disruption Recovery MILP.")
    print(f"  - Disruption Wave   : {len(dis_pairings)} pairings ({n_dis_flights} flight legs) | {len(chains)} feasible chains | status={status} ({solve_sec:.3f}s)")
    print(f"  - Baseline (Cancel All): {n_dis_flights} cancelled | ₹{base_cancel_cost:,.0f} | {base_pax_dis_min:,.0f} pax-min")
    print(f"  - MILP Recovery     : {len(cancelled_ids)} cancelled, {n_saved} saved ({summary['impact']['flights_saved_pct']:.1f}%) | ₹{milp_obj:,.0f} | {tot_pax_dis_min:,.0f} pax-min")
    print(f"  - Value Created     : Net saved ₹{net_cost_avoided:,.0f} ({summary['impact']['net_cost_reduction_pct']:.1f}%) | Cancel cost avoided ₹{cancel_cost_avoided:,.0f} | Pax-min cut {summary['impact']['pax_disruption_min_cut_pct']:.1f}%")
    print(f"  - Action Breakdown  : {action_counts}")


if __name__ == "__main__":
    main()
