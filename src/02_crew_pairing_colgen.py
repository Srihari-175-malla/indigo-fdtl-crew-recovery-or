"""
02_crew_pairing_colgen.py
Stage 1: Genuine Column Generation (RMP LP in PuLP + Topological RCSP DAG Pricing in Pure Python)
         followed by Integer Set-Covering MILP over the generated legal pairing pool.

Compares Legacy FDTL vs. Revised DGCA CAR 7/J/III norms on the 72-leg daily sub-network.

Outputs:
  - outputs/results/stage1_colgen_log.csv
  - outputs/results/stage1_selected_pairings_legacy.csv
  - outputs/results/stage1_selected_pairings_revised.csv
  - outputs/results/stage1_pairing_summary.json
  - outputs/charts/01_colgen_convergence_and_fdtl_impact.png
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

# Economic parameters for daily crew pairings (per Cockpit Crew Set = 1 Capt + 1 FO)
FIXED_DUTY_COST_INR = 18000.0        # Amortized daily briefing, admin, and crew-day overhead
MIN_PAY_GUARANTEE_HRS = 4.0          # Minimum guaranteed block hours paid per duty
SIT_TIME_COST_PER_HR_INR = 1100.0    # Unproductive terminal sit-time penalty
NIGHT_DUTY_ALLOWANCE_INR = 5500.0    # Additional night-duty allowance if touching night window
MAX_CONNECTION_MIN = 270             # 4.5h max ground sit inside a single duty
ARTIFICIAL_SLACK_COST_INR = 1500000.0
RC_TOL = -1e-4                       # Negative reduced-cost stopping tolerance (INR)
MAX_CG_ITERS = 60
COLS_PER_ITER = 6                    # Diverse top columns added per iteration

# Approximate positioning / deadhead block time (min) between airports for off-base start/end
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


@dataclass(frozen=True)
class Pairing:
    pairing_id: str
    base: str
    flights: Tuple[int, ...]         # indices into flights_df (sorted chronologically)
    flight_ids: Tuple[str, ...]
    cost_inr: float
    block_min: int
    fdp_min: int
    sit_min: int
    start_dh_min: int
    end_dh_min: int
    deadhead_cost_inr: float
    night_touched: int
    night_landings: int
    fdp_start_min: int
    duty_end_min: int
    origin_first: str
    dest_last: str


def compute_duty_limits(num_legs: int, night_touched: int, rule: dict) -> Tuple[int, int]:
    """Return (max_fdp_min, max_block_min) under the active FDTL rule set."""
    if night_touched:
        return rule["max_daily_fdp_night_min"], rule["max_daily_flight_time_night_min"]
    if num_legs <= 2:
        return rule["max_daily_fdp_day_min"], rule["max_daily_flight_time_min"]
    if num_legs <= 4:
        return rule["max_daily_fdp_3_4_landings_min"], rule["max_daily_flight_time_night_min"]
    return rule["max_daily_fdp_5_6_landings_min"], rule["max_daily_flight_time_night_min"]


def eval_dh_cost(orig: str, dest: str, base_info: dict, include_hotel: bool = False) -> Tuple[int, float]:
    """Return (deadhead_minutes, deadhead_cost_inr) between two airports."""
    if orig == dest:
        return 0, 0.0
    dh_min = get_dh_min(orig, dest)
    cost = base_info["deadhead_ticket_fixed_inr"] + (dh_min / 60.0) * base_info["deadhead_cost_per_hr_inr"]
    if include_hotel:
        cost += base_info["hotel_layover_cost_inr"]
    return dh_min, float(cost)


def make_pairing_from_indices(
    pid: str,
    base: str,
    flight_idxs: Tuple[int, ...],
    flights: List[dict],
    base_info: dict,
    rule: dict,
) -> Pairing:
    """Construct a Pairing object with exact cost and FDTL attributes."""
    ns, ne = rule["night_window_start_min"], rule["night_window_end_min"]
    brief = rule["briefing_pre_dep_min"]
    debrief = rule["debrief_post_arr_min"]

    f_first = flights[flight_idxs[0]]
    f_last = flights[flight_idxs[-1]]
    start_dh_min, start_dh_cost = eval_dh_cost(base, f_first["origin"], base_info, include_hotel=False)
    end_dh_min, end_dh_cost = eval_dh_cost(f_last["destination"], base, base_info, include_hotel=False)

    # Deadhead repositioning into first leg counts toward elapsed FDP start
    dh_buffer_pre = (start_dh_min + 35) if start_dh_min > 0 else 0
    fdp_start = f_first["dep_min"] - brief - dh_buffer_pre
    duty_end = f_last["arr_min"] + debrief + ((end_dh_min + 25) if end_dh_min > 0 else 0)
    fdp_min = f_last["arr_min"] - fdp_start

    block_min = sum(flights[i]["block_min"] for i in flight_idxs)
    sit_min = sum(
        flights[flight_idxs[k + 1]]["dep_min"] - flights[flight_idxs[k]]["arr_min"]
        for k in range(len(flight_idxs) - 1)
    )

    night_touched = int(touches_night(fdp_start, f_last["arr_min"], ns, ne))
    night_landings = sum(int(is_night_landing(flights[i]["arr_min"], ns, ne)) for i in flight_idxs)

    # Add overnight/hotel cost if pairing requires off-base return deadhead after late night or >3 legs
    hotel_cost = 0.0
    if end_dh_min > 0 and (night_touched or f_last["arr_min"] >= 1320):
        hotel_cost = base_info["hotel_layover_cost_inr"]

    block_hrs = block_min / 60.0
    paid_hrs = max(block_hrs, MIN_PAY_GUARANTEE_HRS)
    block_pay = paid_hrs * base_info["regular_block_pay_per_hr_inr"]
    sit_cost = (sit_min / 60.0) * SIT_TIME_COST_PER_HR_INR
    night_pay = NIGHT_DUTY_ALLOWANCE_INR if night_touched else 0.0
    dh_cost = start_dh_cost + end_dh_cost + hotel_cost

    total_cost = round(FIXED_DUTY_COST_INR + block_pay + sit_cost + night_pay + dh_cost, 2)
    return Pairing(
        pairing_id=pid,
        base=base,
        flights=flight_idxs,
        flight_ids=tuple(flights[i]["flight_id"] for i in flight_idxs),
        cost_inr=total_cost,
        block_min=block_min,
        fdp_min=fdp_min,
        sit_min=sit_min,
        start_dh_min=start_dh_min,
        end_dh_min=end_dh_min,
        deadhead_cost_inr=round(dh_cost, 2),
        night_touched=night_touched,
        night_landings=night_landings,
        fdp_start_min=fdp_start,
        duty_end_min=duty_end,
        origin_first=f_first["origin"],
        dest_last=f_last["destination"],
    )


def build_connection_dag(flights: List[dict], rule: dict) -> List[List[int]]:
    """Build adjacency list of legal flight-to-flight connections (strictly acyclic DAG)."""
    n = len(flights)
    min_conn = rule["min_crew_connection_min"]
    adj: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        fi = flights[i]
        for j in range(i + 1, n):
            fj = flights[j]
            if fi["destination"] != fj["origin"]:
                continue
            gap = fj["dep_min"] - fi["arr_min"]
            if min_conn <= gap <= MAX_CONNECTION_MIN:
                adj[i].append(j)
    return adj


def seed_initial_pairings(
    flights: List[dict],
    bases_map: Dict[str, dict],
    rule: dict,
) -> List[Pairing]:
    """
    Seed RMP with simple single-leg pairings (assigned to their cheapest legal hub base).
    These cover every flight legally at Iteration 0 at high cost so Column Generation
    progressively discovers efficient multi-leg base-to-base pairings.
    """
    pool: List[Pairing] = []
    for idx, f in enumerate(flights):
        best_p = None
        for base, binfo in bases_map.items():
            # Prefer a hub directly connected to the flight, else cheapest deadhead
            cand = make_pairing_from_indices(f"SEED_{idx:03d}_{base}", base, (idx,), flights, binfo, rule)
            max_fdp, max_blk = compute_duty_limits(1, cand.night_touched, rule)
            if cand.fdp_min <= max_fdp and cand.block_min <= max_blk and cand.night_landings <= rule["max_night_landings_per_duty"]:
                if best_p is None or cand.cost_inr < best_p.cost_inr:
                    best_p = cand
        if best_p is not None:
            pool.append(best_p)
    return pool


def prune_labels(labels: List[tuple], eps: float = 1e-6) -> List[tuple]:
    """
    Exact Pareto dominance pruning on RCSP labels at the same (base, last_flight).
    Label tuple: (rc_incl_mpg, block_min, fdp_start, night_landings, num_legs, night_touched, seq_tuple)

    Exact dominance condition: L1 dominates L2 iff:
      - rc(L1) <= rc(L2)         (lower reduced cost including convex MPG floor)
      - block_min(L1) <= block_min(L2)  (convex MPG implies marginal future cost is <=)
      - fdp_start(L1) >= fdp_start(L2)  (later report => shorter elapsed FDP)
      - night_landings(L1) <= night_landings(L2)
      - num_legs(L1) <= num_legs(L2)
      - night_touched(L1) <= night_touched(L2)
    """
    if len(labels) <= 1:
        return labels
    labels_sorted = sorted(labels, key=lambda x: (x[0], x[1], -x[2], x[3], x[4], x[5]))
    kept: List[tuple] = []
    for cand in labels_sorted:
        rc2, b2, fs2, nl2, lg2, nt2, _ = cand
        dominated = False
        for k in kept:
            rc1, b1, fs1, nl1, lg1, nt1, _ = k
            if (
                rc1 <= rc2 + eps
                and b1 <= b2
                and fs1 >= fs2
                and nl1 <= nl2
                and lg1 <= lg2
                and nt1 <= nt2
            ):
                dominated = True
                break
        if not dominated:
            kept.append(cand)
    # Soft cap only if an extreme flat-dual degenerate state ever explodes
    return kept[:120]


def pricing_subproblem_rcsp(
    flights: List[dict],
    adj: List[List[int]],
    bases_map: Dict[str, dict],
    rule: dict,
    duals: np.ndarray,
    existing_keys: set,
    max_cols: int = COLS_PER_ITER,
    rc_tol: float = RC_TOL,
) -> Tuple[List[Pairing], float, int]:
    """
    Topological DP / Label-Setting Resource-Constrained Shortest Path pricing subproblem
    over the flight connection DAG for all 4 crew bases.

    Returns (new_pairings, best_reduced_cost, total_labels_processed).
    """
    ns, ne = rule["night_window_start_min"], rule["night_window_end_min"]
    brief = rule["briefing_pre_dep_min"]
    max_legs = rule["max_legs_per_duty"]
    max_nland = rule["max_night_landings_per_duty"]
    n_flights = len(flights)

    candidates: List[Tuple[float, Pairing]] = []
    total_labels = 0

    for base, binfo in bases_map.items():
        rate = binfo["regular_block_pay_per_hr_inr"]
        mpg_cost = MIN_PAY_GUARANTEE_HRS * rate
        # Labels stored per flight node i (sorted topologically by dep_min)
        node_labels: List[List[tuple]] = [[] for _ in range(n_flights)]

        # Initialize pairings starting at each flight i
        for i in range(n_flights):
            fi = flights[i]
            start_dh_min, start_dh_cost = eval_dh_cost(base, fi["origin"], binfo, include_hotel=False)
            dh_buf = (start_dh_min + 35) if start_dh_min > 0 else 0
            fdp_start = fi["dep_min"] - brief - dh_buf
            fdp_min = fi["arr_min"] - fdp_start
            blk = fi["block_min"]
            n_touched = int(touches_night(fdp_start, fi["arr_min"], ns, ne))
            n_land = int(is_night_landing(fi["arr_min"], ns, ne))

            max_fdp, max_blk = compute_duty_limits(1, n_touched, rule)
            if fdp_min > max_fdp or blk > max_blk or n_land > max_nland:
                continue

            extra_blk_cost = max(0.0, (blk / 60.0) - MIN_PAY_GUARANTEE_HRS) * rate
            night_pay = NIGHT_DUTY_ALLOWANCE_INR if n_touched else 0.0
            rc_open = (
                FIXED_DUTY_COST_INR
                + mpg_cost
                + extra_blk_cost
                + start_dh_cost
                + night_pay
                - float(duals[i])
            )
            node_labels[i].append((rc_open, blk, fdp_start, n_land, 1, n_touched, (i,)))

        base_candidates: List[Tuple[float, tuple]] = []

        # Topological sweep
        for i in range(n_flights):
            if not node_labels[i]:
                continue
            pruned = prune_labels(node_labels[i])
            node_labels[i] = pruned
            total_labels += len(pruned)

            fi = flights[i]
            end_dh_min, end_dh_cost = eval_dh_cost(fi["destination"], base, binfo, include_hotel=False)

            for lbl in pruned:
                rc_open, blk, fdp_start, n_land, n_legs, n_touched, seq = lbl

                # 1. Close label into sink (return to base, paying end deadhead if needed)
                if (base, seq) not in existing_keys:
                    hotel = binfo["hotel_layover_cost_inr"] if (end_dh_min > 0 and (n_touched or fi["arr_min"] >= 1320)) else 0.0
                    closed_rc = rc_open + end_dh_cost + hotel
                    if closed_rc < rc_tol:
                        base_candidates.append((closed_rc, seq))

                # 2. Extend along legal DAG arcs (i -> j)
                if n_legs >= max_legs:
                    continue
                for j in adj[i]:
                    fj = flights[j]
                    new_legs = n_legs + 1
                    new_blk = blk + fj["block_min"]
                    new_nland = n_land + int(is_night_landing(fj["arr_min"], ns, ne))
                    if new_nland > max_nland:
                        continue

                    new_ntouched = int(n_touched or touches_night(fdp_start, fj["arr_min"], ns, ne))
                    new_fdp = fj["arr_min"] - fdp_start
                    max_fdp, max_blk = compute_duty_limits(new_legs, new_ntouched, rule)
                    if new_fdp > max_fdp or new_blk > max_blk:
                        continue

                    # Exact marginal block cost above MPG floor
                    old_extra = max(0.0, (blk / 60.0) - MIN_PAY_GUARANTEE_HRS) * rate
                    new_extra = max(0.0, (new_blk / 60.0) - MIN_PAY_GUARANTEE_HRS) * rate
                    sit_min = fj["dep_min"] - fi["arr_min"]
                    sit_cost = (sit_min / 60.0) * SIT_TIME_COST_PER_HR_INR
                    night_delta = NIGHT_DUTY_ALLOWANCE_INR if (new_ntouched == 1 and n_touched == 0) else 0.0

                    new_rc = (
                        rc_open
                        + (new_extra - old_extra)
                        + sit_cost
                        + night_delta
                        - float(duals[j])
                    )
                    node_labels[j].append((new_rc, new_blk, fdp_start, new_nland, new_legs, new_ntouched, seq + (j,)))

        # Keep best diverse negative-RC columns for this base
        base_candidates.sort(key=lambda x: x[0])
        chosen_for_base = 0
        used_flight_sets = set()
        for rc_val, seq in base_candidates:
            if seq in used_flight_sets:
                continue
            used_flight_sets.add(seq)
            p = make_pairing_from_indices(f"CG_{base}_{len(candidates):04d}", base, seq, flights, binfo, rule)
            candidates.append((rc_val, p))
            chosen_for_base += 1
            if chosen_for_base >= max(2, max_cols // 2 + 1):
                break

    if not candidates:
        return [], 0.0, total_labels

    candidates.sort(key=lambda x: x[0])
    best_rc = candidates[0][0]
    # Diversify across top candidates so we cover disjoint improving parts of the DAG each iteration
    selected: List[Pairing] = []
    seen_flight_coverage = set()
    for rc_val, p in candidates:
        if len(selected) >= max_cols:
            break
        key = (p.base, p.flights)
        if key in existing_keys:
            continue
        # Prefer columns covering at least one flight not already in this batch
        if not selected or any(fi not in seen_flight_coverage for fi in p.flights):
            selected.append(p)
            seen_flight_coverage.update(p.flights)
    # Fill remainder if needed
    for rc_val, p in candidates:
        if len(selected) >= max_cols:
            break
        key = (p.base, p.flights)
        if key not in existing_keys and p not in selected:
            selected.append(p)
    return selected, float(best_rc), total_labels


def solve_rmp(
    n_flights: int,
    pool: List[Pairing],
    integer: bool = False,
) -> Tuple[str, float, np.ndarray, np.ndarray, float]:
    """
    Solve Set-Covering RMP (LP relaxation if integer=False, MILP if integer=True).
    Returns (status, objective_inr, x_values, dual_prices_pi, slack_sum).
    """
    prob_name = "CrewPairing_IP" if integer else "CrewPairing_RMP_LP"
    prob = pulp.LpProblem(prob_name, pulp.LpMinimize)

    cat = pulp.LpBinary if integer else pulp.LpContinuous
    x = [pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1 if integer else None, cat=cat) for i in range(len(pool))]
    slack = [pulp.LpVariable(f"s_{f}", lowBound=0, cat=pulp.LpContinuous) for f in range(n_flights)]

    prob += (
        pulp.lpSum(pool[i].cost_inr * x[i] for i in range(len(pool)))
        + pulp.lpSum(ARTIFICIAL_SLACK_COST_INR * slack[f] for f in range(n_flights))
    )

    flight_to_cols: List[List[int]] = [[] for _ in range(n_flights)]
    for i, p in enumerate(pool):
        for f in p.flights:
            flight_to_cols[f].append(i)

    constraints = []
    for f in range(n_flights):
        c = prob.addConstraint(
            pulp.lpSum(x[i] for i in flight_to_cols[f]) + slack[f] >= 1,
            name=f"cov_{f}",
        )
        constraints.append(prob.constraints[f"cov_{f}"])

    solver = pulp.PULP_CBC_CMD(msg=False)
    prob.solve(solver)

    status = pulp.LpStatus[prob.status]
    obj = float(pulp.value(prob.objective))
    x_vals = np.array([float(pulp.value(v) or 0.0) for v in x])
    slack_sum = float(sum(float(pulp.value(v) or 0.0) for v in slack))
    duals = np.zeros(n_flights)
    if not integer:
        for f, c in enumerate(constraints):
            duals[f] = float(c.pi if c.pi is not None else 0.0)
    return status, obj, x_vals, duals, slack_sum


def run_column_generation(
    regime_name: str,
    flights: List[dict],
    bases_map: Dict[str, dict],
    rule: dict,
) -> Tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run full Column Generation + Final Integer Set-Covering MILP for one FDTL regime."""
    t0 = time.perf_counter()
    n_flights = len(flights)
    adj = build_connection_dag(flights, rule)
    pool = seed_initial_pairings(flights, bases_map, rule)
    # Assign unique IDs
    for idx, p in enumerate(pool):
        pool[idx] = Pairing(**{**p.__dict__, "pairing_id": f"P{idx:04d}"})
    existing_keys = {(p.base, p.flights) for p in pool}

    cg_log = []
    converged = False
    final_lp_obj = 0.0
    final_duals = np.zeros(n_flights)

    for it in range(1, MAX_CG_ITERS + 1):
        t_it = time.perf_counter()
        lp_status, lp_obj, _, duals, slack_sum = solve_rmp(n_flights, pool, integer=False)
        final_lp_obj = lp_obj
        final_duals = duals

        new_cols, best_rc, labels_proc = pricing_subproblem_rcsp(
            flights, adj, bases_map, rule, duals, existing_keys, max_cols=COLS_PER_ITER, rc_tol=RC_TOL
        )
        # Re-number newly generated pairings cleanly
        numbered_cols = []
        for p in new_cols:
            pid = f"P{len(pool) + len(numbered_cols):04d}"
            numbered_cols.append(Pairing(**{**p.__dict__, "pairing_id": pid}))
            existing_keys.add((p.base, p.flights))

        elapsed_ms = (time.perf_counter() - t_it) * 1000.0
        cg_log.append({
            "regime": regime_name,
            "iteration": it,
            "rmp_lp_obj_inr": round(lp_obj, 2),
            "best_reduced_cost_inr": round(best_rc, 2),
            "new_cols_added": len(numbered_cols),
            "pool_size": len(pool),
            "labels_processed": labels_proc,
            "dual_mean_inr": round(float(duals.mean()), 2),
            "dual_max_inr": round(float(duals.max()), 2),
            "slack_sum": round(slack_sum, 4),
            "iter_ms": round(elapsed_ms, 1),
        })

        if not numbered_cols or best_rc >= RC_TOL:
            converged = True
            break

        pool.extend(numbered_cols)

    # Solve Final Integer Set-Covering MILP over the generated pool
    ip_status, ip_obj, x_ip, _, ip_slack = solve_rmp(n_flights, pool, integer=True)
    selected_idx = [i for i, v in enumerate(x_ip) if v > 0.5]
    selected_pairings = [pool[i] for i in selected_idx]

    total_time_s = time.perf_counter() - t0
    integrality_gap_pct = ((ip_obj - final_lp_obj) / final_lp_obj * 100.0) if final_lp_obj > 0 else 0.0

    # Flight coverage check (over-coverage = implicit extra crew positioning on an operating flight)
    cov_counts = np.zeros(n_flights, dtype=int)
    for p in selected_pairings:
        for f in p.flights:
            cov_counts[f] += 1
    uncovered_legs = int((cov_counts == 0).sum())
    overcovered_legs = int((cov_counts > 1).sum())

    # Utilization & deadhead KPIs
    total_block_hrs = sum(p.block_min for p in selected_pairings) / 60.0
    total_fdp_hrs = sum(p.fdp_min for p in selected_pairings) / 60.0
    avg_block_per_pairing = total_block_hrs / len(selected_pairings)
    avg_fdp_per_pairing = total_fdp_hrs / len(selected_pairings)
    avg_utilization_pct = (total_block_hrs / total_fdp_hrs * 100.0) if total_fdp_hrs > 0 else 0.0
    total_dh_cost = sum(p.deadhead_cost_inr for p in selected_pairings)
    n_dh_pairings = sum(1 for p in selected_pairings if (p.start_dh_min > 0 or p.end_dh_min > 0))
    n_night_pairings = sum(1 for p in selected_pairings if p.night_touched == 1)

    base_counts = pd.Series([p.base for p in selected_pairings]).value_counts().to_dict()

    selected_rows = []
    for p in selected_pairings:
        selected_rows.append({
            "pairing_id": p.pairing_id,
            "regime": regime_name,
            "base": p.base,
            "num_legs": len(p.flights),
            "flight_ids": "-".join(p.flight_ids),
            "origin_first": p.origin_first,
            "dest_last": p.dest_last,
            "cost_inr": p.cost_inr,
            "block_hours": round(p.block_min / 60.0, 2),
            "fdp_hours": round(p.fdp_min / 60.0, 2),
            "sit_hours": round(p.sit_min / 60.0, 2),
            "utilization_pct": round(p.block_min / max(1, p.fdp_min) * 100.0, 1),
            "start_dh_min": p.start_dh_min,
            "end_dh_min": p.end_dh_min,
            "deadhead_cost_inr": p.deadhead_cost_inr,
            "night_touched": p.night_touched,
            "night_landings": p.night_landings,
            "fdp_start_min": p.fdp_start_min,
            "duty_end_min": p.duty_end_min,
        })

    summary = {
        "regime": regime_name,
        "label": rule["label"],
        "converged": converged,
        "cg_iterations": len(cg_log),
        "total_pairings_generated": len(pool),
        "columns_selected_ip": len(selected_pairings),
        "pilot_equivalents_daily": len(selected_pairings) * 2,
        "initial_lp_obj_inr": round(cg_log[0]["rmp_lp_obj_inr"], 2),
        "final_lp_obj_inr": round(final_lp_obj, 2),
        "lp_cost_reduction_pct": round((1.0 - final_lp_obj / cg_log[0]["rmp_lp_obj_inr"]) * 100.0, 2),
        "final_ip_obj_inr": round(ip_obj, 2),
        "ip_status": ip_status,
        "integrality_gap_pct": round(integrality_gap_pct, 3),
        "uncovered_legs": uncovered_legs,
        "overcovered_legs_implicit_dh": overcovered_legs,
        "slack_sum": round(ip_slack, 4),
        "total_block_hours": round(total_block_hrs, 2),
        "total_fdp_hours": round(total_fdp_hrs, 2),
        "avg_block_hours_per_pairing": round(avg_block_per_pairing, 2),
        "avg_fdp_hours_per_pairing": round(avg_fdp_per_pairing, 2),
        "avg_crew_utilization_pct": round(avg_utilization_pct, 2),
        "deadhead_pairings_count": n_dh_pairings,
        "total_deadhead_cost_inr": round(total_dh_cost, 2),
        "night_duty_pairings_count": n_night_pairings,
        "base_allocation_crew_sets": {b: int(base_counts.get(b, 0)) for b in ["DEL", "BOM", "BLR", "HYD"]},
        "dual_summary_inr": {
            "min": round(float(final_duals.min()), 2),
            "mean": round(float(final_duals.mean()), 2),
            "max": round(float(final_duals.max()), 2),
        },
        "solve_time_sec": round(total_time_s, 2),
    }
    return summary, pd.DataFrame(cg_log), pd.DataFrame(selected_rows)


def plot_stage1(log_df: pd.DataFrame, sum_leg: dict, sum_rev: dict, out_path: Path) -> None:
    """Create publication-grade 2-section 300 DPI chart: CG convergence + 2x2 Legacy vs Revised impact."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(14.0, 5.8))
    fig.patch.set_facecolor("white")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.05], wspace=0.22)
    ax1 = fig.add_subplot(outer[0, 0])
    right = outer[0, 1].subgridspec(2, 2, hspace=0.48, wspace=0.32)

    c_leg = "#1F4E79"
    c_rev = "#E06D1F"

    # Panel A: Column Generation RMP Objective Convergence
    for reg, col, label, off_start, off_end in [
        ("legacy", c_leg, "Legacy FDTL (RMP LP)", (10, -14), (-42, 8)),
        ("revised", c_rev, "Revised CAR 7/J/III (RMP LP)", (10, 6), (-42, 9)),
    ]:
        sub = log_df[log_df["regime"] == reg]
        ax1.plot(sub["iteration"], sub["rmp_lp_obj_inr"] / 1e5, color=col, lw=2.5, marker="o", ms=4.5, label=label)
        ax1.annotate(
            f"₹{sub['rmp_lp_obj_inr'].iloc[0]/1e5:.1f}L",
            (sub["iteration"].iloc[0], sub["rmp_lp_obj_inr"].iloc[0] / 1e5),
            xytext=off_start, textcoords="offset points", fontsize=8.5, color=col, fontweight="bold",
        )
        ax1.annotate(
            f"₹{sub['rmp_lp_obj_inr'].iloc[-1]/1e5:.1f}L",
            (sub["iteration"].iloc[-1], sub["rmp_lp_obj_inr"].iloc[-1] / 1e5),
            xytext=off_end, textcoords="offset points", fontsize=8.5, color=col, fontweight="bold",
        )

    ax1.axhline(sum_leg["final_ip_obj_inr"] / 1e5, color=c_leg, ls="--", lw=1.1, alpha=0.6, label=f"Legacy IP Opt (Gap {sum_leg['integrality_gap_pct']:.2f}%)")
    ax1.axhline(sum_rev["final_ip_obj_inr"] / 1e5, color=c_rev, ls="--", lw=1.1, alpha=0.6, label=f"Revised IP Opt (Gap {sum_rev['integrality_gap_pct']:.2f}%)")

    ax1.set_ylim(12.5, 56.0)
    ax1.set_xlim(0, max(log_df["iteration"].max() + 1.5, 28))
    ax1.set_title("A. Column Generation Convergence (RMP LP Objective)", fontsize=11.3, fontweight="bold", pad=10, color="#1B263B")
    ax1.set_xlabel("Column Generation Iteration", fontsize=10)
    ax1.set_ylabel("Daily Pairing Cost (₹ Lakhs)", fontsize=10)
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.2, loc="upper right")

    # Panel B: 2x2 exact-scale mini comparisons (zero axis distortion!)
    cards = [
        ("Daily Pairing Cost (₹L)", sum_leg["final_ip_obj_inr"] / 1e5, sum_rev["final_ip_obj_inr"] / 1e5, "₹{:.2f}L"),
        ("Daily Crew Sets (Capt+FO)", float(sum_leg["columns_selected_ip"]), float(sum_rev["columns_selected_ip"]), "{:.0f}"),
        ("Deadhead & Hotel Cost (₹L)", sum_leg["total_deadhead_cost_inr"] / 1e5, sum_rev["total_deadhead_cost_inr"] / 1e5, "₹{:.2f}L"),
        ("Night-Duty Pairings", float(sum_leg["night_duty_pairings_count"]), float(sum_rev["night_duty_pairings_count"]), "{:.0f}"),
    ]

    for idx, (title, v_leg, v_rev, fmt) in enumerate(cards):
        ax = fig.add_subplot(right[idx // 2, idx % 2])
        bars = ax.bar(["Legacy", "Revised"], [v_leg, v_rev], color=[c_leg, c_rev], width=0.58, edgecolor="white", lw=0.8)
        pct = (v_rev - v_leg) / v_leg * 100.0 if v_leg > 0 else 0.0
        ymax = max(v_leg, v_rev)
        ax.set_ylim(0, ymax * 1.38)
        ax.text(bars[0].get_x() + bars[0].get_width() / 2, v_leg + ymax * 0.04, fmt.format(v_leg),
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=c_leg)
        ax.text(bars[1].get_x() + bars[1].get_width() / 2, v_rev + ymax * 0.04, f"{fmt.format(v_rev)}\n({pct:+.1f}%)",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=c_rev)
        ax.set_title(title, fontsize=9.6, fontweight="bold", color="#1B263B", pad=6)
        ax.tick_params(axis="x", labelsize=8.6)
        ax.tick_params(axis="y", labelsize=7.8)
        ax.grid(axis="y", alpha=0.22, ls=":")

    fig.suptitle(
        "Stage 1: Crew Pairing Optimization via Column Generation (Legacy vs. Revised DGCA CAR 7/J/III)",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.14)
    fig.text(
        0.5, 0.025,
        "Source: Simulated 72-leg domestic A320neo/A321neo network (seed=42) calibrated to public DGCA CAR 7/J/III rules. Costs per cockpit crew set (Capt + FO).",
        ha="center", fontsize=8.2, color="#64748B", style="italic",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    flights_df = pd.read_csv(DATA_DIR / "flights_schedule.csv", dtype={"flight_id": str})
    bases_df = pd.read_csv(DATA_DIR / "crew_bases.csv")
    with open(DATA_DIR / "fdtl_rules.json", "r", encoding="utf-8") as f:
        rules_all = json.load(f)

    flights = flights_df.sort_values(["dep_min", "flight_id"]).to_dict("records")
    bases_map = {r["base"]: r for r in bases_df.to_dict("records")}

    sum_leg, log_leg, pair_leg = run_column_generation("legacy", flights, bases_map, rules_all["legacy"])
    sum_rev, log_rev, pair_rev = run_column_generation("revised", flights, bases_map, rules_all["revised"])

    cost_inc_pct = (sum_rev["final_ip_obj_inr"] - sum_leg["final_ip_obj_inr"]) / sum_leg["final_ip_obj_inr"] * 100.0
    crew_inc_pct = (sum_rev["columns_selected_ip"] - sum_leg["columns_selected_ip"]) / sum_leg["columns_selected_ip"] * 100.0

    combined = {
        "legacy": sum_leg,
        "revised": sum_rev,
        "delta": {
            "pairing_cost_diff_inr_daily": round(sum_rev["final_ip_obj_inr"] - sum_leg["final_ip_obj_inr"], 2),
            "pairing_cost_increase_pct": round(cost_inc_pct, 2),
            "crew_sets_diff_daily": sum_rev["columns_selected_ip"] - sum_leg["columns_selected_ip"],
            "incremental_crew_pct": round(crew_inc_pct, 2),
            "deadhead_cost_diff_inr_daily": round(sum_rev["total_deadhead_cost_inr"] - sum_leg["total_deadhead_cost_inr"], 2),
            "utilization_diff_pp": round(sum_rev["avg_crew_utilization_pct"] - sum_leg["avg_crew_utilization_pct"], 2),
        },
    }

    log_all = pd.concat([log_leg, log_rev], ignore_index=True)
    log_all.to_csv(RES_DIR / "stage1_colgen_log.csv", index=False)
    pair_leg.to_csv(RES_DIR / "stage1_selected_pairings_legacy.csv", index=False)
    pair_rev.to_csv(RES_DIR / "stage1_selected_pairings_revised.csv", index=False)
    with open(RES_DIR / "stage1_pairing_summary.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    plot_stage1(log_all, sum_leg, sum_rev, CHART_DIR / "01_colgen_convergence_and_fdtl_impact.png")

    print("[02_crew_pairing_colgen] Completed Column Generation + Set-Covering MILP.")
    for name, s in [("Legacy FDTL", sum_leg), ("Revised CAR 7/J/III", sum_rev)]:
        print(
            f"  - {name:20s}: iters={s['cg_iterations']:2d} | pool={s['total_pairings_generated']:3d} | "
            f"used={s['columns_selected_ip']:2d} crew sets | LP=₹{s['final_lp_obj_inr']:,.0f} | "
            f"IP=₹{s['final_ip_obj_inr']:,.0f} ({s['ip_status']}, gap={s['integrality_gap_pct']:.2f}%) | "
            f"util={s['avg_crew_utilization_pct']:.1f}% | DH=₹{s['total_deadhead_cost_inr']:,.0f} | "
            f"uncov={s['uncovered_legs']} | {s['solve_time_sec']:.2f}s"
        )
    print(f"  - Impact Delta        : +{combined['delta']['crew_sets_diff_daily']} crew sets ({crew_inc_pct:+.1f}%) | +₹{combined['delta']['pairing_cost_diff_inr_daily']:,.0f}/day ({cost_inc_pct:+.1f}%)")


if __name__ == "__main__":
    main()
