# IndiGo Airlines – FDTL Crew Pairing, Reserve-Buffer Rostering & Disruption Recovery

*Independent Operations Research Case Study | Public Regulatory Benchmarks & Simulated 72-Leg Flight Network (`seed=42`)*

[![Python](https://img.shields.io/badge/Python-3.13-1F4E79?logo=python&logoColor=white)](https://www.python.org/)
[![Solver](https://img.shields.io/badge/Optimization-PuLP%20%2B%20CBC%20%2B%20Pure%20Python%20RCSP-2A9D8F)](https://coin-or.github.io/pulp/)
[![Domain](https://img.shields.io/badge/Domain-Airline%20Operations%20Research-E06D1F)](#)

> **Non-Affiliation & Data Disclaimer:** This is an independent portfolio Operations Research case study and is **not** affiliated with, sponsored by, or endorsed by InterGlobe Aviation Ltd. (IndiGo). The 72-leg domestic flight schedule, unit pilot pay parameters, and disruption scenarios are **simulated operational data (`seed=42`)** calibrated to public **DGCA CAR Section 7, Series J, Part III** FDTL norms and public reporting of the December 2025 operational disruption.

---

## Business Context & Regulatory Anchor
Scaled down from IndiGo's domestic narrow-body hub-and-spoke operations (~64% domestic market share; **5,786 pilots** and **11,203 cabin crew** as of March 2026), this repository models **4 hubs (`DEL`, `BOM`, `BLR`, `HYD`) and 3 spokes (`AMD`, `COK`, `CCU`)** across **72 daily A320neo/A321neo legs** (`125.1` daily block hours, `12,425` est. passengers).

It quantifies the exact operational and financial impact of the **December 2025 FDTL transition** under revised **DGCA CAR 7/J/III** rules (which triggered 2,507 cancellations, 1,852 delays, a record **₹22.20 crore penalty**, and a **₹50 crore bank guarantee** announced January 2026):
- **Night Window:** `00:00–05:00` → **`00:00–06:00` IST**
- **Max Night Landings / Duty:** `6` → **`2`**
- **Max Consecutive Night Duties:** `3` → **`2`**
- **Regular Weekly Rest:** `36h` → **`48h`**
- **Enhanced Weekly Rest (>3 night duties):** `48h` → **`60h`**

---

## Executive KPI Impact Summary

| Stage | Metric | Result |
| :--- | :--- | :--- |
| **Stage 1: Pairing (ColGen)** | Column Generation Iterations (Legacy / Revised) | `27` / `21` (proven LP optimality, `best_rc = 0.0`) |
| **Stage 1: Pairing (ColGen)** | Legal Pairings Generated (Legacy / Revised) | `220` / `190` |
| **Stage 1: Pairing (ColGen)** | Daily Crew Sets Required (Legacy → Revised) | **`22 → 25 (+13.6%)`** |
| **Stage 1: Pairing (ColGen)** | Daily Pairing Cost (Legacy → Revised) | **`₹16.46L → ₹19.27L (+17.0%)`** |
| **Stage 1: Pairing (ColGen)** | LP-to-IP Integrality Gap (Legacy / Revised) | **`0.00%` / `0.00%`** (`Optimal`, `0` uncovered legs) |
| **Stage 1: Pairing (ColGen)** | Avg Crew Utilization (Legacy → Revised) | `67.5% → 63.5%` (`-4.0 pp`) |
| **Stage 1: Pairing (ColGen)** | Deadhead & Hotel Cost / Day (Legacy → Revised) | `₹21,600 → ₹1,57,500` (`+629%`) |
| **Stage 2: 7-Day Rostering** | Active Weekly Roster Sets (Legacy → Revised) | **`31 → 37 (+19.4%)`** (`62 → 74` pilots, `+12`) |
| **Stage 2: 7-Day Rostering** | Solver Status (8 Base × Regime MILPs, 25s limit) | **5/8 proven `Optimal`** (`proven_optimal: true`); 3 **time-limited**: Legacy `BOM` (`0.80%` gap), Legacy `BLR` (`2.76%` gap), Revised `DEL` (`1.30%` gap)* |
| **Stage 2: 7-Day Rostering** | Weekly Roster Cost (Legacy → Revised) | `₹149.24L → ₹156.51L/wk` (`+4.9%`; OT cut **56.3%**, `193.75h → 84.59h`) |
| **Stage 2: 7-Day Rostering** | Avg Weekly Block Hours / Off Days | `28.2h → 23.9h/wk` \| `2.03 → 2.27` off days/wk |
| **Stage 2: Reserve Monte Carlo** | Optimal Reserve Buffer Ratio (500 trials, CRN) | **`17.5%`** (`13` pilots \| `87.4%` absorbed) |
| **Stage 2: Reserve Monte Carlo** | Expected Weekly Cost @ Optimal Buffer | **`₹34.44L/wk`** (P95 `₹82.70L` \| P95-opt: `22.5%`) |
| **Stage 2: Reserve Monte Carlo** | Savings vs. 5% Under-Buffered Roster | **`₹28.00L/wk (44.8% cut)`** |
| **Stage 3: Disruption Recovery** | Disrupted Wave (DEL fog + 2 ATC + 4 sick calls) | `12` pairings / `36` flight legs (`1,046` chains) |
| **Stage 3: Disruption Recovery** | Flights Saved vs. Cancel-All Baseline (cancels all 36 disrupted flights) | **`35 / 36 (97.2%)`** |
| **Stage 3: Disruption Recovery** | Cancellation Cost Avoided | **`₹497.81L`** |
| **Stage 3: Disruption Recovery** | Net Total Disruption Cost Saved | **`₹438.30L (86.0% cut)`** (`₹509.73L → ₹71.43L`) |
| **Stage 3: Disruption Recovery** | Passenger-Disruption Minutes Cut | **`1,754,680 min (77.3% cut)`** |
| **Stage 3: Disruption Recovery** | Recovery MILP Solve Time | **`0.089 sec`** (`Optimal`) |

*\*Note: Time-limited CBC incumbents, gaps, and solve times (25s limit) can vary by machine and CPU load.*

---

## Visual Results

### Stage 1 — Crew Pairing via Column Generation (RMP LP + RCSP DAG Pricing)
![Stage 1 Column Generation Convergence and FDTL Impact](outputs/charts/01_colgen_convergence_and_fdtl_impact.png)

### Stage 2 — 7-Day FDTL-Compliant Rostering & Reserve-Buffer Cost U-Curve
![Stage 2 Roster Heatmap and Reserve Buffer Tradeoff](outputs/charts/02_reserve_buffer_tradeoff.png)

### Stage 3 — Integrated Disruption Recovery MILP vs. Naive FIFO Cancellation
![Stage 3 Disruption Recovery Comparison](outputs/charts/03_disruption_recovery_comparison.png)

---

## Repository Structure

```text
indigo-fdtl-crew-recovery-or/
├── data/
│   ├── flights_schedule.csv          # 72 daily narrow-body legs (seed=42)
│   ├── crew_bases.csv                # 4 hub bases: DEL, BOM, BLR, HYD
│   ├── fdtl_rules.json               # Legacy vs Revised CAR 7/J/III parameters
│   └── disruption_scenarios.csv      # 8 fog + 2 ATC + 4 sick-call events
├── src/
│   ├── 01_generate_data.py           # Deterministic data & rule generator
│   ├── 02_crew_pairing_colgen.py     # Stage 1: Column Generation + Set-Covering MILP
│   ├── 03_reserve_rostering_milp.py  # Stage 2: Bidline Rostering MILP + 500-trial MC
│   ├── 04_disruption_recovery_milp.py# Stage 3: Chain-based Disruption Recovery MILP
│   └── run_all.py                    # End-to-end runner + Executive KPI summary table
├── outputs/
│   ├── charts/                       # 300 DPI publication-grade PNG charts
│   └── results/                      # Full CSV & JSON outputs from every stage
├── docs/
│   ├── EXECUTIVE_CASE_BRIEF.md       # 1-page Airline COO & OR brief
│   └── INTERVIEW_DEFENSE_NOTES.md    # Pure-OR math, proofs, & interview Q&A
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quick Start

```bash
pip install -r requirements.txt
python src/run_all.py
```

Total end-to-end runtime: **~347 seconds** on this run (Stage 1: ~199s, Stage 2: ~148s including 8 base×regime bidline MILPs [5 proven Optimal, 3 time-limited at 25s with 0.80%–2.76% gap] + 500-trial CRN Monte Carlo, Stage 3: ~0.089s; runtimes and time-limited results can vary by machine).

---

## Methodology Highlights
1. **True Column Generation (`src/02_crew_pairing_colgen.py`):** Solves the Set-Covering RMP LP in `PuLP` (`CBC`), extracts flight-coverage dual prices $\pi_f$, and runs exact topological label-setting RCSP dynamic programming over the strictly acyclic flight-connection DAG with exact 6-resource Pareto dominance (including a convex Minimum Pay Guarantee floor). Certifies optimality when $\min_p \bar{c}_p = 0$.
2. **Symmetry-Free Bidline Rostering + CRN Monte Carlo (`src/03_reserve_rostering_milp.py`):** Avoids `M!` pilot-index symmetry via block-angular per-base **Set-Partitioning MILPs** over exact FDTL-legal 7-day cyclic bidlines (`36h/48h` vs `48h/60h` weekly rest, `≤2` consecutive night duties, `35h` 7-day flight-time cap). Couples with a **500-trial Common Random Numbers Monte Carlo** sweep across `5%–25%` reserve ratios.
3. **Sub-Second Disruption Recovery (`src/04_disruption_recovery_milp.py`):** Generates `1,046` FDTL-legal recovery chains (1–3 flights) combining hub reserve callouts, cross-pairing crew swaps, inter-hub deadheads, and bounded slack delays, solving a Set-Partitioning MILP with selective cancellation to proven optimality in `0.089s` against a baseline that **cancels all disrupted flights** (`36/36`).

## Deeper Reading
- [Executive Case Brief (1-Page COO Memo)](docs/EXECUTIVE_CASE_BRIEF.md)
- [Pure-OR Interview Defense Notes](docs/INTERVIEW_DEFENSE_NOTES.md)

## Known Simplifications & Scope
- Single cockpit unit modeled as **crew set (1 Captain + 1 First Officer)**; cabin crew (`11,203` public headcount) excluded since pilots are the binding FDTL bottleneck.
- Stage 1 models single-day/red-eye duty pairings (with explicit deadhead/hotel positioning); multi-day trip layovers and aircraft-tail coupling are noted production extensions.
- Unit INR costs, ticket fares, and passenger delay goodwill (`₹12/pax-min`, `360 min` cancel re-accom eq.) are illustrative benchmarks calibrated to public Indian LCC data.
