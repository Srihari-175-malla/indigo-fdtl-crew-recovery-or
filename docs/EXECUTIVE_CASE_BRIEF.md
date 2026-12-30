# Executive Case Brief: IndiGo Airlines — FDTL Crew Pairing, Reserve-Buffer Rostering & Disruption Recovery

**Prepared for:** Chief Operating Officer / SVP Operations Control Centre (OCC)  
**Scope:** Independent Operations Research Case Study | Simulated 72-Leg Domestic Hub-and-Spoke Sub-Network (`DEL`, `BOM`, `BLR`, `HYD` + 3 spokes `AMD`, `COK`, `CCU`), Calibrated to Public DGCA CAR Section 7, Series J, Part III Norms (`seed=42`)

---

## 1. The Crisis & Public Regulatory Context
Between **December 3 and December 5, 2025**, IndiGo (~64% domestic market share; 5,786 pilots and 11,203 cabin crew as of March 2026) experienced an unprecedented operational meltdown: **2,507 cancellations** and **1,852 delayed flights**, disrupting over 300,000 passengers. In January 2026, the DGCA announced a record **₹22.20 crore cumulative penalty** (₹1.80 crore one-time systemic penalty + ₹30 lakh/day across 68 days of non-compliance) alongside a **₹50 crore reform-linked bank guarantee**.

## 2. Root Cause Diagnosis
Public inquiry findings point to structural planning fragility during the transition to revised **DGCA CAR 7/J/III FDTL norms**:
- **Extended Night Window:** `00:00–05:00` → **`00:00–06:00` IST**, pulling early-morning first-wave briefings into the stricter `10h` night FDP cap.
- **Night Landings Cap:** Slashed from **`6` → `2` landings** per duty (plus max **2 consecutive night duties**), breaking tightly packed red-eye hub-spoke shuttles.
- **Weekly Rest Expansion:** Regular weekly rest raised **`36h` → `48h`**; enhanced weekly rest (after `>3` qualifying night duties) raised **`48h` → `60h`**.

Operating lean Legacy-era pairings with minimal reserve buffers meant a single North India winter-fog wave or minor sick-call cluster pushed entire multi-leg pairings past statutory limits with no automated recovery engine to break the cascade.

## 3. Optimization Architecture & Key Trade-Offs
We built a three-stage **Pure Operations Research pipeline** (`PuLP` / CBC + pure-Python DAG dynamic programming):

| Stage | Mathematical Approach | Core Business Trade-Off |
| :--- | :--- | :--- |
| **1. Crew Pairing** | **Column Generation** (RMP LP + topological RCSP DAG pricing) + Set-Covering MILP | Multi-sector efficiency vs. stricter night FDP (`10h`), `2`-night-landing cap, and off-base deadhead positioning |
| **2. Rostering & Reserve Sizing** | **7-Day Cyclic Bidline Set-Partitioning MILP** (per-base) + **500-trial Monte Carlo** (CRN) | Fixed full-time reserve payroll (retainer + standby) vs. expected cascading cancellations and DGCA penalty exposure |
| **3. Disruption Recovery** | **Integrated Set-Partitioning Recovery MILP** (`1,046` legal chains) | Cross-hub reserve callout, legal swaps, deadheads, bounded delays, and selective spoke cancellation vs. cascading failure |

> **Key Strategic Insight (Risk-Neutral vs. Risk-Averse Buffer Policy):** Under annual-average disruption risk (blended fog/monsoon waves + sick calls), expected total weekly cost reaches a **Newsboy U-curve minimum at 17.5% reserve buffer** (`₹34.44L/wk`, `87.4%` disruption absorption). Moving up to **22.5%** lifts mean cost only slightly (`+₹1.62L/wk`) while slashing **P95 tail-risk week cost by 30.7%** (`₹82.70L` → `₹57.32L`)—a compelling hedge for peak winter `DEL` fog banks.

## 4. Quantified Business Impact *(Simulated 72-Leg Sub-Network)*
- **Pairing Structural Shift (Stage 1):** Revised CAR 7/J/III increases minimum daily crew sets from **22 → 25 (+13.6%)**, daily pairing cost from **₹16.46L → ₹19.27L (+17.0%)**, night-duty pairings from **6 → 12 (+100%)**, and deadhead/hotel positioning cost from **₹0.22L → ₹1.58L (`₹21,600` → `₹1,57,500`, +629%)**. Average crew utilization falls **4.0 pp** (`67.5% → 63.5%`). Both LP–IP solutions reach proven **0.00% gap** in `< 1.4s`.
- **Weekly Headcount & Overtime Shift (Stage 2A):** Sustaining the same 7-day schedule under `48h/60h` weekly rest and `≤2` consecutive night duties raises the active weekly roster from **31 → 37 crew sets (+12 pilots, +19.4%)**. Yet total weekly roster cost rises only **+4.9%** (`₹149.24L → ₹156.51L/wk`, `+₹7.27L/wk`) because spreading flying hours drops average workload (`28.2h → 23.9h/wk`) and cuts overtime hours by **56.3%** (`193.75h → 84.59h`). *(Solver transparency: **5/8** base×regime MILPs reached proven `Optimal` [`proven_optimal: true`]; **3/8** hit the 25s time limit — Legacy `BOM` `0.80%` gap [`₹41.23L`], Legacy `BLR` `2.76%` gap [`₹23.48L`], Revised `DEL` `1.30%` gap [`₹66.97L`]. Time-limited results can vary by machine.)*
- **Reserve-Buffer Sizing ROI (Stage 2B):** Right-sizing the reserve buffer from an under-buffered **5.0%** posture to **17.5%** (`13` reserve pilots) saves **₹28.00L/wk (44.8%)** in expected weekly cost (`₹62.44L → ₹34.44L/wk`) and prevents chronic multi-breach days.
- **Same-Day Disruption Recovery (Stage 3):** On an acute `DEL` winter-fog + 2 ATC + 4 sick-call wave hitting **12 pairings (36 flight legs)**, the Recovery MILP solves to proven **Optimality in `0.089s`**, compared against a baseline that **cancels all 36 disrupted flights** — saving **35 of 36 flights (97.2%)**, selectively cancelling only 1 low-revenue spoke leg (`6E202`, `AMD→BOM`), cutting net disruption cost by **₹438.30L (86.0%)** (`₹509.73L → ₹71.43L`), avoiding **₹497.81L** in cancellation/refunds, and reducing passenger-disruption minutes by **77.3%** (`1.75M` pax-min saved).

## 5. Practical 90-Day COO Rollout Roadmap
1. **Days 1–30 — Data & Regulatory Digitalization:** Integrate live ACARS/chocks-on feeds and encode exact CAR 7/J/III night-window/landing counters inside the pairing generator; baseline shadow-mode FDTL breaches across the top 4 hubs (`DEL`, `BOM`, `BLR`, `HYD`).
2. **Days 31–60 — Seasonal Reserve Re-Sizing & Bidline Cutover:** Transition weekly rosters to `48h/60h`-compliant cyclic bidlines; deploy tiered seasonal reserve buffers (**17.5%** annual baseline; **22.5%** surge at `DEL` during Dec–Jan dense fog banks) funded via reduced overtime spend and avoided cancellation risk.
3. **Days 61–90 — OCC Recovery Copilot & Bank-Guarantee Governance:** Deploy the sub-second Recovery MILP as a human-in-the-loop OCC recommendation dashboard (auto-proposing swaps, reserve callouts, and inter-hub deadheads within `< 5s` of delay triggers), logging auditable zero-breach compliance metrics tied to the DGCA ₹50 crore bank guarantee milestones.

---
*Disclaimer: Independent academic/portfolio Operations Research study. Not affiliated with, endorsed by, or using proprietary operational data from InterGlobe Aviation Ltd. (IndiGo).*
