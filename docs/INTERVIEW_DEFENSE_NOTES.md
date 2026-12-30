# Pure-OR Interview Defense Notes
**Case Study:** *IndiGo Airlines — FDTL Crew Pairing, Reserve-Buffer Rostering & Disruption Recovery*

Keep this sheet sharp for technical OR / Applied Scientist / Supply Chain & Aviation Analytics interviews.

---

## 1. Stage 1 — Column Generation Theory (Crew Pairing)

### Restricted Master Problem (RMP) & Dual Variables ($\pi_f$)
Set-Covering LP relaxation over the current legal pairing pool $\mathcal{P}'$:
$$\min \sum_{p \in \mathcal{P}'} c_p x_p + M \sum_{f \in \mathcal{F}} s_f \quad \text{s.t.} \quad \sum_{p \in \mathcal{P}': f \in p^{\text{op}}} x_p + s_f \ge 1 \;\; \forall f \in \mathcal{F}, \;\; x_p \ge 0, \; s_f \ge 0$$
- **Interpretation of dual variable $\pi_f \ge 0$:** The *marginal shadow cost* of covering flight leg $f$. Expensive, isolated red-eye or spoke flights command higher $\pi_f$ (observed max: `₹70,200` Legacy / `₹79,425` Revised; mean: `₹22,864` / `₹26,759`).
- **Why $\ge 1$ (Set Covering) instead of $= 1$ (Set Partitioning) in RMP?**
  - Set Covering is guaranteed dual-feasible and allows implicit **deadheading** (over-covering a leg by 2 crews represents 1 operating + 1 riding crew). It also keeps duals cleanly non-negative ($\pi_f \ge 0$) and avoids premature infeasibility/instability during early CG iterations.
  - Note: our Revised optimal solution had `1` over-covered leg (implicit positioning ride), whereas Legacy had `0`.

### Reduced Cost Equation & Stopping Criterion
For any candidate legal pairing $p \notin \mathcal{P}'$ with cost $c_p$ and operated flights $p^{\text{op}}$:
$$\bar{c}_p = c_p - \sum_{f \in p^{\text{op}}} \pi_f$$
- If $\bar{c}_p < -10^{-4}$ (tolerance `RC_TOL`), adding $p$ improves the LP objective (or moves toward feasibility if degenerate).
- **Exact Global LP Optimality Certificate:** When the exact pricing subproblem finishes sweeping all 4 bases with $\min_p \bar{c}_p \ge 0$ (`best_reduced_cost_inr = 0.0` at Iteration 27 Legacy / Iteration 21 Revised), by **strong LP duality**, **NO legal pairing in the exponentially large universe $\mathcal{P}$ can improve the LP**!
- **Why deadhead legs earn ZERO dual credit:** Deadheading repositions crew without fulfilling flight coverage, so it adds $c_{\text{dh}}$ to $c_p$ and contributes `0` to $\sum_{f \in p^{\text{op}}} \pi_f$.

### Pricing Subproblem: Topological RCSP on Time-Space DAG
- **Why no cycles / no ng-route relaxation needed?** Every arc $(i \to j)$ satisfies `dep_min(j) >= arr_min(i) + 45 min`. Sorting flights by `dep_min` guarantees a **strictly acyclic DAG**—every path is automatically **elementary** (cannot fly the same leg twice).
- **State / Label Vector at node `(base, last_flight)`:**
  `(rc_incl_mpg, block_min, fdp_start, night_landings, num_legs, night_touched)`
- **Exact Pareto Dominance Rule:** Label $L_1$ dominates $L_2$ iff all six hold:
  1. `rc(L1) <= rc(L2)` (cheaper reduced cost *including* the MPG floor)
  2. `block_min(L1) <= block_min(L2)` (less flight time consumed)
  3. `fdp_start(L1) >= fdp_start(L2)` (**subtle!** Since both labels end at the *same* `last_flight`, a *later* `fdp_start` means *smaller* elapsed FDP and *more* remaining duty window!)
  4. `night_landings(L1) <= night_landings(L2)`
  5. `num_legs(L1) <= num_legs(L2)`
  6. `night_touched(L1) <= night_touched(L2)` (`0` hasn't triggered the stricter `10h` night FDP cap yet, so it's strictly more flexible than `1`!)
- **Convexity Proof for Minimum Pay Guarantee (MPG = 4.0h):**
  Paid block cost is $C(b) = r \cdot \max(4, b)$, which is **convex and non-decreasing** in $b$. Therefore, for any future flight suffix adding $\Delta \ge 0$ block hours, if $b_1 \le b_2$, then:
  $$C(b_1 + \Delta) - C(b_1) \le C(b_2 + \Delta) - C(b_2)$$
  Putting the `4.0 * r` floor in the start state and paying marginal increases above `4.0h` guarantees exactness of dominance pruning!

### Degeneracy & Column-Batching Tactics
- Notice in `stage1_colgen_log.csv` (e.g., Legacy iterations 19–26 and Revised 15–19) that the RMP LP objective stays flat at `₹16,46,236.68` / `₹19,27,520.00` while negative reduced-cost columns are still added! **That's textbook dual degeneracy in Set Covering.** Adding up to `COLS_PER_ITER = 6` flight-diverse columns per iteration breaks through plateaued basic feasible solutions quickly so duals re-stabilize and certify optimality (`best_rc = 0.0`).

### LP-to-IP Rounding Gap (`0.00%`)
- On this 72-leg sub-network, both regimes hit **`0.00%` integrality gap** (`LP = IP`).
- **What if the gap were non-zero on a 2,200-leg full IndiGo network?**
  1. First pass: heuristic **Price-and-Branch** (solve IP over the final CG pool—usually `< 0.5–1.5%` gap).
  2. Exact global IP optimality: **Branch-and-Price** (embed Column Generation inside every Branch-and-Bound node, typically using **Ryan-Foster branching** on flight-connection pairs `(f1, f2)`—"force together" vs "forbid together"—so branching constraints map cleanly onto DAG arc removal without corrupting pricing structure!).

---

## 2. Stage 2 — Rostering Symmetry & Newsboy Reserve Sizing

### Why Bidline Set-Partitioning Beat Pilot-Index MILP
- An initial pilot-indexed formulation `x[i, p, d]` suffers from **`M!` permutation symmetry** across indistinguishable pilot slots (e.g. `22!` ways to relabel crews at DEL), causing CBC branch-and-bound timeouts.
- **Pure-OR fix (Dantzig-Wolfe / Pattern Reformulation):** Pre-generate exact FDTL-legal cyclic 7-day crew lines (*bidlines*) per base and solve a **Set-Partitioning MILP** ($\sum_{r \ni (p,d)} y_r = 1$). Result: **zero symmetry**, **zero uncovered slots**, **5/8 base×regime MILPs solved to proven `Optimal`** (`proven_optimal: true`); the remaining 3 hit the 25s time limit with tight feasible gaps (Legacy `BOM` `0.80%` [`₹41.23L`], Legacy `BLR` `2.76%` [`₹23.48L`], Revised `DEL` `1.30%` [`₹66.97L`]; *time-limited results can vary by machine*).
- **Block-Angular Decomposition:** Because pilots are domiciled at `DEL`, `BOM`, `BLR`, or `HYD`, rostering decomposes into 4 independent per-base MILPs with **zero loss of optimality**.

### Why Headcount Rose `+19.4%` While Payroll Rose Only `+4.9%`
- Moving `36h → 48h` regular weekly rest (`48h → 60h` if `>3` night duties) and capping consecutive night duties at `2` increases active crew sets from **31 → 37 (+12 pilots)** and avg off-days from **2.03 → 2.27 days/wk**.
- Average weekly block hours drop (`28.24h → 23.90h/wk`), slashing expensive `1.5×` overtime hours (above `22h/wk`) by **56.3%** (`193.75h → 84.59h`), cushioning the fixed-retainer hit (`₹149.24L → ₹156.51L/wk`)!

### Reserve-Buffer Sizing as a Newsboy Trade-Off
- **Under-buffering cost ($c_u$):** Cascading cancellation + refund/re-accommodation (`~₹26.1L/unabsorbed pairing`) + DGCA non-compliance exposure.
- **Over-buffering cost ($c_o$):** Fully-loaded reserve crew-set weekly payroll (`₹3.49L/wk`, retainer × 1.35 benefits/training + 5 standby days).
- Classic Newsvendor intuition: optimal service level tracks $F(Q^*) \approx \frac{c_u}{c_u + c_o}$. Here, $c_u \gg c_o$ (`~7.5:1`), explaining why the optimal absorption rate lands high at **`87.4%` (`17.5%` buffer ratio)**!
- **Common Random Numbers (CRN):** All 9 reserve ratios (`5.0%` to `25.0%`) are evaluated against the **exact same 500×7 day-hub breach matrix**, dramatically lowering Monte Carlo variance across comparisons.
- **Why slight sawtooth at `12.5%` (`₹39.13L` vs `₹39.00L` at `10.0%`)?** Discrete hub-level integer reserve rounding (`floor`/`ceil` staggered by day/hub)—real airlines experience the same lumpy integer staffing step effects!

---

## 3. Stage 3 — Integrated Disruption Recovery MILP
- **Chain-based Set-Partitioning MILP:** `z_{r,c}` assigns at most 1 legal FDTL recovery chain (1–3 flights, bounded slack delay, swap, or inter-hub deadhead) per resource `r`, while `cancel_f ∈ {0,1}` allows **selective cancellation** of low-revenue spoke legs (`6E202`, `AMD→BOM`, `150 pax`, `₹11.92L`) to rescue high-value trunks.
- **Why `0.089s` solve time matters:** In a live OCC during dense `DEL` fog, dispatchers cannot wait 20 minutes for a solver; sub-second MILP re-optimization enables rolling-horizon **what-if sensitivity** (e.g., testing +30m/+60m fog extension). *(Note: comparison baseline cancels all 36 disrupted flights.)*

---

## 4. Likely Follow-Up Interview Questions (Quick Answers)
1. **Q: How would you handle aircraft tail-routing + crew coupling jointly?**  
   *A:* Add aircraft-turnaround linking constraints (or swap-cost penalties when a crew changes aircraft tail with `< 55 min` turnaround, vs `40 min` same-tail). Production systems use either **integrated aircraft-crew Benders decomposition** or iterative sequential feedback.
2. **Q: How would this scale from 72 legs to IndiGo's full ~2,200 daily flights?**  
   *A:* Replace dense Python loops with C++/Rust or Cython RCSP pricing, add **dual stabilization** (Wentges/box-step smoothing to cut CG tailing-off), use **multi-threaded per-base pricing** (bases are embarrassingly parallel!), and run **rolling-horizon recovery** over 6–12 hour time windows rather than whole-day global chains.
3. **Q: What about multi-day pairings (2- to 4-day trips with layovers)?**  
   *A:* Expand the DAG across a 4-day time-space network with **hotel-layover rest arcs** (connecting end of day $d$ to start of day $d+1$ at the same non-base airport if gap $\ge$ min daily rest), tracking cumulative trip FDP/rest days as extra RCSP resources.
4. **Q: How did you validate your model has zero data leakage or fake improvements?**  
   *A:* Deterministic `seed=42`, hard FDTL legality checks inside both Stage 1 pricing and Stage 2 cyclic bidline validation, zero artificial slack at convergence (`slack_sum = 0.0`), zero uncovered legs/pairing-days, and transparent cost assumptions logged directly in `outputs/results/*.json`.
5. **Q: Why is `0.089s` recovery cost `₹71.43L` dominated by passenger delay cost (`₹55.20L`)?**  
   *A:* Because we deliberately chose realistic domestic delay friction (`₹12/pax-min` = `₹720/pax-hr`) so the MILP accurately trades off delay against cancellation (`~₹14–18L/leg`), rather than falsely assuming delaying 190 passengers by 3 hours is "free"!
6. **Q: Why didn't you include cabin crew?**  
   *A:* Cockpit crew (Capt + FO) is the binding FDTL bottleneck (public March 2026 scale: 5,786 pilots vs 11,203 cabin crew). Extending to cabin crew uses the exact same formulation with slightly higher complement counts (`4–5` per aircraft) and separate qualification/purser constraints.
