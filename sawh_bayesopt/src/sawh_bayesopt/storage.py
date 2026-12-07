"""Size water storage at every cell's optimum, after run_global:
``python -m sawh_bayesopt.storage --scenario daily_hindsight``  (GPU; reads maps_<scenario>.csv)

A tank turns the panel's variable daily yield into a constant demand O_c. For each feasible cell:

1. Regenerate the optimum's daily yield: surrogate_years at the cell's BO thickness, the same
   deterministic year run_global scored (checked against the map's mean yield).
2. Fit a periodic AR(1): per calendar month the mean mu_m and std sigma_m of the yield, and
   the lag-1 correlation rho_m of its month-standardized anomaly z. Simulate N_TRACES traces
   of the design life (econ.system_lifetime_years, 365-day years):
   z_t = rho_m z_{t-1} + sqrt(1 - rho_m^2) eps_t,  y_t = max(0, mu_m + sigma_m z_t).
   Unlike resampling, this can produce droughts worse than the record -- which here is one
   2024 year, so each month's statistics rest on ~30 days.
3. For each demand ratio alpha = O_c / mean yield on ALPHA_GRID, the capacity K in days of
   demand, from the deficit D_n = max(0, D_{n-1} + O_c - I_n) (sequent peak: K = max_n D_n),
   under two reliability criteria, both starting full:
     horizon  the RELIABILITY quantile over traces of the sequent-peak maximum deficit
              (no shortfall at all over the design life in 99.9% of lifetimes);
     time     the smallest bounded tank (spilling when full) whose shortfall-day fraction
              over all trace-days is at most 1 - RELIABILITY, by bisection on K.
4. LCOW with storage (economics.lcow_with_storage) at each alpha; keep the cheapest alpha.
   K blows up as alpha -> 1, so this is the storage-vs-collector-area trade.

Writes storage_<scenario>.csv (one row per cell, both criteria) and storage_<scenario>.npz
(the full K(alpha) and LCOW(alpha) curves).

``--record-year`` replaces steps 2-4 with the record alone and a fixed design: --area-m2 of
collector (default 1) everywhere, meeting a demand of --demand-l-m2-day per m2 (default 2, so
2 L/day), from 2024's daily yield x f_util, in liters (no normalization, no alpha grid). The
tank must never run dry, from three starting levels (size_storage_record): full, empty on
1 January, and cyclic (the level 2024 returns to if it repeats every year of the life).
Writes storage_record_<scenario>.csv, plus water_<scenario>.npz (the daily yields) so later
questions about the record need no GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sawh_bayesopt.optimize import SCENARIOS
from sawh_bayesopt.train import DEFAULT_RUN_DIR

# Coarse below 0.9, fine above: at 0.1 m3/day the LCOW optimum sits at alpha 0.9-0.95+ (the
# first global run, on a 0.05-0.95 grid, put 45-67% of cells on the 0.95 edge).
ALPHA_GRID = np.round(np.r_[np.arange(0.05, 0.851, 0.05), np.arange(0.90, 0.991, 0.01)], 2)
RELIABILITY = 0.999
N_TRACES = 10_000
BISECT_ITERS = 20
DEMAND_M3_PER_DAY = 0.1  # ~20 people at 5 L/day of drinking water; sets the tank's scale economies
CRITERIA = ("horizon", "time")
RECORD_STARTS = ("cyclic", "full", "empty")


def main(argv: list[str] | None = None) -> int:
    from sawh_bayesopt.run_global import BATCH
    from sawh_bayesopt.train import scenario_context, surrogate_years
    from solar_lumped.economics import lcow_with_storage

    stems = {f"{t}_{i}": (t, i) for t, i in SCENARIOS}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--scenario", required=True, choices=stems)
    ap.add_argument("--demand-m3-day", type=float, default=DEMAND_M3_PER_DAY)
    ap.add_argument("--traces", type=int, default=N_TRACES)
    ap.add_argument("--cell-batch", type=int, default=64, help="Cells per sizing scan (GPU memory: 3 x cells x alphas x traces floats).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record-year", action="store_true",
                    help="Fixed area and demand on the 2024 record alone (no AR(1) traces); also saves the daily yields.")
    ap.add_argument("--area-m2", type=float, default=1.0, help="--record-year: collector area at every cell.")
    ap.add_argument("--demand-l-m2-day", type=float, default=2.0, help="--record-year: demand per m2 of collector.")
    args = ap.parse_args(argv)
    out = args.run_dir / f"storage_{'record_' if args.record_year else ''}{args.scenario}.csv"
    if out.exists():
        print(f"{out} exists")
        return 0

    maps = pd.read_csv(args.run_dir / f"maps_{args.scenario}.csv")
    maps = maps[maps["feasible"]].reset_index(drop=True)
    ctx = scenario_context(args.run_dir)
    tilt_mode, info = stems[args.scenario]
    cells = maps["cell"].to_numpy()
    water = surrogate_years(ctx, cells, maps["hydrogel_thickness_mm"].to_numpy() / 1e3, tilt_mode, info,
                            batch=BATCH[tilt_mode])["water"]
    mismatch = np.abs(water.mean(axis=1) / maps["water_kg_m2_day"].to_numpy() - 1.0)
    if mismatch.max() > 1e-3:
        raise ValueError(f"regenerated years differ from maps_{args.scenario}.csv by up to {mismatch.max():.2%}: "
                         "the deployed surrogate is not the one run_global used")
    econ = ctx["econ"]
    if args.record_year:
        np.savez(args.run_dir / f"water_{args.scenario}.npz", cell=cells, water=water.astype(np.float32),
                 month=ctx["month"])
        inflow = econ.utilization_factor * args.area_m2 * water  # L/day (1 kg = 1 L)
        demand = args.demand_l_m2_day * args.area_m2
        alpha = demand / inflow.mean(axis=1)
        table = maps[["cell", "lat", "lon", "koppen", "koppen_group", "lcow_usd_m3", "water_kg_m2_day"]].rename(
            columns={"lcow_usd_m3": "lcow_collector_usd_m3"})
        table["alpha"] = alpha
        for c, k in size_storage_record(inflow, demand).items():
            table[f"tank_l_{c}"] = k
            table[f"lcow_storage_usd_m3_{c}"] = [
                lcow_with_storage(lc, al, kl / demand, demand_m3_per_day=demand / 1e3, econ=econ)
                if np.isfinite(kl) else np.inf for lc, al, kl in zip(table["lcow_collector_usd_m3"], alpha, k)]
        table.to_csv(out, index=False)
        print(f"wrote {out}: {args.area_m2:g} m2, {demand:g} L/day; feasible cells / median tank (L) / "
              "median LCOW (USD/m3): " + ", ".join(
                  f"{c} {np.isfinite(table[f'tank_l_{c}']).sum()} / {table[f'tank_l_{c}'].replace(np.inf, np.nan).median():.0f}"
                  f" / {table[f'lcow_storage_usd_m3_{c}'].replace(np.inf, np.nan).median():.2f}" for c in RECORD_STARTS))
        return 0
    print(f"{args.scenario}: sizing {len(cells)} cells x {len(ALPHA_GRID)} alphas x {args.traces} traces",
          flush=True)
    days = {c: [] for c in CRITERIA}
    for a in range(0, len(cells), args.cell_batch):
        k = size_storage(water[a:a + args.cell_batch], ctx["month"], years=econ.system_lifetime_years,
                         n_traces=args.traces, seed=args.seed + a)
        for c in CRITERIA:
            days[c].append(k[c])
        print(f"  {a + len(k['horizon'])}/{len(cells)} cells", flush=True)
    days = {c: np.concatenate(v) for c, v in days.items()}
    alphas = ALPHA_GRID
    criteria = tuple(days)

    lcow_c = maps["lcow_usd_m3"].to_numpy()
    lcow = {c: np.array([[lcow_with_storage(lc, al, kd, demand_m3_per_day=args.demand_m3_day, econ=econ)
                          for al, kd in zip(alphas, row)] for lc, row in zip(lcow_c, days[c])])
            for c in criteria}
    table = maps[["cell", "lat", "lon", "koppen", "koppen_group", "lcow_usd_m3", "water_kg_m2_day"]].rename(
        columns={"lcow_usd_m3": "lcow_collector_usd_m3"})
    rows = np.arange(len(cells))
    for c in criteria:
        best = lcow[c].argmin(axis=1)
        alpha = alphas[best]
        k_days = days[c][rows, best]
        table[f"alpha_{c}"] = alpha
        table[f"storage_days_{c}"] = k_days
        table[f"tank_m3_{c}"] = args.demand_m3_day * k_days
        table[f"collector_m2_{c}"] = (args.demand_m3_day * 1e3
                                      / (alpha * econ.utilization_factor * table["water_kg_m2_day"]))
        table[f"lcow_storage_usd_m3_{c}"] = lcow[c][rows, best]
    table.to_csv(out, index=False)
    np.savez(out.with_suffix(".npz"), cell=cells, alpha=alphas, demand_m3_per_day=args.demand_m3_day,
             **{f"storage_days_{c}": days[c] for c in criteria}, **{f"lcow_{c}": lcow[c] for c in criteria})
    print(f"wrote {out}: median LCOW with storage " + ", ".join(
        f"{c} {table[f'lcow_storage_usd_m3_{c}'].median():.2f}" for c in criteria) + " USD/m3")
    return 0


def size_storage(water: np.ndarray, month: np.ndarray, *, years: int, n_traces: int, seed: int,
                 alphas: np.ndarray = ALPHA_GRID) -> dict:
    """Storage in days of demand, {"horizon", "time"} each (n_cells, len(alphas)), for daily
    yields ``water`` (n_cells, n_days) whose calendar months are ``month`` (n_days,), 1-12.
    Yield is normalized by each cell's mean, so demand is alpha per day."""
    import jax
    import jax.numpy as jnp

    x = np.asarray(water, float) / np.asarray(water, float).mean(axis=1, keepdims=True)
    m0 = np.asarray(month) - 1
    mu = np.stack([x[:, m0 == m].mean(axis=1) for m in range(12)], axis=1)
    sd = np.stack([x[:, m0 == m].std(axis=1) for m in range(12)], axis=1)
    z = (x - mu[:, m0]) / np.where(sd > 0.0, sd, 1.0)[:, m0]
    lag = z[:, 1:] * z[:, :-1]
    rho = np.clip(np.stack([lag[:, m0[1:] == m].mean(axis=1) for m in range(12)], axis=1), -0.99, 0.99)

    sim_month = np.tile(pd.date_range("2023-01-01", periods=365, freq="D").month.to_numpy() - 1, years)
    n_steps = len(sim_month)
    mu, sd, rho = (jnp.asarray(v, jnp.float32) for v in (mu, sd, rho))
    al = jnp.asarray(alphas, jnp.float32)[None, :, None]
    key_z0, key_eps = jax.random.split(jax.random.PRNGKey(seed))
    z0 = jax.random.normal(key_z0, (len(x), n_traces))

    def over_traces(body, carry):
        """Scan ``body(carry, inflow (n_cells, 1, n_traces))`` over the simulated days. The
        noise is keyed by day, so every call sees the same traces (common random numbers
        across alphas and across bisection steps)."""
        def step(c, inp):
            zt, inner = c
            t, m = inp
            eps = jax.random.normal(jax.random.fold_in(key_eps, t), zt.shape)
            zt = rho[:, m, None] * zt + jnp.sqrt(1.0 - rho[:, m, None] ** 2) * eps
            inflow = jnp.maximum(0.0, mu[:, m, None] + sd[:, m, None] * zt)[:, None, :]
            return (zt, body(inner, inflow)), None
        (_z, out), _ = jax.lax.scan(step, (z0, carry), (jnp.arange(n_steps), jnp.asarray(sim_month)))
        return out

    @jax.jit
    def sequent_peak():
        def body(c, inflow):
            deficit, peak = c
            deficit = jnp.maximum(0.0, deficit + al - inflow)
            return deficit, jnp.maximum(peak, deficit)
        zeros = jnp.zeros((len(x), len(alphas), n_traces))
        return over_traces(body, (zeros, zeros))[1]

    @jax.jit
    def failure_fraction(capacity):
        def body(c, inflow):
            stored, fails = c
            stored = stored + inflow - al
            return jnp.clip(stored, 0.0, capacity[..., None]), fails + (stored < 0.0)
        init = (jnp.broadcast_to(capacity[..., None], (len(x), len(alphas), n_traces)),
                jnp.zeros((len(x), len(alphas), n_traces), jnp.int32))
        return over_traces(body, init)[1].sum(axis=-1) / (n_steps * n_traces)

    peaks = sequent_peak()
    horizon = jnp.quantile(peaks, RELIABILITY, axis=-1)
    lo, hi = jnp.zeros_like(horizon), peaks.max(axis=-1)  # a tank of the worst trace's peak never fails
    for _ in range(BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        ok = failure_fraction(mid) <= 1.0 - RELIABILITY
        lo, hi = jnp.where(ok, lo, mid), jnp.where(ok, mid, hi)
    return {"horizon": np.asarray(horizon) / alphas, "time": np.asarray(hi) / alphas}


def size_storage_record(inflow: np.ndarray, demand: float) -> dict:
    """The smallest tank (L) that never runs dry over the record, {"cyclic", "full", "empty"}
    each (n_cells,), for daily inflow ``inflow`` (n_cells, n_days, L/day) and a constant
    ``demand`` (L/day). The level is S_n = min(K, S_{n-1} + I_n - demand) and must stay >= 0.

      cyclic  S_0 is the level the year ends at when it repeats every year: sequent peak
              (D_n = max(0, D_{n-1} + demand - I_n), K = max_n D_n) over two copies of the
              year, the second starting from the first's end state. inf where the year makes
              less than it delivers, since then no tank lasts the life.
      full    S_0 = K: sequent peak over one year. Always finite, as the initial fill is free
              water: a cell that makes nothing still "works" with a year's demand in the tank.
      empty   S_0 = 0 on 1 January: bisection on K. inf where even an unbounded tank runs dry
              (demand outpaces production before the first surplus).
    """
    x = np.asarray(inflow, float)

    def sequent_peak(series):
        deficit = peak = np.zeros(len(series))
        for xt in series.T:
            deficit = np.maximum(0.0, deficit + demand - xt)
            peak = np.maximum(peak, deficit)
        return peak

    def runs_dry(capacity):
        """(ran dry on some day, highest level reached) for an initially empty bounded tank."""
        level, top = np.zeros_like(capacity), np.zeros_like(capacity)
        dry = np.zeros(capacity.shape, bool)
        for xt in x.T:
            level = level + xt - demand
            dry |= level < -1e-9 * demand
            level = np.clip(level, 0.0, capacity)
            top = np.maximum(top, level)
        return dry, top

    balanced = x.sum(axis=1) >= demand * x.shape[1] * (1.0 - 1e-12)
    cyclic = np.where(balanced, sequent_peak(np.concatenate([x, x], axis=1)), np.inf)
    # An unbounded tank never spills, so the highest level it reaches is enough capacity if any is.
    dry, hi = runs_dry(np.full(len(x), np.inf))
    lo = np.zeros_like(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ok = ~runs_dry(mid)[0]
        lo, hi = np.where(ok, lo, mid), np.where(ok, mid, hi)
    return {"cyclic": cyclic, "full": sequent_peak(x), "empty": np.where(dry, np.inf, hi)}


if __name__ == "__main__":
    raise SystemExit(main())
