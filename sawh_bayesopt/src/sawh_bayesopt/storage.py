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
    args = ap.parse_args(argv)
    out = args.run_dir / f"storage_{args.scenario}.csv"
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
    print(f"{args.scenario}: sizing {len(cells)} cells x {len(ALPHA_GRID)} alphas x {args.traces} traces", flush=True)

    econ = ctx["econ"]
    days = {c: [] for c in CRITERIA}
    for a in range(0, len(cells), args.cell_batch):
        k = size_storage(water[a:a + args.cell_batch], ctx["month"], years=econ.system_lifetime_years,
                         n_traces=args.traces, seed=args.seed + a)
        for c in CRITERIA:
            days[c].append(k[c])
        print(f"  {a + len(k['horizon'])}/{len(cells)} cells", flush=True)
    days = {c: np.concatenate(v) for c, v in days.items()}

    lcow_c = maps["lcow_usd_m3"].to_numpy()
    lcow = {c: np.array([[lcow_with_storage(lc, al, kd, demand_m3_per_day=args.demand_m3_day, econ=econ)
                          for al, kd in zip(ALPHA_GRID, row)] for lc, row in zip(lcow_c, days[c])])
            for c in CRITERIA}
    table = maps[["cell", "lat", "lon", "koppen", "koppen_group", "lcow_usd_m3", "water_kg_m2_day"]].rename(
        columns={"lcow_usd_m3": "lcow_collector_usd_m3"})
    rows = np.arange(len(cells))
    for c in CRITERIA:
        best = lcow[c].argmin(axis=1)
        alpha, k_days = ALPHA_GRID[best], days[c][rows, best]
        table[f"alpha_{c}"] = alpha
        table[f"storage_days_{c}"] = k_days
        table[f"tank_m3_{c}"] = args.demand_m3_day * k_days
        table[f"collector_m2_{c}"] = (args.demand_m3_day * 1e3
                                      / (alpha * econ.utilization_factor * table["water_kg_m2_day"]))
        table[f"lcow_storage_usd_m3_{c}"] = lcow[c][rows, best]
    table.to_csv(out, index=False)
    np.savez(out.with_suffix(".npz"), cell=cells, alpha=ALPHA_GRID, demand_m3_per_day=args.demand_m3_day,
             **{f"storage_days_{c}": days[c] for c in CRITERIA}, **{f"lcow_{c}": lcow[c] for c in CRITERIA})
    print(f"wrote {out}: median LCOW with storage " + ", ".join(
        f"{c} {table[f'lcow_storage_usd_m3_{c}'].median():.2f}" for c in CRITERIA) + " USD/m3")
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


if __name__ == "__main__":
    raise SystemExit(main())
